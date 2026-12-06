"""Locate native precision differences and separate waveform drift from signed GCC peak switches."""
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fp32_b import OUT as CPU, TARGETS, read, put, score
from gpu_factorial import FOLDER, set_tf32
from fourier_trace import observe_transforms
sys.path.insert(0,str(score.TREE))
from pact.inference import load_model
from src.helpers.utils import compute_itd_gccphat
from src.training.dataset import SavedTSETestset, array_agnostic_collate_fn, unpack_batch, model_auxiliary_kwargs


def peaks(wave):
    a,b=np.triu_indices(len(wave),1)
    nfft=1<<(2*wave.shape[1]-1).bit_length()
    f=np.fft.rfft(wave.astype('f8'),n=nfft)
    p=f[a]*f[b].conj()
    r=np.fft.irfft(p/(np.abs(p)+np.finfo('f4').eps),n=nfft)
    window=np.concatenate([r[:,-8:],r[:,:9]],axis=1)
    order=np.argsort(-window,axis=1,kind='stable')
    rank=np.take_along_axis(window,order[:,:2],axis=1)
    return dict(lag=(order[:,0]-8).tolist(),runner_up=(order[:,1]-8).tolist(),
                strongest=rank[:,0].tolist(),margin=(rank[:,0]-rank[:,1]).tolist())


def select():
    rows=[]
    for subset in sorted(TARGETS):
        for start in (0,488):
            arms={p:read(FOLDER/f'{subset}-{start}-{p}-b1.json') for p in ('fp32','amp')}
            assert all(x['status']=='measured' for x in arms.values())
            for uid,fp in sorted(arms['fp32']['scenes'].items()):
                amp=arms['amp']['scenes'][uid]
                rows.append((subset,uid,fp,amp))
    use_amp=any(f['lag']!=a['lag'] for _,_,f,a in rows)
    chosen={}
    for subset,uid,fp,amp in rows:
        differs=fp['lag']!=(amp['lag'] if use_amp else fp['cpu_lag'])
        chosen.setdefault('changed' if differs else 'stable',(subset,uid,fp,amp))
    return chosen,'amp/fp32' if use_amp else 'gpu/cpu-fp32'


def capture(subset,uid,arm,cp,cfg,batch,tf32=(False,False)):
    device='cpu' if arm=='cpu' else 'cuda'
    torch.set_num_threads(2 if device=='cpu' else 1)
    model=load_model(str(cfg),str(cp),device)
    args=unpack_batch(batch,device)
    mix,gt,en,cue,mask,xyz,_=args
    stages={}
    def snap(name,value):
        assert name not in stages and torch.is_tensor(value)
        array=value.detach().contiguous().cpu()
        raw=array.reshape(-1).view(torch.uint8).numpy()
        flat=array.reshape(-1)
        idx=np.linspace(0,flat.numel()-1,min(32768,flat.numel()),dtype=np.int64)
        sample=flat[torch.from_numpy(idx)].float().numpy().copy()
        # All observed real values are bool, FP16, BF16 or FP32. This hash compares
        # every scalar across representations without materializing a full FP32 copy.
        numeric=hashlib.sha256()
        for chunk in flat.split(262144):
            values=chunk.float().numpy().copy()
            values[values==0]=0.  # Numeric comparison treats both signed zeros equally.
            numeric.update(values.tobytes())
        stages[name]=(dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(raw).hexdigest(),
                           fp32_sha256=numeric.hexdigest()),sample)
    for name,t in [('input',mix),('target',gt),('direction',cue),('microphones',xyz),('mask',mask)]:
        snap(name,t)
    model.encoder.register_forward_pre_hook(lambda m,a:snap('normalized_input_stft',a[0]))
    modules={'encoder':model.encoder,'geometry':model.geom_embedding,'encoder_tac':model.encoder_tac,
             **{f'block_tac_{i}':v for i,v in enumerate(model.block_tacs)},'decoder_spectrum':model.decoder}
    for name,mod in modules.items():
        mod.register_forward_hook(lambda m,a,v,n=name:snap(n,v))
    old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    try:
        set_tf32(torch,*tf32)
        dtype=torch.bfloat16 if arm=='bf16' else torch.float16
        with observe_transforms(snap),torch.inference_mode(),torch.autocast(device,enabled=arm in ('amp','bf16'),dtype=dtype):
            out,loss=model(mix,gt,en,cue,mic_mask=mask,mic_xyz=xyz,**model_auxiliary_kwargs(batch,device))
        assert torch.isfinite(out).all() and torch.isfinite(loss)
    finally:
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=old
    snap('wave',out)
    w=out[0].float().cpu().numpy()
    gcc=peaks(w)
    signed=score.pair_lags(w,np.triu_indices(len(w),1),compute_itd_gccphat,torch)
    assert gcc['lag']==signed['lag']==signed['native_lag']
    return stages,w.copy(),gcc


def compare(x,y):
    vals={}
    assert list(x)==list(y)
    for name,(meta,a) in x.items():
        other,b=y[name]
        assert meta['shape']==other['shape']
        err=a.astype('f8')-b
        vals[name]=dict(identical_bytes=meta['sha256']==other['sha256'],same_dtype=meta['dtype']==other['dtype'],
                        identical_fp32_values=meta['fp32_sha256']==other['fp32_sha256'],
                        sampled_max_abs=float(np.max(np.abs(err))),
                        sampled_relative_l2=float(np.linalg.norm(err)/max(1.e-15,np.linalg.norm(b.astype('f8')))),elements=len(err))
    return vals


def main():
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.75)
    score.signed_control(compute_itd_gccphat,torch)
    chosen,contrast=select()
    panel=read(HERE/'gpu-factorial.json')
    assert all(v['archived_amp_reproduced'] and v['scorers_agree'] for v in panel.values())
    cp=score.TREE/'checkpoints/spatex_variable.pt'
    assert score.file_hash(cp)==score.CKPT_SHA
    reports={}
    for group,(subset,uid,expected,amp) in chosen.items():
        n=score.MICS[subset]
        cfg=score.TREE/f'experiments/spatex_variable_budget{n}/config.json'
        directory=score.get_subset_path(subset)
        sealed=read(HERE/'gpu-inputs.json')[subset]
        files=[directory/k/(uid+ext) for k,ext in [('mixture','.wav'),('target','.wav'),('enrollment','.wav'),('meta','.json')]]
        assert [score.file_hash(p) for p in files]==sealed['inputs'][uid] and score.file_hash(cfg)==sealed['config']
        args=read(cfg)['test_data']
        ds=SavedTSETestset(str(directory),max_n_mics=n,**{k:args[k] for k in ('alpha','d_model','azim_type')})
        assert ds.indices[int(uid)]==uid
        batch=array_agnostic_collate_fn([ds[int(uid)]])
        arms={}
        cohort=int(uid)//8*8
        native=read(FOLDER/f'{subset}-{cohort}-native-amp-b8.json')['binding']['runtime']
        native_flags=(native['matmul_tf32'],native['cudnn_tf32'])
        flags={}
        for arm in ('cpu','fp32','amp','fp32_native_tf32','bf16'):
            if arm=='fp32_native_tf32' and (not any(native_flags) or np.array_equal(arms['cpu'][1],arms['fp32'][1])):
                continue
            if arm=='bf16' and not torch.cuda.is_bf16_supported():
                continue
            flags[arm]=native_flags if arm=='fp32_native_tf32' else (False,False)
            arms[arm]=capture(subset,uid,arm,cp,cfg,batch,flags[arm])
        cpu=read(CPU/subset/(uid+'.json'))
        raw={k:score.digest(w.tobytes()) for k,(_,w,_) in arms.items()}
        controls=dict(cpu_wave=score.digest(np.ascontiguousarray(arms['cpu'][1].T).tobytes())==cpu['wave_sha256'],
            cpu_lag=cpu['pred']==arms['cpu'][2]['lag'],gpu_fp32=(raw['fp32']==expected['wave_sha256'] and arms['fp32'][2]['lag']==expected['lag']),
            gpu_amp=(raw['amp']==amp['wave_sha256'] and arms['amp'][2]['lag']==amp['lag']))
        reports[group]=dict(subset=subset,scene=uid,controls=controls,arm_tf32_matmul_cudnn=flags,release_default_tf32=native_flags,
            per_arm={k:dict(stages={s:v[0] for s,v in stages.items()},peaks=gcc) for k,(stages,_,gcc) in arms.items()},
            contrasts={f'{k}/{base}':compare(stages,arms[base][0]) for k,(stages,_,_) in arms.items()
                       for base in ('cpu','fp32') if k!=base})
        for comparison, stages in reports[group]['contrasts'].items():
            if all(controls.values()):
                first=next((name for name, row in stages.items() if not row['identical_fp32_values']),None)
                reports[group].setdefault('first_observed_value_difference',{})[comparison]=first
    put(HERE/'stages.json',dict(contrast=contrast,selected=reports,code=score.file_hash(Path(__file__)),
        transform_hooks=score.file_hash(HERE/'fourier_trace.py'),
        preregistration=score.file_hash(HERE/'stage-registration.md'),all_controls=all(all(r['controls'].values()) for r in reports.values()),
        precision=dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32),
        output='direct complex spectrum, reconstructed by iSTFT'))

if __name__=='__main__':main()
