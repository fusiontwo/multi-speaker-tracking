"""Hold native inputs and runtime fixed while crossing CUDA autocast and batch size."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fp32_b import OUT as CPU_B, TARGETS,score,read,put
sys.path.insert(0,str(HERE.parents[2]/'tools/spatex_fixed4_compat'))
from gate4_resume import atomic, write_json
FOLDER=score.ART/'outputs/spatex-ditd-cuda-factorial-20261203'

def set_tf32(torch, matmul=False, cudnn=False):
    torch.backends.cuda.matmul.allow_tf32=matmul
    torch.backends.cudnn.allow_tf32=cudnn
    assert torch.backends.cuda.matmul.allow_tf32==matmul and torch.backends.cudnn.allow_tf32==cudnn


def row_hash(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest()


def verified_batch(folder, arm, batch, binding, ids):
    import numpy as np
    if batch['binding'] != binding or list(batch['scenes']) != list(ids):
        raise ValueError('Stored precision setting or ordered batch differs')
    rows=batch['scenes']
    if batch['measurements_sha256'] != row_hash(rows):
        raise ValueError('Stored scene measurement differs')
    for uid,item in rows.items():
        wave=np.load(folder/(arm+'-'+uid+'.npy'),allow_pickle=False)
        if score.digest(wave.tobytes())!=item['wave_sha256']:
            raise ValueError('Stored waveform differs')
    return rows


def signed_lags(result):
    if result['lag'] != result['native_lag']:
        raise ValueError('Native and independent signed pair lags disagree')
    return result['lag']


def run_batches(folder,arm,binding,ids,batchsize,measure,capacity_error):
    receipt=folder/(arm+'.json')
    if receipt.is_file():
        row=read(receipt)
        expected=ids if row['status']=='measured' else ids[:len(row['scenes'])]
        if row['status'] not in ('measured','CUDA memory cap reached') or len(expected)%batchsize:
            raise ValueError('Incomplete or unknown stored precision arm')
        verified_batch(folder,arm,row,binding,expected)
        return row
    data={}
    peak=0.
    status='measured'
    for j in range(0,len(ids),batchsize):
        group=ids[j:j+batchsize]
        transaction=folder/f'{arm}.{j:02d}.batch.json'
        if transaction.is_file():
            batch=read(transaction)
            measured=verified_batch(folder,arm,batch,binding,group)
        else:
            try:
                measured,batch_peak=measure(j,group)
            except capacity_error:
                status='CUDA memory cap reached'
                break
            if list(measured)!=list(group):
                raise ValueError('Native batch output order differs')
            batch=dict(binding=binding,scenes=measured,measurements_sha256=row_hash(measured),peak_MiB=batch_peak)
            verified_batch(folder,arm,batch,binding,group)
            write_json(transaction,batch)
        data.update(measured)
        peak=max(peak,batch['peak_MiB'])
    row=dict(binding=binding,scenes=data,measurements_sha256=row_hash(data),peak_MiB=peak,status=status)
    write_json(receipt,row)
    return row


def run(check):
    import torch
    import numpy as np
    sys.path.insert(0,str(score.TREE))
    from src.training.dataset import SavedTSETestset,array_agnostic_collate_fn,unpack_batch,model_auxiliary_kwargs
    from src.training.network_TACDeFTAN2 import _spatial_metric_values,itd_gccphat
    from src.helpers.utils import compute_itd_gccphat
    from pact.inference import load_model
    assert torch.__version__=='2.8.0+cu128'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    new=read(HERE/'target-1000.json')
    assert new['complete_scenes']==1000 and new['scenes_with_any_scorer_lag_difference']==0
    if not check:
        free,total=torch.cuda.mem_get_info()
        if free<13*2**30:raise RuntimeError(f'GPU free bytes {free} below admission')
        torch.cuda.set_per_process_memory_fraction(.75)
    manifest={str(Path(rel)):h for h,rel in (s.split(maxsplit=1) for s in (score.DATA/'files.sha256').read_text().splitlines())}
    cohort={};results={}
    gpu_runtime = {} if check else dict(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        device=torch.cuda.get_device_name(), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, deterministic=torch.are_deterministic_algorithms_enabled(),
        float32_matmul_precision=torch.get_float32_matmul_precision(), bf16_supported=torch.cuda.is_bf16_supported())
    cp=score.TREE/'checkpoints/spatex_variable.pt'
    assert score.file_hash(cp)==score.CKPT_SHA
    for k in TARGETS:
        n=score.MICS[k];exp=f'spatex_variable_budget{n}'
        cfg_file=score.TREE/'experiments'/exp/'config.json'
        cfg=read(cfg_file)
        assert cfg['eval_batch_size']==8 and cfg.get('use_amp',True) and cfg.get('amp_dtype','float16')=='float16'
        if not check:
            assert score.file_hash(cfg_file)==read(HERE/'gpu-inputs.json')[k]['config']
        args=cfg['test_data']
        directory=score.get_subset_path(k);ds=SavedTSETestset(str(directory),max_n_mics=n,**{a:args[a] for a in ('alpha','d_model','azim_type')})
        with (score.OLD/'eval-A/per_scene/seg_2s'/k/exp/'per_sample.csv').open() as f:
            historical={str(r['sample_id']).zfill(6):float(r['delta_ITD_gccphat_mean']) for r in csv.DictReader(f)}
        assert set(ds.indices)==set(historical) and len(ds)==500
        model=None if check else load_model(str(cfg_file),str(cp),'cuda')
        hashes={}
        for start in (0,488):
            indices=list(range(start,start+8));ids=[ds.indices[ix] for ix in indices]
            assert ids==[f'{ix:06}' for ix in indices]
            for uid in ids:
                files=[directory/typ/(uid+ext) for typ,ext in [('mixture','.wav'),('target','.wav'),('enrollment','.wav'),('meta','.json')]]
                hashes[uid]=[score.file_hash(p) for p in files]
                assert hashes[uid]==[manifest[str(p.relative_to(score.DATA/'extracted'))] for p in files]
            if check:continue
            sealed=read(HERE/'gpu-inputs.json')[k]['inputs']
            assert all(hashes[uid]==sealed[uid] for uid in ids)
            host=[ds[ix] for ix in indices]
            for precision,batchsize in [('native-amp',8),('fp32',1),('amp',1),('amp',8),('fp32',8)]:
                arm=f'{k}-{start}-{precision}-b{batchsize}'
                native=precision=='native-amp'
                set_tf32(torch,matmul=native and gpu_runtime['matmul_tf32'],cudnn=native and gpu_runtime['cudnn_tf32'])
                FOLDER.mkdir(exist_ok=True)
                bind=dict(script=score.file_hash(Path(__file__)),config=score.file_hash(cfg_file),weights=score.CKPT_SHA,
                          runtime={**gpu_runtime,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,
                                   'cudnn_tf32':torch.backends.cudnn.allow_tf32,'float32_matmul_precision':torch.get_float32_matmul_precision()},
                          inputs=[hashes[uid] for uid in ids],torch=str(torch.__version__),
                          subset=k,scene_ids=list(ids),precision=precision,batch_size=batchsize)
                def measure(j,group):
                    torch.cuda.reset_peak_memory_stats()
                    data={}
                    b=array_agnostic_collate_fn(host[j:j+len(group)])
                    mix,gt,en,cue,mask,xyz,_=unpack_batch(b,'cuda')
                    with torch.inference_mode(),torch.autocast('cuda',enabled=precision!='fp32',dtype=torch.float16):
                        out,loss=model(mix,gt,en,cue,mic_mask=mask,mic_xyz=xyz,**model_auxiliary_kwargs(b,'cuda'))
                    assert torch.isfinite(out).all() and torch.isfinite(loss)
                    official=_spatial_metric_values(itd_gccphat,out.float(),gt.float(),mask,score.FS)
                    pairs=np.triu_indices(n,1)
                    for pos,uid in enumerate(group):
                        wave=out[pos].float().cpu().numpy().copy()
                        est=signed_lags(score.pair_lags(wave,pairs,compute_itd_gccphat,torch))
                        ref=signed_lags(score.pair_lags(gt[pos].float().cpu().numpy(),pairs,compute_itd_gccphat,torch))
                        value=125*float(np.abs(np.array(est)-ref).mean())
                        cpu=read(CPU_B/k/(uid+'.json'))
                        assert cpu['subset']==k and cpu['scene']==uid and cpu['hashes']==[hashes[uid][i] for i in (0,1,3,2)]
                        cpu_wave=np.load(CPU_B/k/(uid+'.npy'),allow_pickle=False)
                        assert score.digest(cpu_wave.tobytes())==cpu['wave_sha256'] and ref==cpu['ref']
                        diff=wave.astype('float64')-cpu_wave.T
                        data[uid]=dict(cpu_lag=cpu['pred'],cpu_us=cpu['native_us'],cpu_wave_relative_l2=float(
                            np.linalg.norm(diff)/max(np.linalg.norm(cpu_wave),1e-12)),official=official[pos],independent=value,archived=historical[uid],lag=est,
                                       wave_sha256=score.digest(wave.tobytes()))
                        with atomic(FOLDER/(arm+'-'+uid+'.npy')) as stream:
                            np.save(stream,wave,allow_pickle=False)
                    return data,torch.cuda.max_memory_allocated()/2**20
                results[arm]=run_batches(FOLDER,arm,bind,ids,batchsize,measure,torch.cuda.OutOfMemoryError)
            if not check:torch.cuda.empty_cache()
        cohort[k]=dict(config=score.file_hash(cfg_file),inputs=hashes)
    if check:
        assert not torch.cuda.is_initialized()
        put(HERE/'gpu-inputs.json',cohort)
        return
    verdict={}
    for k in TARGETS:
        for start in (0,488):
            g={name:results[f'{k}-{start}-{name}'] for name in ('native-amp-b8','amp-b8','amp-b1','fp32-b8','fp32-b1')}
            bound=all(v['status']=='measured' for v in g.values())
            off=g['native-amp-b8']['scenes']
            orig=len(off)==8 and all(abs(x['official']-x['archived'])<1e-4 for x in off.values())
            scorers=all(abs(x['official']-x['independent'])<1e-4 for v in g.values() for x in v['scenes'].values())
            diffs={}
            if orig and scorers:
                for a,b in [('native-amp-b8','amp-b8'),('amp-b8','fp32-b8'),('amp-b1','fp32-b1'),('amp-b8','amp-b1'),('fp32-b8','fp32-b1')]:
                    if any(g[arm]['status']!='measured' for arm in (a,b)): continue
                    pairs=[(x,g[b]['scenes'][i]) for i,x in g[a]['scenes'].items()]
                    diffs[a+'/'+b]=dict(lag_vectors_changed=sum(x['lag']!=y['lag'] for x,y in pairs),
                                         waveforms_changed=sum(x['wave_sha256']!=y['wave_sha256'] for x,y in pairs),
                                         mean_signed_ditd_us=sum(x['independent']-y['independent'] for x,y in pairs)/8)
                if g['fp32-b1']['status']=='measured':
                    pair=g['fp32-b1']['scenes'].values()
                    diffs['gpu-fp32-b1/cpu-fp32-b1']=dict(lag_vectors_changed=sum(x['lag']!=x['cpu_lag'] for x in pair),
                        mean_signed_ditd_us=sum(x['independent']-x['cpu_us'] for x in pair)/8)
            verdict[f'{k}-{start}']=dict(complete=bound,archived_amp_reproduced=orig,scorers_agree=scorers,comparisons=diffs)
    write_json(HERE/'gpu-factorial.json',verdict)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');run(p.parse_args().check)
