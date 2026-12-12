"""Expand the native precision comparison to the complete released unseen-array roster."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gpu_factorial import FOLDER, write_json, set_tf32
from fp32_b import OUT as CPU,TARGETS,score,read


SIGNAL_FIELDS=('signal_noise_ratio','signal_noise_ratio_i','scale_invariant_signal_noise_ratio',
              'scale_invariant_signal_noise_ratio_i','delta_ILD_mean','delta_IPD_mean','delta_ITD_gccphat_mean',
              'reference_signal_noise_ratio','reference_signal_noise_ratio_i','reference_scale_invariant_signal_noise_ratio',
              'reference_scale_invariant_signal_noise_ratio_i','pesq_nb','stoi','n_valid_mics')


def matched_metrics(measured, archive, microphones):
    # Every signal field and the native active-microphone count must be present on both arms.
    if not set(SIGNAL_FIELDS).issubset(measured) or not set(SIGNAL_FIELDS).issubset(archive):
        raise ValueError('Missing signal metric in native or archived output')
    values={name:float(measured[name]) for name in SIGNAL_FIELDS}
    baseline={name:float(archive[name]) for name in SIGNAL_FIELDS}
    for side in (values,baseline):
        if not all(math.isfinite(v) for v in side.values()) or side['n_valid_mics']!=microphones:
            raise ValueError('Incomplete speaker-array metric row')
    return values,baseline


def precision_plan(result):
    if len(result)!=4 or not all(r['archived_amp_reproduced'] and r['scorers_agree'] for r in result.values()):
        raise ValueError('Release AMP or independent scorer control failed')
    batch=8 if all(r['complete'] for r in result.values()) else 1
    changed=any(r['comparisons'].get('native-amp-b8/amp-b8',{}).get('waveforms_changed',0) for r in result.values())
    return batch, ['fp32','amp'] if batch==1 or changed else ['fp32']


def main():
    import numpy as np
    import torch
    sys.path.insert(0,str(score.TREE))
    from src.training.dataset import SavedTSETestset,array_agnostic_collate_fn,unpack_batch,model_auxiliary_kwargs
    from src.training.network_TACDeFTAN2 import metrics
    from src.training.external_baseline_common import reference_channel_paper_metrics
    from src.helpers.utils import compute_itd_gccphat
    from pact.inference import load_model
    result=read(HERE/'gpu-factorial.json')
    bs,precisions=precision_plan(result)
    set_tf32(torch)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.75)
    ck=score.TREE/'checkpoints/spatex_variable.pt'
    assert score.file_hash(ck)==score.CKPT_SHA
    groups={}
    for subset in TARGETS:
        n=score.MICS[subset]
        exp=f'spatex_variable_budget{n}'
        cfg=score.TREE/'experiments'/exp/'config.json'
        cfg_hash=score.file_hash(cfg)
        args=read(cfg)['test_data']
        data=score.get_subset_path(subset)
        ds=SavedTSETestset(str(data),max_n_mics=n,**{k:args[k] for k in ('alpha','d_model','azim_type')})
        assert ds.indices==[f'{k:06}' for k in range(500)]
        archive=score.OLD/'eval-A/per_scene/seg_2s'/subset/exp/'per_sample.csv'
        with archive.open() as f:
            archived_rows=list(csv.DictReader(f))
        base={r['sample_id']:r for r in archived_rows}
        assert len(archived_rows)==len(base)==len(ds.indices) and set(ds.indices)==set(base)
        model=load_model(str(cfg),str(ck),'cuda')
        for precision in precisions:
            folder=FOLDER/'full'/subset/(precision+f'-b{bs}')
            folder.mkdir(parents=True,exist_ok=True)
            binding=dict(design=score.file_hash(HERE/'full-precision-registration.md'),code=score.file_hash(Path(__file__)),
                panel=score.file_hash(HERE/'gpu-factorial.json'),archive=score.file_hash(archive),config=cfg_hash,checkpoint=score.CKPT_SHA,device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),batch=bs,precision=precision,subset=subset,cudnn_tf32=torch.backends.cudnn.allow_tf32,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32)
            allrows={}
            for start in range(0,500,bs):
                ids=ds.indices[start:start+bs]
                p=folder/(str(start).zfill(6)+'.json')
                if p.exists():
                    saved=read(p)
                    assert saved['binding']==binding and list(saved['rows'])==ids
                    assert saved['digest']==hashlib.sha256(json.dumps(saved['rows'],sort_keys=True).encode()).hexdigest()
                    allrows.update(saved['rows'])
                    continue
                t=time.monotonic()
                b=array_agnostic_collate_fn([ds[k] for k in range(start,start+len(ids))])
                mix,gt,en,cue,mask,xyz,meta=unpack_batch(b,'cuda')
                assert mask.bool().all()
                cohort=0 if start<8 else (488 if 488<=start<496 else None)
                prev=None
                if cohort is not None:
                    prev=read(FOLDER/f'{subset}-{cohort}-{precision}-b{bs}.json')
                if prev is not None and prev['status']=='measured':
                    waves=[]
                    for uid in ids:
                        v=np.load(FOLDER/f'{subset}-{cohort}-{precision}-b{bs}-{uid}.npy',allow_pickle=False)
                        assert score.digest(v.tobytes())==prev['scenes'][uid]['wave_sha256']
                        waves.append(v)
                    output=torch.from_numpy(np.stack(waves)).cuda()
                else:
                    with torch.inference_mode(),torch.autocast('cuda',enabled=precision=='amp',dtype=torch.float16):
                        output,loss=model(mix,gt,en,cue,mic_mask=mask,mic_xyz=xyz,**model_auxiliary_kwargs(b,'cuda'))
                    assert torch.isfinite(output).all() and torch.isfinite(loss)
                with torch.no_grad():
                    outmetrics=metrics(mix,output,gt,mic_mask=mask,mic_xyz=xyz,metadata=meta)
                    outmetrics.update(reference_channel_paper_metrics(mix,output,gt,sample_rate=score.FS))
                vals={key:np.asarray(v,dtype='f8').reshape(-1) for key,v in outmetrics.items()}
                assert all(len(v)==len(ids) and np.isfinite(v).all() for v in vals.values())
                pairs=np.triu_indices(n,1)
                rows={}
                for i,uid in enumerate(ids):
                    assert str(meta[i]['sample_id']).zfill(6)==uid
                    cpu=read(CPU/subset/(uid+'.json'))
                    files=[data/k/(uid+e) for k,e in [('mixture','.wav'),('target','.wav'),('meta','.json'),('enrollment','.wav')]]
                    assert cpu['hashes']==[score.file_hash(f) for f in files]
                    wav=output[i].float().cpu().numpy()
                    lags=score.pair_lags(wav,pairs,compute_itd_gccphat,torch)
                    assert lags['lag']==lags['native_lag']
                    exact=125*float(np.abs(np.subtract(lags['lag'],cpu['ref'])).mean())
                    assert abs(vals['delta_ITD_gccphat_mean'][i]-exact)<1e-4
                    old=np.load(CPU/subset/(uid+'.npy'),allow_pickle=False)
                    assert score.digest(old.tobytes())==cpu['wave_sha256']
                    v,original=matched_metrics({key:a[i] for key,a in vals.items()},base[uid],n)
                    rows[uid]=dict(lag=lags['lag'],cpu_lag=cpu['pred'],cpu_us=cpu['native_us'],
                        gpu_wave=score.digest(wav.tobytes()),cpu_relative_l2=float(np.linalg.norm(wav.astype('f8')-old.T)/max(np.linalg.norm(old),1e-20)),
                        metrics=v,official_amp=original)
                write_json(p,dict(binding=binding,rows=rows,digest=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
                           seconds=time.monotonic()-t,reused_panel=prev is not None and prev['status']=='measured'))
                allrows.update(rows)
            assert sorted(allrows)==ds.indices
            groups[(subset,precision)]=allrows
        del model
        torch.cuda.empty_cache()
    summary={}
    for precision in precisions:
        rows=[r for k in TARGETS for r in groups[(k,precision)].values()]
        assert len(rows)==1000
        summary[precision]=dict(metrics={m:float(np.mean([r['metrics'][m] for r in rows])) for m in rows[0]['metrics']},
            archived_amp={m:float(np.mean([r['official_amp'][m] for r in rows])) for m in rows[0]['metrics']},
            cpu_mean_us=float(np.mean([r['cpu_us'] for r in rows])),scene_lags_different_from_cpu=sum(r['lag']!=r['cpu_lag'] for r in rows),
            mean_relative_wave_l2=float(np.mean([r['cpu_relative_l2'] for r in rows])))
    write_json(HERE/'full-precision.json',dict(admitted=True,batch=bs,scenes=1000,summary=summary,
        cpu_verification='retained separate environment, common physical machine',canonical_signal_dtype='float16-autocast',strict_change=False))

if __name__=='__main__':main()
