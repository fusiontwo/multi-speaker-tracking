"""Train and validate the full 3 s MC separation component on pinned original simulation shards."""
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from baselines.mca_dcf_ds.paper_objective import paper_joint_loss, ratio_mask_target
from baselines.mca_dcf_ds.upstream import MCSeparator
from evaluation.io import digest, write_jsonl

ROOT=Path('results/metrics/mca_original_simulation')
INPUT=Path('data_external/notsofar_simulation_ranges/receipt.json')


def example(row,stft):
    path=Path(row['arrays'])
    if digest(path)!=row['arrays_sha256'] or digest(row['metadata'])!=row['metadata_sha256']:
        raise ValueError('Changed original simulation bytes')
    spec=json.loads(Path(row['metadata']).read_text())['columns']
    with np.load(path) as arrays:
        def physical(k):
            return arrays[k].astype(np.float32)/float(spec[k+'_scale']['values'])
        mix=torch.from_numpy(physical('mixture').T.copy())[None]
        early=torch.from_numpy(physical('gt_spk_direct_early_echoes')[:,0,:].T.copy())[None]
        scores=torch.from_numpy(arrays['gt_spk_activity_scores'].copy())
    if (mix.shape!=(1,7,48000) or early.shape!=(1,3,48000) or scores.shape!=(48000,3)
            or not row['within_quantization_bound'] or not torch.isin(scores,torch.tensor([-1,0,1])).all()):
        raise ValueError('Incompatible original three-slot 7ch supervision')
    with torch.no_grad():
        z=torch.complex(*stft(mix,cplx=True))
        ref=torch.complex(*stft(early,cplx=True)).abs()
    tag=scores[torch.arange(z.shape[-1])*256+512].T[None]
    valid=(tag!=0).all(dim=1)[0]
    if not valid.any():raise ValueError('No unambiguous supervision in registered window')
    return z.permute(0,1,3,2),ratio_mask_target(ref,z[:,0].abs()),(tag>0).float(),valid


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    rows=json.loads(INPUT.read_text())['records']
    if len(rows)!=12:raise ValueError('Requires all registered official train and validation clips')
    torch.manual_seed(2026);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    model=MCSeparator(channels=7,speakers=3)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    frontend=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    stft=frontend.STFT(1024,256,window='hann',normalize=True)
    items=[(row,example(row,stft)) for row in rows]
    traces=[]
    for stage in ['val_initial','train','val_after_train']:
        train=stage=='train'
        model.train(train)
        for row,(z,ref,activity,valid) in items:
            if row['split']!=('train' if train else 'val'):continue
            start=time.perf_counter()
            with torch.set_grad_enabled(train):
                if train:optimizer.zero_grad(set_to_none=True)
                masks=model(z,activity)['speech_masks']
                objective=paper_joint_loss(activity[:,:,valid],activity[:,:,valid],masks[:,:,:,valid],ref[:,:,:,valid])
                if train:
                    objective['total'].backward()
                    if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise ValueError('Nonfinite gradient')
                    if model.network.linear.weight.grad[-513:].abs().max()!=0:raise ValueError('Unspecified noise head received direct mask supervision')
                    optimizer.step()
                error=(masks-ref).abs().detach().mean(dim=(0,1,2))
                concurrency=activity[0].sum(0)
                strata={str(n):dict(frames=int((valid&(concurrency==n)).sum()),mae_sum=float(error[valid&(concurrency==n)].sum())) for n in range(4)}
                traces.append(dict(stage=stage,source=row['source'],start_sample=row['start_sample'],array_sha256=row['arrays_sha256'],
                    frames=int(valid.sum()),ambiguous_frames=int((~valid).sum()),concurrency=strata,
                    oracle_activity_bce=float(objective['bce'].detach()),mask_mae=float(objective['mask_mae'].detach()),
                    above_one_ratio=float((ref[:,:,:,valid]>1).float().mean()),seconds=time.perf_counter()-start))
        print(stage,sum(t['stage']==stage for t in traces),flush=True)
    checkpoint=ROOT/'separator.pt'
    tmp=checkpoint.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(),conformer=model.conformer_config,seed=2026,updates=6,
        role='Original simulation crop pilot with oracle activity',original_paper_reproduction=False),tmp)
    tmp.replace(checkpoint)
    write_jsonl(ROOT/'clip_scores.jsonl',traces)
    result={}
    for stage in ['val_initial','train','val_after_train']:
        group=[r for r in traces if r['stage']==stage]
        result[stage]=dict(windows=len(group),scenes=len({r['source'] for r in group}),frames=sum(r['frames'] for r in group),
            frame_weighted_mask_mae=sum(r['frames']*r['mask_mae'] for r in group)/sum(r['frames'] for r in group))
    summary=dict(stages=result,checkpoint_sha256=digest(checkpoint),data_sha256=digest(INPUT),records_sha256=digest(ROOT/'clip_scores.jsonl'),
        model_parameters=sum(p.numel() for p in model.parameters()),source_sha256=digest(__file__),seed=2026,device='CPU',
        optimizer='Adam, 1e-4, batch size one. Six windows in official train order. Validation before and after optimization, frozen selection. No selection on validation result.',
        scope='Separation branch with original ternary oracle activity. Exclude borderline frame centres. No estimated NSD, noise loss, RTM, teacher or KD update. No model score on the full original benchmark. Full MC width/depth follows predecessor source because matching task configuration is unavailable.')
    temp=ROOT/'summary.tmp';temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(ROOT/'summary.json')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
