"""Real-input validation of full MC masks, literal mask loss and author MVDR.

This is a software fixture with oracle activity, not a trained MCA benchmark.
The original NSD model is not replaced or trained by this component test.
"""
import importlib
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from evaluation.io import digest
from .upstream import MCSeparator
from .paper_objective import ratio_mask_target,paper_joint_loss
from .author_mvdr import beamform


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='results/metrics/mca_mask_mvdr_contract_v2')
    args=parser.parse_args()
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(2026);np.random.seed(2026)
    torch.cuda.manual_seed_all(2026)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    folder=Path('vendor/notsofar_challenge/sample_data/css_train_set')
    metadata=next(folder.glob('*.json'));spec=json.loads(metadata.read_text());hashes={str(metadata):digest(metadata)}
    def field(name):
        info=spec['columns'][name];path=metadata.with_suffix('.'+name)
        hashes[str(path)]=digest(path)
        value=np.fromfile(path,dtype=info['dtype']).reshape(info['shape']).astype('float32')
        if name+'_scale' in spec['columns']:
            value/=float(spec['columns'][name+'_scale']['values'])
        return value
    mixture=field('mixture');early=field('gt_spk_direct_early_echoes');activity=field('gt_spk_activity_scores')
    if mixture.shape!=(160000,7) or early.shape!=(160000,7,3) or activity.shape!=(160000,3):
        raise ValueError('Original sample shape changed')
    intervals=[(0,48000),(112000,160000)]
    audio=torch.stack([torch.from_numpy(mixture[a:b].T.copy()) for a,b in intervals]).cuda()
    source=torch.stack([torch.from_numpy(early[a:b,0,:].T.copy()) for a,b in intervals]).cuda()
    model=MCSeparator(channels=7,speakers=3).cuda()
    frontend=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    stft=frontend.STFT(1024,256,window='hann',normalize=True).cuda()
    with torch.no_grad():
        real,imag=stft(audio,cplx=True);z=torch.complex(real,imag)
        real,imag=stft(source,cplx=True);reference=torch.complex(real,imag).abs()
    times=np.arange(z.shape[-1])*256+512
    scores=torch.stack([torch.from_numpy(activity[a+times].T.copy()) for a,b in intervals]).cuda()
    # Official annotations: -1=silence,0=borderline,1=speech. Borderline is an
    # uncertain prior=0 only; affected frames are excluded from supervised loss.
    if not torch.isin(scores,torch.tensor([-1.,0.,1.],device='cuda')).all():
        raise ValueError('Unexpected original activity-score encoding')
    labels=(scores>0).float()
    valid=(scores!=0).all(dim=1)
    if not valid.any(dim=1).all():raise ValueError('No unambiguous supervised frames')
    target=ratio_mask_target(reference,z[:,0].abs())
    # Oracle training activity only. No fake NSD logits or random embeddings.
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();begin=time.perf_counter()
    trace=[]
    for step in range(3):
        model.train();optimizer.zero_grad(set_to_none=True)
        masks=model(z.permute(0,1,3,2),labels)
        pieces=[paper_joint_loss(labels[i:i+1,:,valid[i]],labels[i:i+1,:,valid[i]],
            masks['speech_masks'][i:i+1,:,:,valid[i]],target[i:i+1,:,:,valid[i]],1.) for i in range(len(audio))]
        losses={key:sum(part[key]*valid[i].sum() for i,part in enumerate(pieces))/valid.sum()
            for key in pieces[0]}
        losses['total'].backward()
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError('Invalid full-network mask-loss gradient')
        # Record the unsupervised noise rows instead of inventing a loss for them.
        final_grad=model.network.linear.weight.grad
        noise_gradient=float(final_grad[-513:].abs().max())
        optimizer.step();torch.cuda.synchronize()
        row=dict(step=step+1,mask_mae=float(losses['mask_mae'].detach()),
            oracle_activity_bce=float(losses['bce'].detach()),noise_head_max_gradient=noise_gradient)
        trace.append(row);print(json.dumps(row),flush=True)
    seconds=time.perf_counter()-begin
    checkpoint=root/'software_fixture.pt'
    torch.save(dict(kind='MC_mask_objective_software_fixture_not_trained_baseline',
        model={k:v.detach().cpu() for k,v in model.state_dict().items()},
        optimizer=optimizer.state_dict(),seed=2026,source_audio_hashes=hashes,
        original_paper_reproduction=False),checkpoint)
    model.eval()
    with torch.inference_mode():masks=model(z.permute(0,1,3,2),labels)
    beamforming=[]
    for i in range(len(intervals)):
        start=time.perf_counter()
        result,provenance=beamform(z[i].cpu().numpy().astype(np.complex128),
            masks['speech_masks'][i].cpu().numpy().astype(np.float64),
            masks['noise_mask'][i:i+1].cpu().numpy().astype(np.float64))
        path=root/f'item_{i}.npz'
        np.savez_compressed(path,enhanced_stft=result,
            speech_masks=masks['speech_masks'][i].cpu().numpy(),noise_mask=masks['noise_mask'][i].cpu().numpy())
        beamforming.append(dict(item=i,seconds=time.perf_counter()-start,shape=list(result.shape),
            finite=bool(np.isfinite(result).all()),artifact=str(path),sha256=digest(path),**provenance))
    result=dict(status='completed_real_mask_objective_and_author_MVDR_software_contract',
        full_MC_parameters=sum(p.numel() for p in model.parameters()),config=model.conformer_config,
        actual_source_intervals_samples=intervals,sample_rate=16000,input_shape=list(audio.shape),
        stft_shape=list(z.shape),activity_shape=list(labels.shape),reference_shape=list(target.shape),
        conditioning='oracle activity from the original sample; not estimated NSD',
        activity_encoding='Author -1 silence,0 borderline,1 speech; borderline zero prior, excluded from supervised losses',
        supervised_unambiguous_frames=valid.sum(dim=1).tolist(),
        excluded_borderline_frames=(~valid).sum(dim=1).tolist(),
        training_target='Original NOTSOFAR direct-plus-early source magnitude ratio at reference0',
        source_mask_values_above_one=int((target>1).sum()),target_ratio_max=float(target.max()),
        noise_loss='Absent in DCF printed Eqs21-24; not invented; zero noise-head gradient explicitly retained',
        joint_NSD_training=False,original_MCA_training=False,dataset_performance_metrics=None,
        updates=trace,optimizer_seconds=seconds,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),beamforming=beamforming,
        checkpoint_sha256=digest(checkpoint),checkpoint_is_software_fixture=True,
        source_audio_hashes=hashes,source_hashes={p:digest(p) for p in [__file__,
            'baselines/mca_dcf_ds/paper_objective.py','baselines/mca_dcf_ds/author_mvdr.py',
            'baselines/mca_dcf_ds/upstream.py',frontend.__file__]},
        limitation='Unconfirmed MC width/depth and noise supervision; 3updates on one released sample cannot establish original trained performance.')
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','full_MC_parameters','optimizer_seconds','peak_gpu_allocated_bytes']}),flush=True)


if __name__=='__main__':main()
