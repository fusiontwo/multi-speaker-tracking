"""Execute the complete model/optimizer/checkpoint/stitch contract on real sources.

NOTSOFAR's released sample supplies aligned early-image targets. They are not
the direct-path LibriCSS training targets, and this fixture is not an experiment.
"""
import argparse
from pathlib import Path
import json
import time

import numpy as np
import soundfile as sf
import torch

from evaluation.io import digest
from .runtime import ROOT
from .system import SpatialSystem, paper_config, load_trained
from .training import train_batch, atomic_save, rng_state, restore_rng
from .continuous import stitch


def sample():
    folder=ROOT/'vendor/notsofar_challenge/sample_data/css_train_set'
    metadata=next(folder.glob('*.json'));spec=json.loads(metadata.read_text())
    hashes={str(metadata):digest(metadata)}
    def read(name):
        field=spec['columns'][name];path=metadata.with_suffix('.'+name)
        if path.stat().st_size!=np.prod(field['shape'])*np.dtype(field['dtype']).itemsize:
            raise ValueError('Sample byte count mismatch')
        hashes[str(path)]=digest(path)
        return np.fromfile(path,dtype=field['dtype']).reshape(field['shape'])
    mixture=read('mixture').astype(np.float32)/float(spec['columns']['mixture_scale']['values'])
    targets=read('gt_spk_direct_early_echoes').astype(np.float32)/float(spec['columns']['gt_spk_direct_early_echoes_scale']['values'])
    activity=read('gt_spk_activity_scores')
    used=np.flatnonzero(np.any(targets!=0,axis=(0,1)))
    if len(used)!=2:raise ValueError('Do not fold three sources into two outputs')
    if np.any(activity[:,np.setdiff1d(np.arange(3),used)]>0):raise ValueError('Nonempty discarded source')
    return torch.from_numpy(mixture.T.copy()),torch.from_numpy(targets[:,0,used].T.copy()),hashes,used


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--size',choices=['small','large'],default='small')
    p.add_argument('--device',default='cuda');p.add_argument('--steps',type=int,default=3)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    if a.steps<1:raise ValueError('At least one real supervised update required')
    torch.set_num_threads(4);torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    audio,targets,hashes,used=sample()
    config=paper_config(a.size,checkpoint_layers=True)
    model=SpatialSystem(config).to(a.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    # Compare unchanged upstream execution with full-layer recomputation on
    # identical tensors and RNG before using the memory-saving path.
    parity_start=min(int(torch.where(targets.square().sum(0)>0)[0][0]),audio.shape[-1]-2048)
    x=audio[:,parity_start:parity_start+2048][None].to(a.device)
    target=targets[:,parity_start:parity_start+2048][None].to(a.device)
    model.train();config['checkpoint_layers']=False
    original,_=model.supervised_loss(x,target);original.backward()
    original_grads={k:v.grad.detach().cpu().clone() for k,v in model.named_parameters()}
    original_value=original.detach().clone();model.zero_grad(set_to_none=True)
    config['checkpoint_layers']=True
    recomputed,_=model.supervised_loss(x,target);recomputed.backward()
    torch.testing.assert_close(original_value,recomputed,rtol=0,atol=0)
    max_error=0.
    for k,v in model.named_parameters():
        torch.testing.assert_close(v.grad.cpu(),original_grads[k],rtol=2e-5,atol=2e-6)
        max_error=max(max_error,float((v.grad.cpu()-original_grads[k]).abs().max()))
    model.zero_grad(set_to_none=True)
    mixture=torch.stack([audio[:,:64000],audio[:,96000:160000]])
    reference=torch.stack([targets[:,:64000],targets[:,96000:160000]])
    # First item includes an actually empty stream; second has both speakers.
    assert reference[0,0].count_nonzero()==0 and torch.all(reference[1].square().sum(-1)>0)
    if a.device.startswith('cuda'):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    begin=time.perf_counter();trace=[]
    initial={k:v.detach().clone() for k,v in model.named_parameters()}
    for step in range(a.steps):
        row=train_batch(model,optimizer,mixture,reference,a.device);row['step']=step+1
        trace.append(row);print(json.dumps(row),flush=True)
    if a.device.startswith('cuda'):torch.cuda.synchronize()
    elapsed=time.perf_counter()-begin
    changed=sum(not torch.equal(initial[k],v) for k,v in model.named_parameters())
    if changed==0:raise RuntimeError('Optimizer changed no parameter')
    path=out/'resume_probe_start.pt'
    atomic_save(dict(kind='spatialnet_supervised_contract',config=config,
        state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
        optimizer=optimizer.state_dict(),rng=rng_state(),
        source_audio_hashes=hashes,original_paper_reproduction=False),path)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    restore_rng(saved['rng']);first=torch.rand(8,device=a.device)
    restore_rng(saved['rng']);second=torch.rand(8,device=a.device)
    assert torch.equal(first,second)
    # Resume model AND optimizer and compare the next real update exactly.
    restored,_=load_trained(path,a.device,allow_contract=True)
    restored_optimizer=torch.optim.Adam(restored.parameters(),lr=.001)
    restored_optimizer.load_state_dict(saved['optimizer'])
    restore_rng(saved['rng']);model.train()
    resumed_expected=train_batch(model,optimizer,x.cpu(),target.cpu(),a.device)
    restore_rng(saved['rng']);restored.train()
    resumed_actual=train_batch(restored,restored_optimizer,x.cpu(),target.cpu(),a.device)
    assert resumed_expected==resumed_actual
    for key,value in model.state_dict().items():
        assert torch.equal(value,restored.state_dict()[key]),key
    resume_checkpoint_hash=digest(path)
    path=out/'contract.pt'
    atomic_save(dict(kind='spatialnet_supervised_contract',config=config,
        state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
        optimizer=optimizer.state_dict(),rng=rng_state(),
        source_audio_hashes=hashes,original_paper_reproduction=False),path)
    model.eval();restored.eval()
    with torch.inference_mode():
        direct=model(x);reloaded=restored(x)
        assert torch.equal(direct,reloaded)
        y,chunks=stitch(audio.to(a.device),model)
    assert y.shape==(2,160000)
    wavs=[]
    for i,stream in enumerate(y):
        wav=out/f'unscored_stream_{i}.wav';sf.write(wav,stream.numpy(),16000,subtype='FLOAT');wavs.append(wav)
    source_paths=[Path(__file__),ROOT/'baselines/spatialnet/system.py',ROOT/'baselines/spatialnet/training.py',
        ROOT/'baselines/spatialnet/continuous.py',ROOT/'baselines/spatialnet/runtime.py',
        ROOT/'vendor/nbss/models/arch/SpatialNet.py',ROOT/'vendor/nbss/models/io/loss.py']
    result=dict(status='completed_real_supervised_software_contract',size=a.size,
        parameters=sum(p.numel() for p in model.parameters()),input_shape=list(mixture.shape),
        target_shape=list(reference.shape),sample_rate=16000,source_indices=used.tolist(),
        target_type='official NOTSOFAR direct-plus-early image at reference channel 0; not paper LibriCSS direct-path corpus',
        true_empty_source_in_batch=True,supervised_updates=a.steps,
        additional_exact_resume_comparison_updates=1,trace=trace,
        changed_parameter_tensors=changed,recomputation_gradient_tensors=len(original_grads),
        gradient_parity_start_sample=parity_start,
        recomputation_max_gradient_absolute_difference=max_error,
        recomputation_gradient_tolerance=dict(rtol=2e-5,atol=2e-6),
        optimizer_resume_next_update_bitwise_equal=True,checkpoint_roundtrip_bitwise_equal=True,
        supervised_update_seconds=elapsed,full_input_samples=audio.shape[-1],chunks=chunks,
        checkpoint_sha256=digest(path),resume_probe_start_sha256=resume_checkpoint_hash,
        output_hashes={str(p):digest(p) for p in wavs},
        source_audio_hashes=hashes,source_hashes={str(p):digest(p) for p in source_paths},
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,
        dataset_metrics=None,original_paper_reproduction=False,
        limitations=['One fixed original sample, no held-out evaluation, no accuracy or generalization claim',
            'New trained contract checkpoint is rejected by ordinary inference; never presented as a baseline',
            'Full original simulation, session0 ASR checkpoint selection and training remain necessary'])
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','parameters','supervised_update_seconds','peak_gpu_allocated_bytes']}),flush=True)


if __name__=='__main__':main()
