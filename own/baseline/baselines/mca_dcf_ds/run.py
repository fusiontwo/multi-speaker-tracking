"""Execute original NSD, MC Conformer validation, or long-window clustering.

These commands have separate statuses; none claims a full adapted MCA run.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from evaluation.io import digest
from .upstream import load_predecessor_nsd, MCSeparator
from .spatial_clustering import long_window_masks, activity_from_masks


def smoke(a):
    torch.manual_seed(a.seed); torch.set_num_threads(4)
    nsd, provenance = load_predecessor_nsd(a.checkpoint)
    nsd.eval(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start=time.perf_counter()
    with torch.inference_mode():
        z = nsd(torch.randn(1,40,800,device='cuda'), torch.randn(1,4,100,device='cuda'),
                torch.randint(0,2,(1,4,800),device='cuda'))
    torch.cuda.synchronize()
    nsd_info = dict(status='official_predecessor_weights_synthetic_input_only', **provenance,
        shape=list(z.shape), finite=bool(torch.isfinite(z).all()), seconds=time.perf_counter()-start,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    del nsd; torch.cuda.empty_cache()
    # Actual SC-sized Conformer blocks, changed only to paper MC feature/output dimensions.
    model=MCSeparator(channels=7, speakers=4).cuda().train()
    spec=torch.randn(1,7,800,513,device='cuda',dtype=torch.complex64)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start=time.perf_counter()
    out=model(spec,z.detach().sigmoid()); loss=out['speech_masks'].mean()+out['noise_mask'].mean()
    loss.backward(); torch.cuda.synchronize()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    mc_info=dict(status='MC_architecture_untrained_shape_gradient_validation_only',
        speech_shape=list(out['speech_masks'].shape),noise_shape=list(out['noise_mask'].shape),
        parameters=sum(p.numel() for p in model.parameters()),
        finite_gradients=all(bool(torch.isfinite(g).all()) for g in gradients),
        seconds=time.perf_counter()-start,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        conformer_config=model.conformer_config,source='official DCF-DS Conformer code; MC width unconfirmed')
    result=dict(seed=a.seed,torch=str(torch.__version__),nsd=nsd_info,mc_separator=mc_info,performance_metrics=None)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


def nsd_infer(a):
    model,provenance=load_predecessor_nsd(a.checkpoint);model.eval()
    meta=json.loads(Path(a.metadata).read_text())
    required=['fbank_provenance','ivector_provenance','initial_diarization_provenance','window_speaker_ids','frame_times_seconds','conditioning']
    if any(k not in meta for k in required) or meta['conditioning'] not in ('estimated','oracle'):
        raise ValueError('Explicit feature, embedding, initialization, timing and speaker mapping provenance required')
    x=np.load(a.inputs,allow_pickle=False)
    fbank=torch.as_tensor(x['fbank'],device='cuda',dtype=torch.float32)
    embedding=torch.as_tensor(x['ivectors'],device='cuda',dtype=torch.float32)
    prior=torch.as_tensor(x['initial_activity'],device='cuda',dtype=torch.float32)
    B,F,T=fbank.shape;S=provenance['config']['output_speaker']
    if F!=40 or T!=provenance['config']['decode_Time'] or embedding.shape!=(B,S,100) or prior.shape!=(B,S,T):
        raise ValueError('Inputs must match checkpoint time grid and NSD dimensions exactly')
    ids=meta['window_speaker_ids']; times=np.asarray(meta['frame_times_seconds'])
    if len(ids)!=B or any(len(v)!=S for v in ids) or times.shape!=(B,T) or np.any(np.diff(times,axis=-1)<=0):
        raise ValueError('Invalid window speaker/time mapping')
    if not all(bool(torch.isfinite(v).all()) for v in (fbank,embedding,prior)):
        raise ValueError('Non-finite NSD inputs')
    if torch.any((prior<0)|(prior>1)):
        raise ValueError('Initial activity outside [0,1]')
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    with torch.inference_mode():
        # Bound GPU memory without modifying any recording or model frame grid.
        out=torch.cat([model(fbank[i:i+1],embedding[i:i+1],prior[i:i+1]).cpu() for i in range(B)])
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    if not bool(torch.isfinite(out).all()):raise RuntimeError('Nonfinite NSD output')
    # The original network returns logits; original decoding applies Sigmoid.
    np.savez_compressed(a.output,activity=out.sigmoid().numpy(),logits=out.numpy(),frame_times_seconds=times)
    Path(a.output+'.json').write_text(json.dumps(dict(status='predecessor_NSD_inference_completed',
        input_sha256=digest(a.inputs),input_metadata_sha256=digest(a.metadata),**provenance,
        conditioning=meta['conditioning'],window_speaker_ids=ids,runtime_seconds=elapsed,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),seed=a.seed,
        output_semantics='activity=sigmoid(original decoder logits); logits retained separately'),indent=2))


def clustering(a):
    x=np.load(a.inputs,allow_pickle=False);cfg=json.loads(Path(a.config).read_text())
    start=time.perf_counter();masks,provenance=long_window_masks(x['stft'],x['initial_activity'],**cfg)
    np.savez_compressed(a.output,masks=masks,activity=activity_from_masks(masks))
    Path(a.output+'.json').write_text(json.dumps(dict(status='spatial_clustering_completed',
        conditioning=a.conditioning,input_sha256=digest(a.inputs),configuration=provenance,
        seconds=time.perf_counter()-start,seed=a.seed),indent=2))


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    for name in ('smoke','nsd','spatial-cluster'):
        s=sub.add_parser(name);s.add_argument('--output',required=True);s.add_argument('--seed',type=int,default=2026)
        if name in ('smoke','nsd'):
            s.add_argument('--checkpoint',default='checkpoints/dcf_ds/SC_DCF_DS.model')
        if name!='smoke':s.add_argument('--inputs',required=True)
        if name=='nsd':s.add_argument('--metadata',required=True)
        if name=='spatial-cluster':
            s.add_argument('--config',required=True);s.add_argument('--conditioning',choices=['oracle','estimated'],required=True)
    a=p.parse_args();np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(4)
    {'smoke':smoke,'nsd':nsd_infer,'spatial-cluster':clustering}[a.command](a)


if __name__=='__main__':main()
