"""Original pretrained backbone validation; full PATSE is intentionally not claimed."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from evaluation.io import load_audio,read_jsonl,digest
from .tiger_backbone import load_backbone

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint-dir',default='checkpoints/tiger')
    p.add_argument('--output',default='results/logs/patse_tiger_backbone_smoke.json')
    p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,default=2026);a=p.parse_args()
    torch.manual_seed(a.seed);torch.set_num_threads(4)
    model,provenance=load_backbone(a.checkpoint_dir,a.device)
    case=json.loads(Path('configs/arraydps_overlap_candidates.json').read_text())[0]
    s=next(s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss' and s['session']==case['session'])
    audio,sr=load_audio(s['recordings'][0],case['start'],case['end'],channels=[0])
    if sr!=model.sample_rate:raise ValueError('No implicit resampling')
    x=torch.as_tensor(audio[:,0],device=a.device)[None]
    if a.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    t=time.perf_counter()
    with torch.inference_mode():y=model(x)
    if a.device.startswith('cuda'):torch.cuda.synchronize()
    if not torch.isfinite(y).all() or y.shape!=(1,2,len(audio)):raise RuntimeError('Invalid backbone output')
    result=dict(provenance,seed=a.seed,parameters=sum(p.numel() for p in model.parameters()),
        session=s['session'],start=case['start'],end=case['end'],channel_subset=[0],
        input_shape=list(x.shape),output_shape=list(y.shape),seconds=time.perf_counter()-t,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,
        torch=str(torch.__version__),paper_PATSE_metrics=None,
        note='Two-source mono backbone only. PATSE spatial encoder and one-target decoder are not reproduced. Upstream force-mask-sum-to-one becomes identity for one output; do not simply change num_sources to1.')
    out=Path(a.output);out.write_text(json.dumps(result,indent=2));np.savez_compressed(out.with_suffix('.npz'),outputs=y.cpu().numpy())
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
