"""Real whole-session precursor NSD inference with explicit oracle priors.

NSD tensors in the public SC checkpoint are used, with actual Kaldi i-vectors.
They are not the independently trained RTM NSD checkpoint. This is not MCA-DCF-DS,
counting from unknown speakers, or a fair diarizer benchmark.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from evaluation.io import read_jsonl,write_jsonl,digest


def overlap_mean(probabilities, starts, total_frames):
    if probabilities.ndim!=3 or len(probabilities)!=len(starts):raise ValueError('Window dimension mismatch')
    if not np.isfinite(probabilities).all() or (probabilities<0).any() or (probabilities>1).any():
        raise ValueError('Need probabilities')
    width=probabilities.shape[-1];sums=np.zeros((probabilities.shape[1],total_frames),np.float64)
    counts=np.zeros(total_frames,np.int32)
    for data,start in zip(probabilities,starts):
        if not isinstance(start,(int,np.integer)) or not 0<=start<=total_frames-width:raise ValueError('Invalid interval')
        sums[:,start:start+width]+=data;counts[start:start+width]+=1
    if not counts.all():raise ValueError('Uncovered frames cannot be filled with invented silence')
    return sums/counts[None],counts


def main():
    p=argparse.ArgumentParser();p.add_argument('--frontend',default='results/metrics/mca_real_frontend')
    p.add_argument('--output',default='results/metrics/nsd_real_oracle_diagnostic')
    p.add_argument('--hop-frames',type=int,default=93);p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--prior-overlap-policy',choices=['remove','retain'],default='remove')
    a=p.parse_args();start_time=time.perf_counter()
    frontend=Path(a.frontend);meta=json.loads((frontend/'metadata.json').read_text())
    x=np.load(frontend/'features.npz');speakers=meta['speakers'];N=len(x['fbank']);T=800
    if len(speakers)!=4 or N<T or not 0<a.hop_frames<=T or not 0<a.threshold<1:
        raise ValueError('This validation adapter requires four actual enrolled speakers and complete 800-frame windows')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    starts=list(range(0,N-T+1,a.hop_frames))
    if starts[-1]!=N-T:starts.append(N-T)
    initial_activity=x['initial_activity'].copy()
    if a.prior_overlap_policy=='remove':initial_activity[:,initial_activity.sum(0)>=2]=0
    np.savez_compressed(out/'windows.npz',fbank=np.stack([x['fbank'][i:i+T].T for i in starts]),
        ivectors=np.repeat(x['ivectors'][None],len(starts),axis=0),
        initial_activity=np.stack([initial_activity[:,i:i+T] for i in starts]))
    times=np.stack([x['decision_times_seconds'][i:i+T] for i in starts])
    windows_meta=dict(meta,window_speaker_ids=[speakers]*len(starts),frame_times_seconds=times.tolist(),
        window_starts_frames=starts,window_length_frames=T,hop_frames=a.hop_frames,
        prior_overlap_policy=a.prior_overlap_policy,
        source='remove follows the author --remove_overlap decode setting; retain is a separate conditioning ablation')
    (out/'windows.json').write_text(json.dumps(windows_meta))
    cmd=['.venv-gpu/bin/python','-m','baselines.mca_dcf_ds.run','nsd','--inputs',str(out/'windows.npz'),
        '--metadata',str(out/'windows.json'),'--output',str(out/'probabilities.npz')]
    (out/'command.json').write_text(json.dumps(cmd,indent=2))
    with (out/'inference.log').open('w') as f:subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
    result=np.load(out/'probabilities.npz')
    probabilities,counts=overlap_mean(result['activity'],starts,N)
    step=meta['fbank_provenance']['frame_shift_ms']/1000
    segments=[]
    for speaker,track in zip(speakers,probabilities):
        edges=np.diff(np.pad((track>a.threshold).astype(np.int8),(1,1)))
        for i,j in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            segments.append(dict(speaker=speaker,start=float(i*step),end=float(j*step)))
    info=json.loads((out/'probabilities.npz.json').read_text())
    prediction=dict(dataset=meta['dataset'],session=meta['session'],recording=meta['recording'],
        baseline='DCF_precursor_NSD_oracle_conditioned_component',run_id=out.name,status='completed',
        checkpoint_sha256=info['checkpoint_sha256'],conditioning=meta['conditioning'],
        experiment_profile='SC checkpoint NSD component diagnostic with oracle activity/identities; not the separately trained RTM NSD, MCA or unknown-speaker discovery',
        checkpoint_role=info['role'],checkpoint_provenance_limit=info['provenance_limit'],
        segments=segments,threshold=a.threshold,hop_frames=a.hop_frames,
        prior_overlap_policy=a.prior_overlap_policy,
        frontend_metadata_sha256=digest(frontend/'metadata.json'),
        source_implementation='Unmodified original NSD network; explicit sigmoid then global-identity overlap mean',
        runtime_seconds=time.perf_counter()-start_time,model_seconds=info['runtime_seconds'],
        cost_scope='window assembly+subprocess/model load+model+stitch; frontend measured separately; excludes scoring')
    write_jsonl(out/'predictions.jsonl',[prediction])
    np.savez_compressed(out/'stitched.npz',activity=probabilities,window_coverage=counts)
    cmd=['.venv/bin/python','-m','evaluation.run','--predictions',str(out/'predictions.jsonl'),'--output',str(out/'evaluation')]
    with (out/'evaluation.log').open('w') as f:subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
    summary=dict(status='completed_real_oracle_conditioned_precursor_NSD_diagnostic',
        windows=len(starts),input_frames=N,speakers=speakers,metrics=read_jsonl(out/'evaluation/metrics.jsonl'),
        note=prediction['experiment_profile'],runtime_seconds=prediction['runtime_seconds'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
