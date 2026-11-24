"""MCA Figure1(c): NSD -> long-term spatial masks -> Eqs10-13.

The frozen NSD is a qualified SC-checkpoint component, not the unavailable
independent RTM. This experiment closes the missing processing order without
calling it a complete trained MCA reproduction. No reference labels are read
during inference. Original released cACGMM/WPE numerics remain unchanged.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from evaluation.io import digest, load_audio, read_jsonl, write_jsonl
from baselines.mca_dcf_ds.adaptation_prior import combine_windows, gate_overlap, sample_times
from baselines.mca_dcf_ds.session_nsd import binary_segments
from baselines.mca_dcf_ds.spatial_streaming import array_digest

DEFAULT = Path('results/metrics/nsd_initialized_spatial')
SOURCES = [__file__, 'baselines/mca_dcf_ds/official_spatial.py',
    'baselines/mca_dcf_ds/adaptation_prior.py', 'baselines/mca_dcf_ds/session_nsd.py',
    'baselines/mca_dcf_ds/spatial_streaming.py', 'configs/evaluation.json']


def original_windows(duration):
    """Author gen_rttm.py including the extra final overlap on exact multiples."""
    if not np.isfinite(duration) or duration < 90:
        raise ValueError('Original long-recording recipe requires >=90s; short-input rule is unpublished')
    count = int((duration-90)/45)+1
    return [(45.*i, 45.*i+90.) for i in range(count)]+[(45.*count, float(duration))]


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    base = json.loads(Path('results/metrics/estimated_spatial_full/plan.json').read_text())
    entries = []
    for old in base:
        split, index = old['split'], old['index']
        nsd = Path('results/metrics/nsd_full_cohort')/split/f'{index:03d}'/'nsd'
        result = json.loads((nsd/'summary.json').read_text())
        prediction = read_jsonl(nsd/'predictions.jsonl')[0]
        for key in ('dataset', 'session', 'recording'):
            if prediction[key] != old['input'][key]: raise ValueError('NSD/audio identity mismatch')
        if prediction['conditioning'] != 'estimated': raise ValueError('No oracle initialization')
        if len(result['speakers']) != old['estimated_count']: raise ValueError('Inherited identity mismatch')
        entries.append(dict(split=split, index=index, input=old['input'],
            source_audio_sha256=old['source_audio_sha256'], nsd=str(nsd),
            nsd_hashes={name:digest(nsd/name) for name in ['summary.json','predictions.jsonl','stitched.npz']},
            estimated_count=old['estimated_count']))
    (root/'plan.json').write_text(json.dumps(entries, indent=2)+'\n')
    source = 'vendor/cacgmm_refinement'
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        source_hashes={str(p):digest(p) for p in SOURCES}, plan_sha256=digest(root/'plan.json'),
        original_spatial_commit=subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip(),
        original_window_source_sha256=digest(source+'/local/gen_rttm.py'),
        cohort='All6dev/54test LibriCSS recordings; post-hoc extension, not untouched test',
        initialization='Frozen actual qualified NSD predictions, not SC activity and not ground truth',
        paper_mapping='MCA Fig1(c), Eqs9-13; SI-SSD LSC path distinct from GSS+RC alternative',
        spatial_window_seconds=90, spatial_hop_seconds=45, spatial_threshold=.2, nsd_threshold=.5,
        long_window_tail='Literal author gen_rttm.py including final overlapping remainder',
        reduction='Mean raw TF posterior across frequencies; exact sample-partition overlap mean before threshold',
        geometry='No DOA/microphone geometry required or invented', physical_channels=list(range(7)),
        precision='Unchanged author float64 WPE/cACGMM', seed=2026,
        alignment='Native STFT center +/-8ms cells, exact sample partition; original half-hop alignment not specified',
        initializer_limit='SC-DCF checkpoint NSD branch, not verified independent RTM; inherited speaker identities',
        masking_limit='Original source-activity constraint during EM, unconstrained final prediction',
        missing_nsd='Exclude unsupported NSD tail from Eq13 clean prior',
        original_paper_reproduction=False)
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps(dict(frozen_recordings=len(entries),gt_read=False)),flush=True)


def verify(root):
    protocol=json.loads((root/'protocol.json').read_text())
    if digest(root/'plan.json')!=protocol['plan_sha256']: raise ValueError('Plan changed')
    for path,expected in protocol['source_hashes'].items():
        if digest(path)!=expected: raise ValueError('Source changed: '+path)
    return protocol, json.loads((root/'plan.json').read_text())


def child(root, ordinal, frequency_block=None):
    import cupy as cp
    from baselines.mca_dcf_ds.official_spatial import spatial_window
    protocol,plan=verify(root);entry=plan[ordinal];item=entry['input']
    out=root/entry['split']/f"{entry['index']:03d}";out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter(); nsd=Path(entry['nsd'])
    for name,expected in entry['nsd_hashes'].items():
        if digest(nsd/name)!=expected: raise ValueError('Frozen NSD changed')
    if digest(item['audio_path'])!=entry['source_audio_sha256']: raise ValueError('Source audio changed')
    summary=json.loads((nsd/'summary.json').read_text());speakers=summary['speakers']
    predicted=read_jsonl(nsd/'predictions.jsonl')[0]['segments']
    data=np.load(nsd/'stitched.npz'); nsd_activity=data['activity']; nsd_edges=sample_times(data['boundaries_seconds'],16000)
    duration=int(sample_times(item['duration'],16000)); windows=[];audit=[]
    np.random.seed(2026);cp.random.seed(2026)
    for i,(a,b) in enumerate(original_windows(item['duration'])):
        start=time.perf_counter();wave,rate=load_audio(dict(audio_paths=[item['audio_path']]),a,b)
        if rate!=16000 or wave.shape[1]!=7: raise ValueError('Original ordered7ch16k input required')
        prior=np.zeros((len(speakers),len(wave)),bool)
        for segment in predicted:
            lo=max(0,round((segment['start']-a)*rate));hi=min(len(wave),round((segment['end']-a)*rate))
            if hi>lo: prior[speakers.index(segment['speaker']),lo:hi]=True
        masks,info=spatial_window(wave,prior,frequency_block=frequency_block)
        if masks.shape[0]!=len(speakers)+1: raise ValueError('Speaker/noise mask mismatch')
        means=masks.mean(-1,dtype=np.float64)
        start_sample=int(sample_times(a,rate));end_sample=int(sample_times(b,rate))
        centers=start_sample+np.arange(masks.shape[1])*256-256
        edges=np.r_[centers-128,centers[-1]+128]
        path=out/f'window_{i:03d}.npz'
        np.savez_compressed(path,frequency_mean=means,cell_edges_samples=edges,
            initialization_samples=np.packbits(prior,axis=-1),initialization_length=len(wave))
        windows.append(dict(posterior=means[:-1],cell_edges=edges,start=start_sample,end=end_sample))
        audit.append(dict(index=i,start=a,end=b,statistics=str(path),sha256=digest(path),
            raw_mask_sha256=array_digest(masks),raw_mask_shape=list(masks.shape),
            initial_active_samples=prior.sum(-1).tolist(),wall_seconds=time.perf_counter()-start,**info))
        del masks,wave,prior
        (out/'progress.json').write_text(json.dumps(dict(completed_windows=len(audit),windows=audit),indent=2)+'\n')
    edges,spatial,coverage=combine_windows(windows,duration,nsd_edges)
    centers=(edges[:-1]+edges[1:])/2
    valid=(centers>=nsd_edges[0])&(centers<nsd_edges[-1])
    sampled_nsd=np.zeros((nsd_activity.shape[0],len(centers)),np.float64)
    positions=np.searchsorted(nsd_edges,centers[valid],side='right')-1
    sampled_nsd[:,valid]=nsd_activity[:,positions]
    activity,overlap,clean=gate_overlap(spatial,sampled_nsd)
    clean[:,~valid]=False
    np.savez_compressed(out/'activity.npz',boundaries_samples=edges,spatial_probability=spatial,
        window_coverage=coverage,nsd_probability=sampled_nsd,nsd_supported=valid,
        spatial_activity=activity,nsd_overlap=overlap,clean_activity=clean)
    prediction=dict(**{k:item[k] for k in ['dataset','session','recording']},
        baseline='qualified_NSD_then_MCA_spatial_Eq9_11',status='completed',conditioning='estimated',
        run_id=str(out),model_kind='statistical_with_frozen_neural_initialization',
        checkpoint_sha256=summary['prediction']['checkpoint_sha256'],
        segments=binary_segments(activity,speakers,edges/16000),
        experiment_profile='Paper spatial equations with qualified NSD initialization; not full trained MCA',
        original_paper_reproduction=False)
    (out/'prediction.json').write_text(json.dumps(prediction,indent=2)+'\n')
    result=dict(status='completed_qualified_spatial_equations',entry=entry,speakers=speakers,windows=audit,
        protocol_sha256=digest(root/'protocol.json'),additional_seconds=time.perf_counter()-started,
        initializer_seconds=summary['prediction']['runtime_seconds']+summary['frontend_seconds'],
        peak_gpu_memory_bytes=None,FLOPs=None,
        artifact_hashes={str(p):digest(p) for p in [out/'activity.npz',out/'prediction.json']},
        original_paper_reproduction=False)
    (out/'run.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(completed=str(out),windows=len(audit),seconds=result['additional_seconds'])),flush=True)


def run(root, split):
    protocol,plan=verify(root);commands=[];begin=time.perf_counter()
    folder=root/'execution';folder.mkdir(exist_ok=True)
    for ordinal,entry in enumerate(plan):
        if entry['split']!=split: continue
        out=root/split/f"{entry['index']:03d}"
        if out.exists():
            done=json.loads((out/'run.json').read_text())
            if done['protocol_sha256']!=digest(root/'protocol.json'): raise ValueError('Completed run mismatch')
            for name,h in done['artifact_hashes'].items():
                if digest(name)!=h: raise ValueError('Changed completed output')
            continue
        command=[sys.executable,'-m','experiments.nsd_initialized_spatial','child','--root',str(root),'--index',str(ordinal)]
        started=time.perf_counter()
        with (folder/f'{split}_{ordinal:03d}.log').open('w') as log:
            process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        event=dict(command=command,ordinal=ordinal,returncode=process.returncode,seconds=time.perf_counter()-started)
        commands.append(event)
        with (folder/'attempts.jsonl').open('a') as stream: stream.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
        if process.returncode: raise RuntimeError('Recorded failed attempt; see child log')
    predictions=[json.loads((root/split/f"{entry['index']:03d}"/'prediction.json').read_text())
        for entry in plan if entry['split']==split]
    write_jsonl(root/split/'predictions.jsonl',predictions)
    with (folder/f'{split}_evaluation.log').open('w') as log:
        subprocess.run(['.venv/bin/python','-m','evaluation.run','--predictions',str(root/split/'predictions.jsonl'),
            '--output',str(root/split/'evaluation')],check=True,stdout=log,stderr=subprocess.STDOUT)
    (root/split/'completion.json').write_text(json.dumps(dict(status='completed_qualified_spatial_cohort',
        recordings=len(predictions),protocol_sha256=digest(root/'protocol.json'),
        batch_seconds=time.perf_counter()-begin,predictions_sha256=digest(root/split/'predictions.jsonl'),
        original_paper_reproduction=False),indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','child'])
    p.add_argument('--root',type=Path,default=DEFAULT);p.add_argument('--split',choices=['dev','test'])
    p.add_argument('--index',type=int);p.add_argument('--frequency-block',type=int);a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='child':child(a.root,a.index,a.frequency_block)
    elif a.split:run(a.root,a.split)
    else:raise ValueError('Explicit split required')


if __name__=='__main__':main()
