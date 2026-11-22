"""All 60 LibriCSS recordings: estimated SC -> unchanged spatial numerics.

No annotation is loaded during inference. The original eight-state MATLAB
allocation is extended to nine ONLY when the estimated initializer supplies nine
IDs. That capacity adaptation is explicit per recording and in analysis strata.
Raw TF posteriors are consumed in memory, hashed and reduced to exact VAD decision
statistics plus frequency means; no quantized posterior is used for inference.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import soundfile as sf
from evaluation.io import digest, load_audio, write_jsonl
from baselines.mca_dcf_ds.spatial_streaming import StreamingAuthorVad, array_digest, replay_windows

ROOT = Path('results/metrics/estimated_spatial_full')
SOURCE_FILES = ['baselines/mca_dcf_ds/official_spatial.py',
                'baselines/mca_dcf_ds/author_vad.py',
                'baselines/mca_dcf_ds/spatial_streaming.py',
                'experiments/spatial_full_cohort.py', 'configs/evaluation.json']


def prepare():
    ROOT.mkdir(parents=True, exist_ok=False)
    parity = Path('results/logs/spatial_streaming_parity/summary.json')
    check = json.loads(parity.read_text())
    assert check['nine_slot_octave']['activity_equal'] and check['nine_slot_octave']['rttm_equal']
    assert check['streaming_sha256'] == digest(SOURCE_FILES[2])
    plan = []
    for split, expected in [('dev', 6), ('test', 54)]:
        initial = Path(f'results/metrics/espnet_libricss_sc_{split}')
        items = json.loads((initial/'input_plan.json').read_text())
        assert len(items) == expected
        for i, item in enumerate(items):
            prior = initial/f'{i:03d}/prior.json'
            metadata = initial/f'{i:03d}/metadata.json'
            p = json.loads(prior.read_text()); m = json.loads(metadata.read_text())
            assert p['conditioning'] == m['conditioning'] == 'estimated'
            n = len({s['speaker'] for s in p['segments']})
            assert 1 <= n <= 9
            info = sf.info(item['audio_path'])
            assert info.channels == 7 and info.samplerate == 16000
            plan.append(dict(split=split,index=i,input=item,prior=str(prior),prior_sha256=digest(prior),
                initial_metadata=str(metadata),initial_metadata_sha256=digest(metadata),
                estimated_count=n,state_capacity_extension=n>8,
                source_audio_sha256=m['source_audio_sha256']))
    protocol = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        cohort='All six development and 54 test recordings, no outcome selection',
        prior='Existing estimated original SC; zero GT conditioning',seed=2026,
        window_seconds=90,hop_seconds=45,physical_channels=list(range(7)),
        numerical_recipe='Unchanged WPE/GSS and author MATLAB postprocessor operations',
        state_capacity='Only estimated nine-ID inputs extend author state allocation 8 -> 9; report separately',
        storage='Raw posterior bytes hashed; exact VAD decision flags, frequency means, activity and RTTM retained; full TF masks not persisted',
        metric_protocol_sha256=digest('configs/evaluation.json'),
        no_tuning='Thresholds inherited before this extension; earlier SC results were already inspected; post-hoc extension, not a new untouched test',
        source_hashes={p:digest(p) for p in SOURCE_FILES},parity_sha256=digest(parity),
        author_commit=subprocess.check_output(['git','-C','vendor/cacgmm_refinement','rev-parse','HEAD'],text=True).strip(),
        full_MCA_reproduction=False)
    (ROOT/'plan.json').write_text(json.dumps(plan,indent=2))
    protocol['plan_sha256']=digest(ROOT/'plan.json')
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(f'Frozen {len(plan)} recording plans; no GT annotations loaded.')


def run_recording(entry, protocol):
    import cupy as cp
    from baselines.mca_dcf_ds.official_spatial import spatial_window
    out = ROOT/entry['split']/f"{entry['index']:03d}"
    if (out/'run.json').exists():
        r = json.loads((out/'run.json').read_text())
        assert r['protocol_sha256']==digest(ROOT/'protocol.json')
        for p,h in r['artifact_hashes'].items():assert digest(out/p)==h
        print(json.dumps({'already_complete':str(out)}),flush=True)
        return r
    out.mkdir(parents=True,exist_ok=False)
    start_wall=time.perf_counter()
    item=entry['input']
    assert digest(entry['prior'])==entry['prior_sha256']
    assert digest(entry['initial_metadata'])==entry['initial_metadata_sha256']
    assert digest(item['audio_path'])==entry['source_audio_sha256']
    priors=json.loads(Path(entry['prior']).read_text())['segments']
    speakers=sorted({str(s['speaker']) for s in priors})
    windows=[];a=0.
    while a < item['duration']:
        b=min(a+90.,item['duration']);windows.append((a,b))
        if b==item['duration']:break
        a+=45.
    stream=StreamingAuthorVad(speakers,len(windows))
    np.random.seed(2026);cp.random.seed(2026)
    window_audit=[];flag_windows=[]
    for i,(a,b) in enumerate(windows):
        begin=time.perf_counter()
        wave,sr=load_audio({'audio_paths':[item['audio_path']]},a,b)
        assert sr==16000 and wave.shape[1]==7
        activity=np.zeros((len(speakers),len(wave)),bool)
        for s in priors:
            lo=max(0,round((s['start']-a)*sr));hi=min(len(wave),round((s['end']-a)*sr))
            if hi>lo:activity[speakers.index(str(s['speaker'])),lo:hi]=True
        masks,info=spatial_window(wave,activity)
        raw_hash=array_digest(masks)
        mean=masks.mean(axis=-1)  # raw Eq.10 sufficient input; not this VAD rule
        flags,audit=stream.add(masks);flag_windows.append(flags)
        path=out/f'window_{i:03d}_statistics.npz'
        np.savez_compressed(path,vad_decisions=flags,frequency_mean=mean,
                            source_activity=activity[:,::256])
        window_audit.append(dict(start=a,end=b,raw_mask_shape=list(masks.shape),
            raw_mask_dtype=str(masks.dtype),raw_mask_sha256=raw_hash,
            statistics_path=path.name,statistics_sha256=digest(path),
            wall_seconds=time.perf_counter()-begin,vad_audit=audit,**info))
        del masks,wave,activity,mean
        (out/'progress.json').write_text(json.dumps({'completed_windows':len(window_audit),'windows':window_audit},indent=2))
    activity,segments,audit=stream.finish()
    np.testing.assert_array_equal(replay_windows(flag_windows),activity)
    np.savez_compressed(out/'activity.npz',activity=activity)
    rounded=[];lines=[]
    for s in segments:
        onset=float(f"{s['start']:.2f}");duration=float(f"{s['end']-s['start']:.2f}")
        rounded.append(dict(speaker=s['speaker'],start=onset,end=onset+duration))
        lines.append(f"SPEAKER {item['session']} 1 {onset:.2f} {duration:.2f} <NA> <NA> {s['speaker']} <NA> <NA>")
    (out/'prediction.rttm').write_text('\n'.join(lines)+'\n')
    prediction=dict(dataset=item['dataset'],session=item['session'],recording=item['recording'],
        baseline='estimated_SC_plus_author_spatial_full_cohort',status='completed',run_id=str(out),
        model_kind='statistical_without_checkpoint',checkpoint_sha256=None,
        algorithm_sha256=digest(SOURCE_FILES[2]),conditioning='estimated',segments=rounded,
        initial_checkpoint_sha256=json.loads(Path(entry['initial_metadata']).read_text())['checkpoint_sha256'],
        experiment_profile='Spatial predecessor; explicit nine-state allocation adaptation when needed; not full MCA',
        state_capacity_extension=entry['state_capacity_extension'])
    (out/'prediction.json').write_text(json.dumps(prediction,indent=2))
    result=dict(status='completed',protocol_sha256=digest(ROOT/'protocol.json'),entry=entry,
        speakers=speakers,windows=window_audit,unrounded_segments=segments,
        decision_replay_bitwise_equal=True,additional_wall_seconds=time.perf_counter()-start_wall,
        gpu_compute_seconds=sum(w['seconds'] for w in window_audit),
        initial_wall_seconds=json.loads(Path(entry['initial_metadata']).read_text())['seconds'],
        runtime_scope='Per-recording added preprocessing, GPU spatial computation, unchanged VAD, sufficient-statistic IO and replay audit; shared process startup excluded and recorded at batch level; original SC cost separate',
        peak_gpu_memory_bytes=None,FLOPs=None,
        artifact_hashes={p.name:digest(p) for p in out.iterdir() if p.suffix in ['.npz','.rttm'] or p.name=='prediction.json'})
    (out/'run.json').write_text(json.dumps(result,indent=2))
    cp.get_default_memory_pool().free_all_blocks()
    print(json.dumps({'completed':str(out),'seconds':result['additional_wall_seconds'],
                      'windows':len(windows),'speakers':len(speakers)}),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run'])
    args=parser.parse_args()
    if args.mode=='prepare':return prepare()
    protocol=json.loads((ROOT/'protocol.json').read_text())
    assert digest(ROOT/'plan.json')==protocol['plan_sha256']
    for p,h in protocol['source_hashes'].items():assert digest(p)==h,(p,'source changed')
    plan=json.loads((ROOT/'plan.json').read_text())
    started=time.perf_counter();runs=[]
    for entry in plan:runs.append(run_recording(entry,protocol))
    for split in ['dev','test']:
        predictions=[json.loads((ROOT/split/f"{x['index']:03d}"/'prediction.json').read_text()) for x in plan if x['split']==split]
        write_jsonl(ROOT/split/'predictions.jsonl',predictions)
    result=dict(status='completed',recordings=len(runs),windows=sum(len(r['windows']) for r in runs),
                batch_wall_seconds=time.perf_counter()-started,
                protocol_sha256=digest(ROOT/'protocol.json'),
                source_hashes=protocol['source_hashes'],full_MCA_reproduction=False)
    (ROOT/'completion.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
