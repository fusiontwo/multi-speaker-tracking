"""Fixed physical-channel subset ablation of the unchanged spatial predecessor.

No label, count, activity, geometry or clean reference is supplied. The existing
SC estimate is shared; only input channels are selected. Each recording uses a
fresh process to bound allocator/cache lifetime without altering numerics.
"""
from pathlib import Path
import argparse,json,datetime,subprocess,sys,time
import numpy as np
from evaluation.io import digest,load_audio,write_jsonl
from baselines.mca_dcf_ds.spatial_streaming import StreamingAuthorVad,array_digest,replay_windows

ROOT=Path('results/metrics/estimated_spatial_channels')
SOURCES=[__file__,'baselines/mca_dcf_ds/official_spatial.py','baselines/mca_dcf_ds/author_vad.py',
         'baselines/mca_dcf_ds/spatial_streaming.py','configs/evaluation.json']
SUBSETS={'channel2':[0,1],'channel4':[0,2,4,6]}


def child(profile,index):
    import cupy as cp
    from baselines.mca_dcf_ds.official_spatial import spatial_window
    protocol=json.loads((ROOT/'protocol.json').read_text())
    for p,h in protocol['source_hashes'].items():assert digest(p)==h
    entries=json.loads((ROOT/'plan.json').read_text());e=entries[index];item=e['input'];subset=SUBSETS[profile]
    out=ROOT/profile/e['split']/f'{e["index"]:03d}';out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    assert digest(item['audio_path'])==e['source_audio_sha256']
    assert digest(e['prior'])==e['prior_sha256']
    prior=json.loads(Path(e['prior']).read_text())['segments'];speakers=sorted({str(u['speaker']) for u in prior})
    windows=[];a=0.
    while a<item['duration']:
        b=min(a+90,item['duration']);windows.append((a,b))
        if b==item['duration']:break
        a+=45
    stream=StreamingAuthorVad(speakers,len(windows));audits=[];flags=[]
    np.random.seed(2026);cp.random.seed(2026)
    for i,(a,b) in enumerate(windows):
        begin=time.perf_counter();wave,sr=load_audio({'audio_paths':[item['audio_path']]},a,b,channels=subset)
        assert sr==16000 and wave.shape[1]==len(subset)
        activity=np.zeros((len(speakers),len(wave)),bool)
        for u in prior:
            lo=max(0,round((u['start']-a)*sr));hi=min(len(wave),round((u['end']-a)*sr))
            if hi>lo:activity[speakers.index(str(u['speaker'])),lo:hi]=True
        masks,info=spatial_window(wave,activity);raw=array_digest(masks)
        f,vad=stream.add(masks);flags.append(f)
        path=out/f'window_{i:03d}_statistics.npz'
        np.savez_compressed(path,vad_decisions=f,frequency_mean=masks.mean(-1))
        audits.append(dict(start=a,end=b,raw_mask_shape=list(masks.shape),raw_mask_dtype=str(masks.dtype),
            raw_mask_sha256=raw,statistics_path=path.name,statistics_sha256=digest(path),
            wall_seconds=time.perf_counter()-begin,vad_audit=vad,physical_channels=subset,**info))
        del masks,wave,activity
        (out/'progress.json').write_text(json.dumps(dict(completed_windows=len(audits)),indent=2))
    activity,segments,_=stream.finish();np.testing.assert_array_equal(replay_windows(flags),activity)
    np.savez_compressed(out/'activity.npz',activity=activity)
    rounded=[];lines=[]
    for u in segments:
        onset=float(f'{u["start"]:.2f}');duration=float(f'{u["end"]-u["start"]:.2f}')
        rounded.append(dict(speaker=u['speaker'],start=onset,end=onset+duration))
        lines.append(f'SPEAKER {item["session"]} 1 {onset:.2f} {duration:.2f} <NA> <NA> {u["speaker"]} <NA> <NA>')
    (out/'prediction.rttm').write_text('\n'.join(lines)+'\n')
    pred=dict(dataset=item['dataset'],session=item['session'],recording=item['recording'],
        baseline='estimated_SC_spatial_'+profile,status='completed',run_id=str(out),
        model_kind='statistical_without_checkpoint',checkpoint_sha256=None,algorithm_sha256=digest(__file__),
        conditioning='estimated',segments=rounded,physical_channels=subset,
        state_capacity_extension=e['state_capacity_extension'],
        experiment_profile='Fixed input-channel ablation of original statistical spatial predecessor; not trained MCA')
    (out/'prediction.json').write_text(json.dumps(pred,indent=2))
    run=dict(status='completed',entry=e,profile=profile,physical_channels=subset,protocol_sha256=digest(ROOT/'protocol.json'),
        speakers=speakers,windows=audits,decision_replay_bitwise_equal=True,
        additional_wall_seconds=time.perf_counter()-start,peak_gpu_memory_bytes=None,FLOPs=None,
        runtime_scope='Successful recording processing/IO/replay; separate outer command measures process startup and exit',
        artifact_hashes={p.name:digest(p) for p in out.iterdir() if p.suffix in ['.npz','.rttm'] or p.name=='prediction.json'})
    (out/'run.json').write_text(json.dumps(run,indent=2));print(json.dumps(dict(profile=profile,index=index,seconds=run['additional_wall_seconds'])),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','child']);p.add_argument('--profile',choices=list(SUBSETS));p.add_argument('--index',type=int);a=p.parse_args()
    if a.mode=='prepare':
        ROOT.mkdir(exist_ok=False)
        plan=json.loads(Path('results/metrics/estimated_spatial_full/plan.json').read_text());assert len(plan)==60
        (ROOT/'plan.json').write_text(json.dumps(plan,indent=2))
        (ROOT/'protocol.json').write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            subsets=SUBSETS,subset_rule='Fixed ordered channel indices selected before ablation outcomes; no optimization over combinations or inferred geometry',
            shared_prior='Same original estimated SC activity/identity/count as full7channel run; no GT',seed=2026,
            window_seconds=90,hop_seconds=45,source_hashes={str(p):digest(p) for p in SOURCES},
            plan_sha256=digest(ROOT/'plan.json'),full_reference_protocol_sha256=digest('results/metrics/estimated_spatial_full/protocol.json'),
            scope='Input-channel ablation, not official full-array baseline; original numerical WPE/GSS/VAD unchanged; same explicit9state extension when SC supplies9IDs',
            conditioning='estimated',full_MCA_reproduction=False),indent=2));print('Frozen2/4channel ablations on all60recordings.');return
    if a.mode=='child':return child(a.profile,a.index)
    protocol=json.loads((ROOT/'protocol.json').read_text())
    assert protocol['plan_sha256']==digest(ROOT/'plan.json')
    for p,h in protocol['source_hashes'].items():assert digest(p)==h
    plan=json.loads((ROOT/'plan.json').read_text());commands=[];start=time.perf_counter()
    for profile in SUBSETS:
        (ROOT/profile).mkdir(exist_ok=False)
        for i,e in enumerate(plan):
            cmd=[sys.executable,'-m','experiments.spatial_channel_ablation','child','--profile',profile,'--index',str(i)]
            begin=time.perf_counter()
            with (ROOT/profile/f'{e["split"]}_{e["index"]:03d}.log').open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
            commands.append(dict(command=cmd,profile=profile,split=e['split'],index=e['index'],
                returncode=r.returncode,wall_seconds=time.perf_counter()-begin))
            (ROOT/'commands.json').write_text(json.dumps(commands,indent=2))
            if r.returncode:raise RuntimeError(f'Channel ablation failed: {profile}/{i}')
            print(json.dumps(commands[-1]),flush=True)
        for split in ['dev','test']:
            write_jsonl(ROOT/profile/split/'predictions.jsonl',[json.loads((ROOT/profile/split/f'{e["index"]:03d}'/'prediction.json').read_text()) for e in plan if e['split']==split])
    (ROOT/'completion.json').write_text(json.dumps(dict(status='completed',recordings=120,windows=1560,
        wall_seconds=time.perf_counter()-start,protocol_sha256=digest(ROOT/'protocol.json'),commands_sha256=digest(ROOT/'commands.json')),indent=2))


if __name__=='__main__':main()
