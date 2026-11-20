"""Fail-closed, timeline-preserving long-form front end.

Default is a silent preflight. --execute requires isolated sources, acoustically
validated latency profiles, stable USB paths, and zero resource conflicts.
No reference turn is filtered, shifted, or serialized to make a plan pass.
"""
import argparse,concurrent.futures as cf,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from common import R,PROJECT,discover,dump,audio_guard,record
from speaker_device_assignment_optimizer import merged_by_speaker
from usb_dynamic_stream_scheduler import Event,Scheduler,conflicts,resource_conflicts
from lifecycle_experiments import capture_clock

def plan(dataset,profile,mapping,branches):
    rows=json.loads((dataset/'utterance_timeline.json').read_text());spans=merged_by_speaker(rows);events=[]
    for sp,intervals in spans.items():
        d=mapping[sp];p=profile.get(str(d),{});merge_gap=p.get('warmup_s',0)+p.get('prepare_lead_s',.05)+p.get('close_guard_s',.05)
        merged=[]
        for a,b in intervals:
            if merged and a-merged[-1][1]<merge_gap:merged[-1][1]=b
            else:merged.append([a,b])
        events += [SimpleNamespace(id=f'{sp}_{i:04d}',speaker=sp,device=d,start=a,end=b) for i,(a,b) in enumerate(merged)]
    events.sort(key=lambda e:e.start)
    return events,dict(reference_utterances=len(rows),pcm_events=len(events),
        audio_conflicts=conflicts(events,branches),reservation_conflicts=resource_conflicts(events,branches,profile),
        policy='Merge only same-speaker intervals including their original intervening silence; all reference times and overlaps remain unchanged.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',type=Path,default=PROJECT/'datasets/longform_10speaker')
    ap.add_argument('--assignment',type=Path,default=R/'results/assignment_optimization.json')
    ap.add_argument('--topology',type=Path,default=R/'results/topology.json')
    ap.add_argument('--profile',type=Path);ap.add_argument('--execute',action='store_true');ap.add_argument('--label',default='buw001_preflight')
    args=ap.parse_args();out=R/'results'/args.label;out.mkdir(exist_ok=False)
    meta=json.loads((args.dataset/'conversation_metadata.json').read_text());assign=json.loads(args.assignment.read_text())
    top=json.loads(args.topology.read_text());branches={s['index']:s['nearest_hub'] for s in top['speakers']}
    profile=json.loads(args.profile.read_text()) if args.profile else {str(d):dict(acoustic_delay_s=.065,prepare_lead_s=.05,warmup_s=2,close_guard_s=.05,validated=False) for d in range(10)}
    events,audit=plan(args.dataset,profile,assign['mapping'],branches)
    reasons=[]
    if not meta.get('valid_isolated_sources'):reasons.append('Existing Buw001 tracks are contaminated pseudo-sources, including two unmic-ed speakers; isolated-source gate is unmet.')
    if audit['audio_conflicts']:reasons.append(f"{len(audit['audio_conflicts'])} same-branch stream-overlap conflicts after required lifecycle merging.")
    if audit['reservation_conflicts']:reasons.append(f"{len(audit['reservation_conflicts'])} setup/warmup/close resource conflicts.")
    if any(not p.get('validated') for p in profile.values()):reasons.append('Acoustic startup profiles are not yet qualified for faithful long-form playback.')
    if any(not p.get('speech_boundary_validated',False) for p in profile.values()):
        reasons.append('Short code-probe latency is measured, but complete speech onset/tail preservation has not yet been qualified by a speech pilot.')
    duration=meta['duration_seconds']
    tracks={s['speaker_id']:s['audio'] for s in json.loads((args.dataset/'speaker_mapping.json').read_text())}
    for sp,path in tracks.items():
        info=sf.info(path)
        if abs(info.duration-duration)>.001:reasons.append(f'Track length mismatch: {sp}')
    dump(out/'preflight.json',dict(**audit,mapping=assign['mapping'],profile=profile,source_metadata=meta,
          events=[vars(e) for e in events],duration_s=duration,ready=not reasons,blocking_reasons=reasons,
          source_timeline_sha256=hashlib.sha256((args.dataset/'utterance_timeline.json').read_bytes()).hexdigest()))
    print(json.dumps(dict(ready=not reasons,blocking_reasons=reasons,reference_utterances=audit['reference_utterances'],pcm_events=len(events))),flush=True)
    if not args.execute:return
    if reasons:raise SystemExit('Refusing playback: preflight failed. See preflight.json; no samples played.')
    devices=discover()
    for i,d in enumerate(devices):
        if d['properties']['device.bus_path']!=top['speakers'][i]['persistent_path']:raise RuntimeError('USB paths changed; redo topology/mapping qualification')
    loaded=[]
    for e in events:
        path=tracks[e.speaker];sr=sf.info(path).samplerate
        audio,_=sf.read(path,start=round(e.start*sr),stop=round(e.end*sr),dtype='float32')
        if audio.ndim!=1:raise ValueError('Each source must be mono')
        y=resample_poly(audio,48000//np.gcd(sr,48000),sr//np.gcd(sr,48000))
        loaded.append(Event(e.id,e.speaker,e.device,e.start,y))
    pool=cf.ThreadPoolExecutor(1);jobs=[];capture={};scheduler=Scheduler(devices,branches,profile)
    preroll=max(p['warmup_s']+p['prepare_lead_s']+p['acoustic_delay_s'] for p in profile.values())+.5
    def begin():
        capture.update(capture_clock());jobs.append(pool.submit(scheduler.play,loaded,time.monotonic()+preroll))
    with audio_guard():
        try:raw=record(args.label,duration+preroll+2,begin);result=jobs[0].result()
        finally:
            scheduler.stop();pool.shutdown(wait=True)
    dump(out/'run.json',dict(raw=str(raw),capture=capture,scheduler=result,status='Recorded; acoustic verification still required, no automatic success'))

if __name__=='__main__':main()
