"""Replay observed VAD frames in temporal order and timestamp the frozen duration route."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path.home()/'speech-official-XyMSS1/tools/rsl-vad'))
import webrtcvad

root=Path(__file__).resolve().parents[3]
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
dst=Path(__file__).resolve().parents[1]/'results'/rid
cfg=json.loads((root/'experiments/E11_adaptive_fusion/results'/rid/'policy_config.json').read_text())
threshold=cfg['duration_threshold'];folder=dst/'webrtc_causal_routes'
folder.mkdir(exist_ok=True)
for r in json.loads((dst/'recordings.json').read_text()):
    mid=r['meeting_id'];path=folder/(mid+'.json')
    if path.exists():continue
    start,end=r['start'],r['end'];vad=webrtcvad.Vad(2)
    proc=subprocess.Popen(['ffmpeg','-v','error','-ss',str(start),'-i',r['channels'][0],'-f','s16le','-ac','1','-ar','16000','pipe:1'],stdout=subprocess.PIPE)
    opener=None;last=None;long_time=None;segments=[];frame=0
    def close(now):
        if opener is None or (last-opener+1)*.02<.1:return
        a=start+.02*opener;b=min(end,start+.02*(last+1))
        decision=long_time if long_time is not None else now
        segments.append(dict(a=a,b=b,route='Acoustic' if long_time is not None else 'Spatial',decision=decision,
                             endpoint_observed=now,delay_from_onset_s=decision-a,endpoint_delay_s=now-b))
    with proc.stdout as audio:
        while True:
            block=audio.read(640)
            if len(block)<640:
                close(min(end,start+frame*.02))
                break
            now=min(end,start+(frame+1)*.02)
            if vad.is_speech(block,16000):
                if opener is None:opener=frame
                last=frame
                if long_time is None and (last-opener+1)*.02>threshold+1e-8:long_time=now
            if opener is not None and frame-last>=10:
                close(now);opener=None;last=None;long_time=None
            frame+=1
    assert proc.wait()==0
    old=json.loads((dst/'webrtc'/(mid+'.json')).read_text())
    assert len(old)==len(segments) and all(abs(s['a']-t['a'])<1e-7 and abs(s['b']-t['b'])<1e-7 for s,t in zip(old,segments))
    assert all(s['route']==('Spatial' if s['b']-s['a']<=threshold+1e-8 else 'Acoustic') for s in segments)
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(segments)+'\n');tmp.replace(path)
ready=dst/'causal_routes_ready.json';tmp=ready.with_suffix('.partial')
tmp.write_text(json.dumps(dict(recordings=len(list(folder.glob('*.json'))),frame_ms=20,silence_frames=10,
    frozen_threshold_s=threshold,scope='sequential frame replay; clock relative to arrival of captured audio; output attribution reuses the same detector-segment model results. Software decision timing only. Detector endpoint can lag last voiced frame. Hardware activation and live wall-clock end-to-end latency not measured.'))+'\n');tmp.replace(ready)
