import sys,json,hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
R=Path(__file__).resolve().parents[1];B=R.parents[1];sys.path.insert(0,str(B/'src'))
from motivation.icsi import read_meeting,decode,DATA
from motivation.metrics import activity
out=R/'data/meetings';out.mkdir(exist_ok=True)
old=json.loads((B/'data/icsi/scenes.json').read_text());old_speakers=set(s['speaker'] for m in old for s in m['segments'])
# Chosen before recognition outcomes, distinct meetings and families. No tuning on eval.
windows=[(m,s,s+60) for m in ['Bns001','Bro007','Btr001','Bed016'] for s in [120,480]]
protocol={'windows':windows,'selection':'fixed new meeting IDs, fixed 120 and 480 second starts; no ASR outcome selection','split':'new_meeting_evaluation_no_tuning','speaker_independent':False,'room_independent':False,'seed':20261105}
(R/'experiments/meeting_protocol.json').write_text(json.dumps(protocol,indent=2))
scenes=[]
for mid,start,end in windows:
 m=read_meeting(mid);sid=f'{mid}_{start}_{end}'
 chs=[c for c,v in m['channels'].items() if v.get('Mic')=='c2' and (DATA/'Signals'/mid/f'{c}.sph').exists()]
 if not chs:raise RuntimeError(f'No table microphones {mid}')
 xs=[decode(mid,c,start,end) for c in chs];n=min(map(len,xs));x=np.stack([a[:n] for a in xs],axis=1)
 p=out/f'{sid}.wav';sf.write(p,x,16000,subtype='PCM_16')
 refs=[dict(s,start=max(0,s['start']-start),end=min(end-start,s['end']-start)) for s in m['segments'] if s['start']<end and s['end']>start]
 lexical=[dict(s,start=s['start']-start,end=s['end']-start) for s in m['segments'] if s['start']>=start and s['end']<=end]
 act,sp=activity(refs,end-start)
 for s in lexical:
  a=int(s['start']*100);b=int(np.ceil(s['end']*100));s['overlap_fraction']=float(np.mean(act[:,a:b].sum(0)>1))
 boundary=[s for s in refs if s['id'] not in {x['id'] for x in lexical}]
 scenes.append(dict(id=sid,meeting=mid,audio=str(p),duration=n/16000,channels=chs,segments=lexical,diar_reference=refs,boundary_segments=boundary,
  level='C',natural_conversation=True,split=protocol['split'],speaker_count=len(sp),speakers_seen_in_legacy=sorted(set(sp)&old_speakers),
  audio_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),transcript_sha256=m['transcript_sha256'],start_original=start))
(R/'data/scenes.json').write_text(json.dumps(scenes,indent=2))
print([(s['id'],s['speaker_count'],len(s['segments']),s['speakers_seen_in_legacy']) for s in scenes])
