"""Build a ten-candidate evaluation using a separate calibration recording that ended before the main take."""
from datetime import datetime
from itertools import groupby
import hashlib
import json
import soundfile as sf
from study import csv, dump, keyhash, out, pd

original=out(8)/'earnings16';dst=out(9)/'ten_speaker_probe';dst.mkdir(exist_ok=True)
protocol=json.loads((original/'protocol.json').read_text())
from pathlib import Path
base=Path(protocol['source'])
stages=json.loads((base/'run.json').read_text())['stages']
assert all(s['status']=='passed' for s in stages.values())
assert datetime.fromisoformat(stages['test_60s']['ended_at'])<datetime.fromisoformat(stages['main']['started_at'])
probe=json.loads((base/'probe_session/session.json').read_text())['events']
times=json.loads((base/'test_60s/validation.json').read_text())['turn_receipt']['turns']
raw=next((base/'test_60s').glob('*/raw/*16ch*.wav'))
assert sf.info(raw).channels==16 and sf.info(raw).samplerate==16000
source=[]
for line in (base/'ground_truth/source_reference.rttm').read_text().splitlines():
    _,_,_,a,length,_,_,s,*_=line.split()
    source.append((float(a),float(a)+float(length),s))
main=pd.read_csv(original/'turn_reference_private.csv',dtype={'source_identity':str})
who=dict(zip(main.source_identity,main.speaker))
assert len(who)==len(probe)==len(times)==10
refs=[];intervals=[];bindings={}
for event,receipt in zip(probe,times):
    assert receipt['accepted'] and (event['turn_id'],event['output'])==(receipt['turn_id'],receipt['output'])
    # First choose the midpoint of the longest verified single-source speech run.
    # Corners are guarded both against another replay output and overlapping speech in the original mix.
    start=float(receipt['start']);left=event['source_start']
    ss=[x for x in source if x[0]<event['source_end'] and x[1]>left]
    flag=[]
    for j in range(int(round((event['source_end']-left)/.02))):
        a=left+j*.02;t=start+j*.02
        active={s for x,y,s in ss if x<a+.02 and y>a}
        full=any(s==event['speaker_id'] and x<=a+1e-8 and y>=a+.02-1e-8 for x,y,s in ss)
        adjacent=any(q['output']!=receipt['output'] and q['start']-.12<t+.02 and q['end']+.12>t for q in times)
        flag.append(active=={event['speaker_id']} and full and not adjacent)
    runs=[list(g) for ok,g in groupby(range(len(flag)),key=flag.__getitem__) if ok]
    best=max(runs,key=len);assert len(best)>=62
    offset=.02*best[(len(best)-50)//2]
    u=keyhash('ten speaker ref',event['output'],offset)[:18]
    refs.append(dict(id=u,recording='prior',start=start+offset,end=start+offset+1))
    bindings[who[event['speaker_id']]]=u
    intervals.append(dict(speaker=who[event['speaker_id']],source_turn_id=event['turn_id'],a=left+offset,b=left+offset+1))
audio=pd.read_csv(original/'blind_audio.csv').set_index('id')
all_turns=[json.loads(x) for x in (base/'ground_truth/utterances_recording_estimated.jsonl').read_text().splitlines()]
native={v['source_turn_id']:v for v in all_turns}
parents=main.set_index('id')
panel=[]
for r in main.itertuples():
    panel.append((r.id,r.id,'whole',r.clean))
one=pd.read_csv(original/'scoring_key_private.csv').query("panel=='one_second_three_prior_windows'")
for r in one.itertuples():panel.append((r.id,r.turn_id,'second',r.clean))
rows=[]
for u,parent,kind,clean in panel:
    r=parents.loc[parent];native_r=native[r.source_turn_id]
    a,b=audio.loc[u,['start','end']];aa=native_r['source_start']+(a-r.s);bb=aa+(b-a)
    # Match in the original source clock, even though probe and main are physically distinct PCM files.
    same=any(ref['source_turn_id']==r.source_turn_id for ref in intervals)
    shared=any(ref['a']-.12<bb and ref['b']+.12>aa for ref in intervals)
    refs.append(dict(id=u,recording='main',start=a,end=b))
    rows.append(dict(id=u,kind=kind,turn=parent,clean=clean,speaker=r.speaker,source_turn_id=r.source_turn_id,
                     same_source_turn=same,source_time_intersection=shared,strict=not same and not shared))
csv(pd.DataFrame(refs),dst/'blind_audio.csv')
csv(pd.DataFrame(rows),dst/'private_key.csv')
csv(pd.DataFrame(intervals),dst/'private_ref_source.csv')
dump(sorted(main.id),dst/'whole_turn_ids.json')
dump(bindings,dst/'enrollment.json')
dump(dict(paths={'prior':str(raw),'main':protocol['raw']},probe_sha256=hashlib.file_digest(raw.open('rb'),'sha256').hexdigest(),
          probe_ended=stages['test_60s']['ended_at'],main_started=stages['main']['started_at'],
          acoustic_registration='one clean, 1.00 s central reference per person, verified against native source single activity, guard 0.12s vs adjacent replay outputs',
          physical_units=1,source_content='Edited Earnings-21 single call, 10 human voices each bound to one fixed output; hardware and humans confounded',
          evaluation='strict requires no common original turn or source time with any reference, including a 0.12s timing guard; source-disjoint time within same original turn separately scored',
          asr='actual recorded channel 1, per complete whole turn and individual 1s registration, no transcript inferred for 1s evaluation windows',
          chance_error=90),dst/'design.json')
print(pd.DataFrame(rows).groupby(['kind','strict']).speaker.agg(['count','nunique']))
