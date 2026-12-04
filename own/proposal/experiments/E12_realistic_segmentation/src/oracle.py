"""Publish unlabeled single-active regions from reference boundaries on the same real UEM."""
from study import *
dst=out(12);folder=dst/'oracle_activity';folder.mkdir(exist_ok=True)
for r in json.loads((dst/'recordings.json').read_text()):
    mid=r['meeting_id'];a=r['start'];b=r['end']
    raw=json.loads(next((ROOT/'data').glob('*/*/*/MTG/'+mid+'/gt_transcription.json')).read_text())
    events={}
    for v in raw:
        x=max(a,float(v['start_time']));y=min(b,float(v['end_time']))
        if x<y:events[x]=events.get(x,0)+1;events[y]=events.get(y,0)-1
    spans=[];active=0;times=sorted(events)
    for x,y in zip(times,times[1:]):
        active+=events[x]
        if active:spans.append(dict(a=x,b=y,text=''))
    dump(spans,folder/(mid+'.json'))
