"""Distinguish changes in simultaneous-speaker counts from changes in identities on differing archived outputs."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import time
D=Path(__file__).resolve().parent
base=D.parents[1]/'.artifacts/outputs/community-benchmark-msdwild'
old=base/'native-details'
new=base.parent/'community-published-msdwild-20261203/august'
read=lambda p:json.loads(p.read_bytes())
fields=('missed detection','false alarm','confusion')
def compare(aa,bb,uem):
    events=defaultdict(list)
    for sort,rows in enumerate((aa,bb)):
        for s,e,_,spk in rows:
            events[s].append((sort,spk,1));events[e].append((sort,spk,-1))
    for a,b in uem:
        events[a].append((2,'uem',1));events[b].append((2,'uem',-1))
    active=[Counter(),Counter(),Counter()]
    seen=[set(),set()]
    different=speech=inc=dec=0.
    last=None
    for at,changes in sorted(events.items()):
        if last is not None and at>last and active[2]['uem']>0:
            counts=[]
            for side in (0,1):
                names=[x for x,n in active[side].items() if n>0]
                counts.append(len(names));seen[side].update(names)
            a,b=counts;dt=at-last
            if a!=b:different+=dt
            if bool(a)!=bool(b):speech+=dt
            inc+=max(b-a,0)*dt;dec+=max(a-b,0)*dt
        for side,k,n in changes:active[side][k]+=n
        last=at
    return dict(any_count_changed_s=different,any_speech_changed_s=speech,added_speaker_seconds=inc,
                removed_speaker_seconds=dec,speakers=[len(v) for v in seen])
def run():
    tick=time.time()
    masks=defaultdict(list)
    for row in (base/'protocol/test.uem').read_text().splitlines():
        uid,_,b,e=row.split();masks[uid].append((float(b),float(e)))
    groups=defaultdict(list)
    old_controls=set(read(D.parent/'completion-20261203/community/assignment.json')['rows'])
    rows={}
    for p in old.glob('*.json'):
        a,b=read(p),read(new/p.name)
        diff={k:a['components'][k]-b['components'][k] for k in fields}
        if not any(abs(v)>1e-6 for v in diff.values()):continue
        x=compare(a['segments'],b['segments'],masks[p.stem])
        rows[p.stem]=dict(**x,component_delta=diff)
        key='same_count_throughout' if x['any_count_changed_s']<1e-7 else 'changed_count'
        groups[key].append(diff)
    summary={k:dict(recordings=len(values),delta_seconds={name:sum(x[name] for x in values) for name in fields}) for k,values in groups.items()}
    payload=dict(changed_metric_components=len(rows),positive_or_negative_changes_included=True,
        extra_speaker_track=sum(x['speakers'][1]>x['speakers'][0] for x in rows.values()),
        fewer_speaker_tracks=sum(x['speakers'][1]<x['speakers'][0] for x in rows.values()),
        count_summary=summary,recordings=rows,seconds=time.time()-tick)
    (D/'community-segment-changes.json').write_text(json.dumps(payload,indent=1))
if __name__=='__main__':run()
