"""Locate changed speaker assignments in archived hypotheses without using reference speaker labels."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
d=Path(__file__).resolve().parent
base=d.parents[1]/'.artifacts/outputs/community-benchmark-msdwild'
old=base/'native-details'
aug=base.parent/'community-published-msdwild-20261203/august'
def read(p):return json.loads(p.read_bytes())
def track_changes(a,b,mask):
    events=defaultdict(list)
    for side,segments in enumerate((a,b)):
        for s,e,_,label in segments:
            events[round(s*1e6)].append((side,str(label),1))
            events[round(e*1e6)].append((side,str(label),-1))
    for s,e in mask:
        events[round(s*1e6)].append((2,'uem',1));events[round(e*1e6)].append((2,'uem',-1))
    active=[Counter(),Counter(),Counter()]
    overlap=Counter();times=[Counter(),Counter()];intervals=[]
    last=None
    for t,changes in sorted(events.items()):
        if last is not None and active[2]['uem']>0:
            dur=t-last;left,right=({k for k,v in ac.items() if v>0} for ac in active[:2])
            if left or right:
                for lab in left:times[0][lab]+=dur
                for lab in right:times[1][lab]+=dur
                for aa in left:
                    for bb in right:overlap[(aa,bb)]+=dur
                intervals.append((dur,left,right))
        for side,k,delta in changes:active[side][k]+=delta
        last=t
    aa,bb=map(sorted,times)
    mat=np.array([[overlap[x,y] for y in bb] for x in aa],dtype=np.int64)
    i,j=linear_sum_assignment(-mat)
    score=int(mat[i,j].sum())
    pairs=[(x,y) for x,y in zip(i,j) if mat[x,y]>0]
    alt=False
    for x,y in pairs:
        check=mat.copy();check[x,y]=-int(mat.sum()+1)
        r,c=linear_sum_assignment(-check)
        if int(check[r,c].sum())==score:alt=True;break
    mapping={bb[y]:aa[x] for x,y in pairs}
    unmatched={lab for lab in bb if lab not in mapping}
    changed=through_new=only_new=0
    added_speaker=new_speaker=0
    for dur,left,right in intervals:
        aligned={mapping.get(k,('unmatched',k)) for k in right}
        if aligned==left:continue
        changed+=dur
        newlabels=unmatched & right
        added=aligned-left
        if newlabels:through_new+=dur
        if added and len(added)==len(newlabels):only_new+=dur
        added_speaker+=dur*len(added);new_speaker+=dur*len(newlabels)
    return dict(release_speakers=len(aa),august_speakers=len(bb),labels_unmatched=sorted(unmatched),
                tied_optimal_positive_matches=alt,changed_seconds=changed/1e6,has_unmatched_august_seconds=through_new/1e6,
                only_unmatched_august_additions_seconds=only_new/1e6,added_speaker_seconds=added_speaker/1e6,
                unmatched_speaker_seconds=new_speaker/1e6)
def main():
    start=time.monotonic()
    masks=defaultdict(list)
    for line in (base/'protocol/test.uem').read_text().splitlines():
        uid,_,s,e=line.split();masks[uid].append((float(s),float(e)))
    records={}
    for uid in read(d/'community-segment-changes.json')['recordings']:
        records[uid]=track_changes(read(old/(uid+'.json'))['segments'],read(aug/(uid+'.json'))['segments'],masks[uid])
    names=('changed_seconds','has_unmatched_august_seconds','only_unmatched_august_additions_seconds','added_speaker_seconds','unmatched_speaker_seconds')
    summaries={}
    for group,entries in [('all',list(records.values())),('unique_matching',[r for r in records.values() if not r['tied_optimal_positive_matches']])]:
        summaries[group]=dict(n=len(entries),**{k:sum(r[k] for r in entries) for k in names},
                              with_unmatched=sum(bool(r['labels_unmatched']) for r in entries),
                              all_changed_time_includes_unmatched=sum(r['changed_seconds']>0 and abs(r['changed_seconds']-r['has_unmatched_august_seconds'])<1e-6 for r in entries))
    path=d/'community-track-changes.json';temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(dict(records=records,summary=summaries,seconds=time.monotonic()-start,
                mapping='maximize simultaneous release-August speaker time within UEM; no reference labels'),indent=1));temp.replace(path)
if __name__=='__main__':main()
