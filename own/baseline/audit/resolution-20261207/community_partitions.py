"""Compare the two complete 490-recording MSDWild hypotheses up to global speaker relabeling within each UEM."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"final-20261206"))
import community_tracks as old


def signature(turns, intervals):
    speakers=defaultdict(list)
    for start,end,_,speaker in turns:
        for left,right in intervals:
            a,b=round(max(start,left)*1e6),round(min(end,right)*1e6)
            if a<b:speakers[str(speaker)].append((a,b))
    def union(parts):
        result=[]
        for a,b in sorted(parts):
            if result and result[-1][1]>=a:
                result[-1]=(result[-1][0],max(result[-1][1],b))
            else:
                result.append((a,b))
        return result
    named={k:union(v) for k,v in speakers.items()}
    return named,sorted(named.values())


def main():
    masks=defaultdict(list)
    for line in (old.base/"protocol/test.uem").read_text().splitlines():
        uid,_,a,b=line.split()
        masks[uid].append((float(a),float(b)))
    assert len(masks)==490
    previous=old.read(old.d/"community-track-changes.json")["records"]
    rows={}
    counts=Counter()
    for uid,intervals in sorted(masks.items()):
        paths=[p/(uid+".json") for p in (old.old,old.aug)]
        data=[p.read_bytes() for p in paths]
        a,b=map(json.loads,data)
        before,pa=signature(a["segments"],intervals)
        after,pb=signature(b["segments"],intervals)
        same_components=all(abs(a["components"][k]-b["components"][k])<=1e-6 for k in ("total","missed detection","false alarm","confusion"))
        partition="same_named_turns" if before==after else "global_relabel_only" if pa==pb else "changed"
        if uid in previous:
            seconds=previous[uid]["changed_seconds"]
        elif pa==pb:
            seconds=0.
        else:
            seconds=old.track_changes(a["segments"],b["segments"],intervals)["changed_seconds"]
        assert (seconds==0)==(pa==pb)
        counts[f"{partition}/components_{'same' if same_components else 'different'}"]+=1
        rows[uid]=dict(sha256=[hashlib.sha256(v).hexdigest() for v in data],
                       same_components=same_components,partition=partition,changed_seconds=seconds)
    output=here/"community-partitions.json"
    output.write_text(json.dumps(dict(roster=len(rows),uem_sha256=hashlib.sha256((old.base/"protocol/test.uem").read_bytes()).hexdigest(),
                summary=counts,rows=rows),indent=1)+"\n")


if __name__=="__main__":main()
