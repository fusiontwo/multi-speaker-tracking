"""Compare Table II with both official AMI annotation releases on the exact meeting lists."""
from collections import Counter,defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess

base=Path(__file__).resolve().parents[1]
source=(base/'.artifacts/src/ami').resolve()
paper={'train':(136,13.4),'dev':(18,14.1),'test':(16,14.6)}
report={'source_commit':subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip(),'splits':{}}
for split,(count,overlap) in paper.items():
    roster=sorted((source/'lists'/(split+'.meetings.txt')).read_text().split())
    assert len(roster)==len(set(roster))==count
    variants={}
    for variant in ('only_words','word_and_vocalsounds'):
        folder=source/variant/'rttms'/split
        assert {p.stem for p in folder.glob('*.rttm')}==set(roster)
        durations=Counter()
        files={}
        for uid in roster:
            raw=(folder/(uid+'.rttm')).read_bytes()
            files[uid]=hashlib.sha256(raw).hexdigest()
            events=defaultdict(Counter)
            for line in raw.decode().splitlines():
                fields=line.split()
                assert fields[0]=='SPEAKER' and fields[1]==uid
                start,length=[Decimal(v)*1000 for v in fields[3:5]]
                assert start==int(start) and length==int(length)
                speaker=fields[7]
                events[int(start)][speaker]+=1
                events[int(start+length)][speaker]-=1
            active=Counter()
            prev=0
            for t,deltas in sorted(events.items()):
                durations[sum(n>0 for n in active.values())]+=t-prev
                active.update(deltas)
                assert min(active.values())>=0
                prev=t
            assert active.total()==0
        speech=sum(ms for n,ms in durations.items() if n>0)
        multiple=sum(ms for n,ms in durations.items() if n>1)
        ratio=100*multiple/speech
        variants[variant]=dict(speech_ms=speech,overlapped_ms=multiple,overlap_percent=ratio,
                               matches_table_precision=round(ratio,1)==overlap,rttm_sha256=files)
    report['splits'][split]=dict(meetings=count,paper_overlap_percent=overlap,variants=variants)
    print(split,overlap,*(round(v['overlap_percent'],5) for v in variants.values()))
dest=base/'evidence/inputs/lseend-annotation-sets.json'
dest.write_text(json.dumps(report,indent=2)+'\n')
