"""Compare Table II recording durations, speaker counts and overlap against the actual LS-EEND inputs."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
rows=[]
for split,ds in [('test','ami'),('dev','ami-dev')]:
    refs=root/'src/ami/only_words/rttms'/split
    segments=Counter()
    people=[]
    audio=[r for r in json.loads((root/'data'/ds/'manifest.json').read_text()) if r['channel']=='ihm']
    for r in audio:
        events=Counter()
        ids=set()
        for line in (refs/(r['session']+'.rttm')).read_text().splitlines():
            fields=line.split()
            t,length=round(float(fields[3])*1000),round(float(fields[4])*1000)
            ids.add(fields[7])
            events[t]+=1
            events[t+length]-=1
        people.append(len(ids))
        active=previous=0
        for t,delta in sorted(events.items()):
            segments[active]+=(t-previous)/1000
            active+=delta
            previous=t
    duration=[r['frames']/960000 for r in audio]
    speech=sum(sec for n,sec in segments.items() if n>0)
    overlap=sum(sec for n,sec in segments.items() if n>1)
    rows.append(dict(split=split,files=len(audio),speaker_range=[min(people),max(people)],
                     duration_minutes=[min(duration),mean(duration),max(duration)],overlap_percent=100*overlap/speech,
                     sessions={r['session']:r['sha256'] for r in audio}))
(base/'evidence/inputs/lseend-paper-population.json').write_text(json.dumps(rows,indent=2)+'\n')
for r in rows:print(r['split'],r['duration_minutes'],r['overlap_percent'])
