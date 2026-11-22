"""Continuous-time half-open intervals; overlapping intervals of one speaker are unioned."""
from collections import defaultdict

def merge(intervals):
    out=[]
    for a,b in sorted(intervals):
        if a>=b:continue
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out

def duration(intervals):return sum(b-a for a,b in merge(intervals))

def intersect(xs,ys):
    xs,ys=merge(xs),merge(ys);i=j=0;out=[]
    while i<len(xs) and j<len(ys):
        a=max(xs[i][0],ys[j][0]);b=min(xs[i][1],ys[j][1])
        if b>a:out.append([a,b])
        if xs[i][1]<=ys[j][1]:i+=1
        else:j+=1
    return out

def subtract(xs,ys):
    out=[];ys=merge(ys)
    for a,b in merge(xs):
        at=a
        for c,d in ys:
            if d<=at:continue
            if c>=b:break
            if c>at:out.append([at,min(c,b)])
            at=max(at,d)
        if at<b:out.append([at,b])
    return out

def by_speaker(utterances,uem=None):
    d=defaultdict(list)
    for u in utterances:d[str(u['speaker'])].append([u['start'],u['end']])
    return {s:(intersect(v,uem) if uem is not None else merge(v)) for s,v in d.items() if v}

def activity_segments(speakers,uem=None):
    events=defaultdict(list)
    for s,ivs in speakers.items():
        for a,b in (intersect(ivs,uem) if uem is not None else merge(ivs)):
            events[a].append((s,1));events[b].append((s,-1))
    if uem:
        for a,b in uem:events[a];events[b]
    times=sorted(events);active=set();out=[]
    for i,t in enumerate(times[:-1]):
        for s,sign in events[t]:
            if sign>0:active.add(s)
            else:active.discard(s)
        nxt=times[i+1]
        if uem is None or any(a<=t and nxt<=b for a,b in uem):out.append((t,nxt,frozenset(active)))
    return out
