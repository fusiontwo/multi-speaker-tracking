"""Offline scorer. Only this module reads speaker identities, timing and reference words."""
import re
from collections import Counter
from scipy.optimize import linear_sum_assignment
from rapidfuzz.distance import Levenshtein
from .common import *
from .events import edit

def lexical(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*",re.sub(r'<[^>]+>',' ',text.lower()))

def track(spans,keys,clock):
    x=np.zeros((len(clock),len(keys)),bool)
    for t in spans:
        k=t['speaker']
        x[(clock>=t['start'])&(clock<t['end']),keys.index(k)]=True
    return x

def assignment(r,h,keys,names):
    counts=r.astype('int64').T@h
    ii,jj=linear_sum_assignment(-counts)
    return {keys[j]:names[i] for i,j in zip(ii,jj) if counts[i,j]>0}

def prepare(s,events):
    ann=read(Path(s['paths'][0]).parents[1]/'gt_transcription.json')
    spans=[dict(start=t['start_time']-ORIGIN,end=t['end_time']-ORIGIN,speaker=t['speaker_id']) for t in ann]
    names=sorted({t['speaker'] for t in spans if t['end']>WARM*BLOCK and t['start']<COUNT*BLOCK})
    spans=[t for t in spans if t['speaker'] in names]
    clock=np.arange(WARM*BLOCK*100,COUNT*BLOCK*100)*.01+.005
    ref=track(spans,names,clock)
    words=sorted((.5*(a+b)-ORIGIN,w) for t in ann for w,a,b in t['word_timing'])
    base=[h for e in events for h in e['turns']];raw_ids=sorted({h['speaker'] for h in base})
    mapping=assignment(ref,track(base,raw_ids,clock),raw_ids,names)
    return dict(spans=spans,names=names,clock=clock,ref=ref,words=words,mapping=mapping)

def choice(e,code):
    if isinstance(code,str):return e['arms'][code]['turns'],e['arms'][code]['words']
    return edit(e,e['options'][code]),e['arms']['raw']['words']

def outcome(scorer,e,code,override=None):
    names=scorer['names'];n=e['i']-WARM
    sl=slice(n*BLOCK*100,(n+1)*BLOCK*100);clock=scorer['clock'][sl];r=scorer['ref'][sl]
    h,words=choice(e,code);keys=sorted({t['speaker'] for t in h})
    hm=track(h,keys,clock);matched=np.zeros_like(r);mp=scorer['mapping'] if override is None else override
    for k,name in mp.items():
        if k in keys:matched[:,names.index(name)]|=hm[:,keys.index(k)]
    nr=r.sum(1);nh=hm.sum(1);correct=r&matched
    refwords=[word for time,w in scorer['words'] if e['i']*BLOCK<=time<(e['i']+1)*BLOCK for word in lexical(w)]
    hyp=[word for w in words for word in lexical(w['w'])]
    edits=Counter(op.tag for op in Levenshtein.editops(refwords,hyp))
    d=dict(ref=int(nr.sum()),miss=int(np.maximum(nr-nh,0).sum()),fa=int(np.maximum(nh-nr,0).sum()),
           cf=int(np.minimum(nr,nh).sum()-correct.sum()),refwords=len(refwords),I=edits['insert'],D=edits['delete'],S=edits['replace'],
           hits=correct.sum(0).tolist(),exposure=r.sum(0).tolist())
    d['error']=d['miss']+d['fa']+d['cf']
    return d,correct

def labels(s,events):
    sc=prepare(s,events);rows=[]
    for e in events:
        base,old=outcome(sc,e,'raw');actions={}
        for code in [*range(len(e['options'])),*ARMS]:
            d,c=outcome(sc,e,code)
            d.update(gain=base['error']-d['error'],recovered=int((c&~old).sum()),damaged=int((old&~c).sum()))
            actions[str(code)]=d
        rows.append(dict(id=e['id'],actions=actions,error_block=(base['ref']>0 and (base['miss']+base['cf'])/base['ref']>=.40),
                         broad_error=base['miss']+base['cf']>=30, directly_correctable=any(actions[str(j)]['gain']>10 for j in range(1,len(e['options'])-1)),miss_block=base['miss']>=30))
    return rows
