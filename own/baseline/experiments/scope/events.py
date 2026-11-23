"""Construct one estimate-only decision and feasible edits per deadline."""
from collections import defaultdict
from copy import deepcopy
from .common import *

def assigned(words, turns):
    groups=[[] for _ in turns];unknown=[]
    for w in words:
        if not turns:unknown.append(w);continue
        mid=(w['a']+w['b'])/2
        j=max(range(len(turns)),key=lambda k:(min(w['b'],turns[k]['end'])-max(w['a'],turns[k]['start']),-abs((turns[k]['start']+turns[k]['end'])/2-mid)))
        groups[j].append(w)
    return groups,unknown

def edit(e,op):
    h=deepcopy(e['turns']);j=e['anchor']
    if op['kind'] in ('KEEP','SUSPECT_MISSING'):return h
    t=h[j];who=op['to']
    if op['kind']=='RELABEL':t['speaker']=who
    elif op['kind']=='SPLIT':
        h.append(dict(start=op['cut'],end=t['end'],speaker=who));t['end']=op['cut']
    elif op['kind']=='MERGE':
        prev=h[op['prev']];prev['end']=max(prev['end'],t['end']);h.pop(j)
    else:raise ValueError(op)
    return h

def block_spatial(frames,t):
    ix=np.arange(len(frames))*.25+.125
    z=frames[(t['start']<=ix)&(ix<t['end'])]
    if not len(z):z=frames[[np.argmin(abs(ix-(t['start']+t['end'])/2))]]
    return z.mean(0)

def sim(x,y,slice_=None):
    if x is None or y is None:return 0.
    if slice_ is not None:x=x[slice_];y=y[slice_]
    return float(norm(x)@norm(y))

def build(s):
    sid=s['session'];diar=read(ROOT/'frontend'/f'{sid}.json');asr=read(ROOT/'asr'/f'{sid}.json')
    with np.load(ROOT/'spatial'/f'{sid}.npz') as f:frames=f['features'];spcost=f['seconds']
    streams=read(ROOT/'streams'/f'{sid}.json')['rows']
    mem=defaultdict(list);history=[];rows=[]
    for i,(di,recogn) in enumerate(zip(diar,asr,strict=True)):
        r=di['raw'];turns=r['turns'];words=recogn['raw']['words'];groups,unattributed=assigned(words,turns)
        j=select_anchor(turns);t=turns[j] if j is not None else dict(speaker='?',start=i*BLOCK,end=(i+1)*BLOCK)
        wc=groups[j] if j is not None else unattributed
        ttext=lambda ws:' '.join(w['w'] for w in ws)
        contexts=[(z['speaker'],ttext(ws),z['end']) for z,ws in zip(turns,groups) if ws]
        before=[x for x in contexts if x[2]<=t['start']]
        enrolled=sorted(mem,key=lambda k:(-len(mem[k]),k))
        others=[k for k in enrolled if k!=t['speaker']][:3]
        opts=[dict(kind='KEEP')]
        if j is not None:
            opts += [dict(kind='RELABEL',to=k) for k in others]
            mid=(t['start']+t['end'])/2
            cuts=[w['b'] for w in wc[:-1] if t['start']+.20<w['b']<t['end']-.20]
            if cuts:
                cut=min(cuts,key=lambda v:abs(v-mid))
                opts += [dict(kind='SPLIT',to=k,cut=cut) for k in others]
            valid=[k for k,h in enumerate(turns) if k!=j and h['speaker']!=t['speaker'] and 0<=t['start']-h['end']<=.45]
            if valid:
                k=max(valid,key=lambda k:turns[k]['end'])
                opts.append(dict(kind='MERGE',to=turns[k]['speaker'],prev=k))
        opts.append(dict(kind='SUSPECT_MISSING'))
        ae=np.array(r['embeddings'][j]) if j is not None and r['embeddings'][j] is not None else None
        se=block_spatial(frames,t)
        def proto(k,idx):
            items=[v[idx] for v in mem.get(k,[]) if v[idx] is not None]
            return np.mean(items,axis=0) if items else None
        slices=[slice(0,72),slice(72,114),slice(114,116),slice(118,None)]
        def evidence(k,sp):
            return [sim(ae,proto(k,0)),*[sim(sp,proto(k,1),sl) for sl in slices]]
        own=evidence(t['speaker'],se)
        overlap=sum(max(0,min(h['end'],t['end'])-max(h['start'],t['start'])) for k,h in enumerate(turns) if k!=j)
        confidence=np.mean([w['p'] for w in wc]) if wc else 0.
        af=[float(confidence),t['end']-t['start'],len(wc),min(1.,overlap/max(.01,t['end']-t['start'])),own[0],min(len(mem.get(t['speaker'],[])),8)/8.,len(others),float(ae is not None)]
        spbase=[*own[1:],float(se[116]),float(se[117])]
        for o in opts:
            sec=block_spatial(frames,t|{'start':o['cut']}) if o['kind']=='SPLIT' else se
            v=evidence(o.get('to',t['speaker']),sec);base=evidence(t['speaker'],sec)
            o['ac']=[v[0],v[0]-base[0]];o['sp']=[*v[1:],*[a-b for a,b in zip(v[1:],base[1:])]]
        if i>=WARM:
            rows.append(dict(id=key(s,i),i=i,session=sid,split=s['split'],anchor=j,turns=turns,target=t,options=opts,contexts=(history+before)[-8:],
                text=ttext(wc),words=wc,ac=af,sp=spbase,arms={k:dict(turns=di[k]['turns'],words=recogn[k]['words']) for k in ARMS},
                costs={k:di[k]['seconds']+recogn[k]['seconds']+(0 if k=='raw' else streams[i][k]) for k in ARMS},
                ac_seconds=r['feat_seconds'],sp_seconds=float(spcost[i]),warm_seconds=sum(diar[k]['raw']['seconds']+asr[k]['raw']['seconds'] for k in range(WARM)) if i==WARM else 0.,
                warm_ac=sum(diar[k]['raw']['feat_seconds'] for k in range(WARM)) if i==WARM else 0.,warm_sp=float(sum(spcost[:WARM])) if i==WARM else 0.))
        history+=sorted(contexts,key=lambda v:v[2])
        for k,h in enumerate(turns):
            dur=h['end']-h['start']
            if dur<.6:continue
            ol=sum(max(0,min(v['end'],h['end'])-max(v['start'],h['start'])) for l,v in enumerate(turns) if l!=k)
            if ol>.2*dur:continue
            mem[h['speaker']].append((r['embeddings'][k],block_spatial(frames,h)))
            mem[h['speaker']]=mem[h['speaker']][-8:]
    return rows

if __name__=='__main__':
    for s in read(ROOT/'protocol.json')['roster']:save(ROOT/'events'/f"{s['session']}.json",build(s))
