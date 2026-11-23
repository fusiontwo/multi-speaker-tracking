"""An acoustic identity may persist across locations. Use space to resolve only a borderline acoustic match."""
from itertools import groupby
import numpy as np
from common import CONFIG, unit


class Profile:
    def __init__(self,o):
        self.samples=[o]
        self.records=[(o.block,o.branch)]
        self.last=o.block

    def add(self,o):
        self.records.append((o.block,o.branch));self.last=o.block
        # Keep temporal diversity and current high-quality representatives; bound voice-memory cost.
        if o.block!=self.samples[-1].block:
            self.samples.append(o)
        if len(self.samples)>5:
            idx=min(range(1,len(self.samples)-1),key=lambda i:self.samples[i].quality)
            self.samples.pop(idx)

    def similarity(self,o):
        a=np.array([o.a@q.a for q in self.samples]);s=np.array([o.s@q.s for q in self.samples])
        top=np.argsort(a)[-2:]
        return float(np.mean(a[top])),float(np.mean(s[top]))


def ranking(o,gallery,spatial):
    if not gallery:return -1,-1.,-1.,-1.
    ac,sp=np.array([g.similarity(o) for g in gallery]).T
    # Restrict geographic tie-breaking to acoustically plausible identities.
    best_voice=ac.max()
    bonus=np.where(ac>=best_voice-.13,.12*(2*sp-1),0.) if spatial else 0.
    values=ac+bonus;k=int(values.argmax())
    runner=np.sort(values)[-2] if len(values)>1 else -1.
    return k,float(ac[k]),float(values[k]),float(values[k]-runner)


def diversity(p,clean):
    blocks=[b for b,_ in p.records]
    cross=len({j for _,j in p.records})>1
    separated=any(y-x>=3 for x,y in zip(blocks,blocks[1:]))
    solo=sum(j==0 and b in clean for b,j in p.records)
    return (cross or separated) or (solo>=3 and blocks[-1]-blocks[0]>=2)


def decide_sequence(observations,threshold,spatial):
    gallery=[];pending=[];events=[];active=set();block=-1
    # Group membership is available at the end of the current 1 s block, before either branch is emitted.
    clean=set()
    def current_blocks():
        for time,items in groupby(observations,key=lambda q:q.block):
            now=list(items)
            if len(now)==1 and now[0].branch==0 and now[0].quality>=.8:
                clean.add(time)
            yield from now
    for o in current_blocks():
        if o.block!=block:
            block=o.block;active=set();pending=[p for p in pending if block-p.last<=CONFIG['pending_ttl_s']]
        k,voice,sim,margin=ranking(o,gallery,spatial)
        e=dict(block=block,branch=o.branch,action='DEFER',track=-1,best=k,sim=sim,margin=margin,quality=o.quality,
               angle=o.angle,support=1,reason='pending',emit_s=float(block+1))
        strong=voice>=threshold+.13 or (voice>=threshold-.025 and sim>=threshold and margin>=.045)
        if k>=0 and strong:
            if k not in active:
                e.update(action='REUSE',track=k,reason='supported_voice')
                # Weak or same-block auxiliary evidence must not rewrite an established voice memory.
                if voice>=threshold+.07 and o.quality>=.65:gallery[k].add(o)
                active.add(k)
            else:e['reason']='duplicate_in_block'
        else:
            viable=[p for p in pending if p.last<block]
            pi,av,sv,_=ranking(o,viable,spatial)
            if pi<0 or av<threshold-.08 or sv<threshold-.08:
                pending.append(Profile(o))
            else:
                p=viable[pi];p.add(o);e['support']=len(p.records)
                if not diversity(p,clean):
                    e['reason']='correlated_repeat'
                else:
                    # Re-query using the mean voice of the provisional witnesses, before allocating a new public ID.
                    from inventory import Obs
                    q=Obs(block,o.branch,unit(np.mean([z.a for z in p.samples],axis=0)),
                          unit(np.mean([z.s for z in p.samples],axis=0)),o.quality,o.angle)
                    g,v,c,gap=ranking(q,gallery,spatial)
                    if g>=0 and v>=threshold-.02 and c>=threshold and g not in active:
                        e.update(action='REUSE',track=g,reason='provisional_to_registered');active.add(g)
                        pending.remove(p)
                    elif (g<0 or v<threshold-.04) and len(p.records)>=2:
                        e.update(action='NEW',track=len(gallery),reason='independent_evidence');active.add(len(gallery))
                        gallery.append(p);pending.remove(p)
                    else:e['reason']='identity_conflict'
        events.append(e)
    return events
