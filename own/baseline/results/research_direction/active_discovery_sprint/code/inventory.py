"""Online anonymous speaker inventory. No reference, recording-wide normalization, roster or fixed K."""
from dataclasses import dataclass
import numpy as np
from common import CONFIG, SCRATCH, unit

POLICIES={
    'mono_immediate':('acoustic',1,False,True),
    'immediate':('combined',1,False,False),
    'immediate_acoustic':('acoustic',1,False,False),
    'acc_acoustic':('acoustic',2,False,False),
    'acc_spatial':('spatial',2,False,False),
    'acc_combined':('combined',2,False,False),
    'defer_combined':('combined',3,True,False),
    'defer_acoustic':('acoustic',3,True,False),
    'diverse_acoustic':('acoustic',3,True,False),
    'diverse_spatial_voice':('acoustic',3,True,False),
}


@dataclass
class Obs:
    block: int
    branch: int
    a: np.ndarray
    s: np.ndarray
    quality: float
    angle: int


class Memory:
    def __init__(self,obs):
        self.a=obs.a.copy()
        self.s=obs.s.copy()
        self.first=self.last=obs.block
        self.count=1
        self.weight=max(.2,obs.quality)
        self.quality=obs.quality

    def add(self,obs):
        w=max(.2,obs.quality)
        prior=min(12.,self.weight)
        self.a=unit(self.a*prior+obs.a*w)
        self.s=unit(self.s*prior+obs.s*w)
        self.weight=prior+w
        self.quality=(self.count*self.quality+obs.quality)/(self.count+1)
        self.count+=1
        self.last=obs.block


def score(a,s,memories,mode):
    if not memories:return np.empty(0)
    if mode!='spatial':
        ac=np.stack([m.a for m in memories])@a
        if mode=='acoustic':return ac
    sp=2*(np.stack([m.s for m in memories])@s)-1
    return sp if mode=='spatial' else .75*ac+.25*sp


def top(scores):
    if len(scores)==0:return -1,-1.,-1.
    idx=int(np.argmax(scores))
    second=float(np.partition(scores,-2)[-2]) if len(scores)>1 else -1.
    return idx,float(scores[idx]),second


def observations(feat,detect):
    obs=[]
    for t,(vap,vas) in enumerate(feat['vad']):
        if vap<CONFIG['vad_primary']:continue
        branches=[0]
        if feat['available'][t] and feat['detect'][t]>=detect:branches.append(1)
        for b in branches:
            obs.append(Obs(t,b,feat['acoustic'][t,b],feat['spatial'][t,b],float(feat['vad'][t,b]),int(feat['angle'][t,b])))
    return obs


def load_features(sid):
    with np.load(SCRATCH/(sid+'.npz')) as f:
        return {k:f[k] for k in ['vad','available','detect','acoustic','spatial','angle']}


class Inventory:
    def __init__(self,mode,minimum,guard,threshold):
        self.mode=mode
        self.minimum=minimum
        self.guard=guard
        self.threshold=threshold
        self.gallery=[]
        self.pending=[]
        self.active=set()
        self.block=-1

    def decide(self,o):
        if o.block!=self.block:
            self.active=set();self.block=o.block
            self.pending=[m for m in self.pending if o.block-m.last<=CONFIG['pending_ttl_s']]
        scores=score(o.a,o.s,self.gallery,self.mode)
        key,sim,runner=top(scores)
        # An ID already emitted on this block cannot be counted as an extra source.
        event=dict(block=o.block,branch=o.branch,action='DEFER',track=-1,best=key,sim=sim,
                   margin=sim-runner,quality=o.quality,angle=o.angle,support=1,reason='pending',
                   emit_s=float(o.block+1))
        strong=sim>=self.threshold and (not self.guard or (sim>=self.threshold+.035 and sim-runner>=.05))
        if key>=0 and sim>=self.threshold and key in self.active:
            event['reason']='duplicate_in_block'
            return event
        if key>=0 and strong:
            return self.publish(o,event,key,'REUSE','voice_or_location_match')
        if self.minimum==1:
            return self.publish(o,event,-1,'NEW','immediate',Memory(o))
        # Only earlier, distinct physical blocks can provide a second witness.
        eligible=[m for m in self.pending if m.last<o.block]
        p,link,_=top(score(o.a,o.s,eligible,self.mode))
        link_threshold=self.threshold-.055
        if p<0 or link<link_threshold:
            self.pending.append(Memory(o))
            return event
        m=eligible[p];m.add(o);event['support']=m.count
        if m.count<self.minimum or m.last-m.first<CONFIG['min_confirm_span_s']:
            return event
        k,new_sim,second=top(score(m.a,m.s,self.gallery,self.mode))
        if k>=0 and new_sim>=self.threshold:
            if k in self.active or (self.guard and new_sim-second<.05):
                event['reason']='ambiguous_reuse'
                return event
            self.pending.remove(m)
            return self.publish(o,event,k,'REUSE','accumulated_match')
        if self.guard and ((k>=0 and new_sim>self.threshold-.065) or m.quality<.59):
            event['reason']='ambiguous_birth'
            return event
        self.pending.remove(m)
        return self.publish(o,event,-1,'NEW','confirmed_candidate',m)

    def publish(self,o,event,key,action,why,memory=None):
        if action=='NEW':
            key=len(self.gallery);self.gallery.append(memory)
        else:self.gallery[key].add(o)
        self.active.add(key)
        event.update(action=action,track=key,reason=why)
        return event


def run(obs,policy,threshold):
    if policy.startswith('diverse_'):
        from multiview import decide_sequence
        return decide_sequence(obs,threshold,policy=='diverse_spatial_voice')
    mode,n,guard,mono=POLICIES[policy]
    model=Inventory(mode,n,guard,threshold)
    return [model.decide(o) for o in obs if not mono or o.branch==0]
