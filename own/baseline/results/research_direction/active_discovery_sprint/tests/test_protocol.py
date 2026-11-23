from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from collections import Counter
import numpy as np
import pandas as pd
import pytest
from active import profiles,schedule
from commit_gate import publish
from common import CONFIG,HERE,OUT,read
from inventory import Inventory,Obs,run
from scoring import score_session
from summarize import identification_bound

def observation(block,branch=0,person=0):
    unit=np.eye(3,dtype=np.float32)[person]
    return Obs(block,branch,unit,unit,.95,person*4)

def event(b,track,action,j=0):
    return dict(block=b,branch=j,track=track,action=action,emit_s=b+1.)

def oracle(owners):
    y=np.array(owners);k=max(2,y.max()+1);N=len(y)
    cv=np.zeros((N,k))
    for b,a in enumerate(y):
        for v in a:
            if v>=0:cv[b,v]=1.
    return dict(owner=y,kind=np.full(y.shape,'controlled'),coverage=cv,uem=np.ones(N,bool),
                first=np.zeros(k),initial_overlap=np.zeros(k,bool))

def test_pending_and_public_are_distinct_and_duplicate_branch_cannot_register():
    m=Inventory('acoustic',2,False,.3)
    assert m.decide(observation(0))['action']=='DEFER' and not m.gallery
    assert m.decide(observation(0,1))['action']=='DEFER' and not m.gallery
    assert m.decide(observation(2))['action']=='NEW'
    assert m.decide(observation(2,1))['reason']=='duplicate_in_block'
    assert m.decide(observation(4))['action']=='REUSE'
    assert m.decide(observation(5,person=1))['action']=='DEFER'
    assert m.decide(observation(7,person=1))['action']=='NEW'
    assert len(m.gallery)==2

@pytest.mark.parametrize('mode',['immediate','acc_acoustic','acc_spatial','acc_combined','defer_combined','diverse_acoustic','diverse_spatial_voice'])
def test_prefix_invariance(mode):
    seq=[observation(b,j,(b//3+j)%3) for b in range(14) for j in range(1+(b%2))]
    prefix=[o for o in seq if o.block<=7]
    assert run(prefix,mode,.15)==run(seq,mode,.15)[:len(prefix)]

def test_no_retroactive_first_id_credit_or_deadline_survivorship():
    ref=oracle([[-2,-2],[0,-2],[0,-2],[1,-2]]+[[-1,-1]]*36)
    ev=[event(0,0,'NEW'),event(1,0,'REUSE'),event(2,1,'NEW'),event(3,-1,'DEFER')]
    s=score_session(ev,ref,details=True);z=s['metrics']
    assert [a[4] for a in s['births']]==['unresolved','duplicate']
    assert z['birth_correct']==0 and z['within30']==1 and z['eligible30']==2
    assert z['restricted_delay30_sum']==32 and z['detected_people']==2 and z['discovered_people']==1
    assert z['switches']==1 and z['correct_activity']==1

def test_preuem_birth_is_a_valid_later_reuse_without_first_credit():
    ref=oracle([[0,-2],[0,-2]]);ref['uem'][0]=False
    z=score_session([event(0,0,'NEW'),event(1,0,'REUSE')],ref)['metrics']
    assert z['new']==0 and z['reuse_correct']==1

def test_buffer_and_veto_never_backdate_publication():
    trace=[event(2,0,'NEW'),event(3,0,'REUSE'),event(4,0,'REUSE'),event(16,0,'REUSE')]
    s=publish(trace,{0},20,service={0:.003})
    assert [e['action'] for e in s]==['DEFER','DEFER','NEW','REUSE']
    assert [e['emit_s'] for e in s]==[15.003]*3+[20.]
    assert trace[0]['action']=='NEW'

def test_fixed_and_targeted_receivers_have_equal_per_epoch_call_counts():
    pools={0:[3,4],1:[6],3:[8,9],4:[12]};pr=[{'priority':i} for i in range(13)]
    for strides in [1,2,4]:
        a=schedule(pools,pr,True,strides);b=schedule(pools,pr,False,strides)
        assert sorted(a.values())==sorted(b.values()) and a!=b

def test_optimistic_bound_cannot_double_credit_a_person_or_certified_false():
    ref=oracle([[0,-2],[0,1],[0,1],[1,-2]])
    t=pd.DataFrame(dict(block=range(4),reference=[0,-2,-2,1],first_status=['correct','unresolved','unresolved','duplicate']))
    assert identification_bound(t,ref)==2

def test_ring_rotation_preserves_center_and_pairwise_geometry():
    from signals import POS
    ids=[0]+[1+(j-1+2)%6 for j in range(1,7)]
    p=POS[ids]
    assert np.allclose(np.linalg.norm(p[:,None]-p,axis=2),np.linalg.norm(POS[:,None]-POS,axis=2))
    assert ids[0]==0 and len(set(ids))==7

def test_verified_view_can_reuse_create_or_defer():
    from reroute import choose
    o=observation(6,person=1);eyes=np.eye(3);pay={'voice':eyes[1],'space':eyes[1],'strength':.90}
    assert choose(o,eyes[:1],eyes[:1],pay,.2)==('NEW',-1)
    assert choose(o,eyes[:2],eyes[:2],pay,.2)==('REUSE',1)
    assert choose(o,eyes[:2],eyes[:2],dict(pay,strength=.1),.2)==('DEFER',-1)
    assert choose(o,eyes[:2],eyes[:2],dict(pay,voice=eyes[0]),.2)==('DEFER',-1)

def test_auxiliary_registration_cannot_replace_an_established_primary():
    from protected import protected
    obs=[]
    for b in range(7):
        obs.extend([observation(b,0,0 if b<5 else 1),observation(b,1,1 if b<5 else 0)])
    base=run(obs,'mono_immediate',.2)
    raw=protected(obs,base,'immediate',True,.2)
    primary=[q for q in raw if q['branch']==0]
    assert [q['emit_s'] for q in primary]==[q['emit_s'] for q in base]
    assert len(set((q['track'],r['track']) for q,r in zip(base,primary)))==2
    assert primary[5]['reason']=='merge_on_first_primary' and primary[5]['action']=='REUSE'
    assert all(x['track']!=y['track'] for x,y in zip(raw[::2],raw[1::2]) if y['action']!='DEFER')

def test_gallery_snapshot_is_read_only_under_live_updates():
    import copy
    from inventory import Memory
    current=Memory(observation(0));earlier=copy.copy(current)
    current.add(observation(2,person=1))
    assert np.array_equal(earlier.a,observation(0).a)
    assert earlier.count==1 and current.count==2

def test_equal_cost_exposure_and_action_seals_match_when_present():
    from common import digest
    for stage in ['dev','test']:
        p=OUT/(stage+'_equal_cost_actions.csv.gz')
        assert digest(p)==read(OUT/(stage+'_equal_cost_seal.json'))['decisions']
        t=pd.read_csv(p)
        z=t.groupby(['session','base','stride','feature','epoch']).agg(unique_cost=('union_s','nunique'),arms=('selection','nunique'))
        assert z.unique_cost.eq(1).all() and z.arms.eq(2).all()
