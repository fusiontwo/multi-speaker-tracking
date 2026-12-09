"""Detailed four-channel diagnostics, block bootstrap and online timing."""
import time
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
import experiment as e
import evaluate as ev

R=ev.RT
K=4


def summarize():
    cs,z=ev.load(K,['joint','similarity','condition','margin'])
    pred=z['joint']; hit=pred==ev.GT
    wins=pd.read_csv(R/'windows.csv')
    features=np.load(R/'pilot_features.npy')
    choose,_=ev.selector(features,cs,hit)
    gt=ev.GT
    sets={p:np.flatnonzero(gt==p) for p in np.unique(gt)}
    tab=pd.read_csv(R/'subsets-4.csv')
    rows=[]
    for key in ['joint','joint_adj','joint_nonadj','individual']:
        for var in ['aperture_m','mean_distance_m','mean_similarity','median_condition','p95_condition']:
            rows.append(dict(outcome=key,feature=var,rho=spearmanr(tab[key],tab[var]).statistic))
    ev.save_csv(rows,'geometry_correlations.csv')
    rows=[]
    for p,idx in sets.items():
        rate=hit[:,idx].mean(axis=1)
        for key in ['similarity','condition']:
            rows.append(dict(seats=ev.channel_text(e.P[p]),n=len(idx),feature=key,
                             rho=spearmanr(rate,z[key][:,p]).statistic))
    ev.save_csv(rows,'within_pair_correlations.csv')
    rows=[]
    vals=tab.mean_distance_m
    for label,g in [('closest_quartile',vals<=vals.quantile(.25)),('widest_quartile',vals>=vals.quantile(.75))]:
        rows.append(dict(group=label,n=g.sum(),joint=tab.joint[g].mean(),adj=tab.joint_adj[g].mean(),
                         nonadj=tab.joint_nonadj[g].mean(),individual=tab.individual[g].mean()))
    ev.save_csv(rows,'geometry_groups.csv')
    rng=np.random.default_rng(81)
    perm=[]
    obs=pred[:,ev.TEST]
    for _ in range(100):
        perm.append((obs==rng.permutation(gt[ev.TEST])).any(axis=0).mean())
    ev.save_csv([dict(shuffled_coverage=x) for x in perm],'oracle_null.csv')
    lookup={ev.bitmask(c):i for i,c in enumerate(cs)}
    energy_ids=np.array([lookup[ev.bitmask(c)] for c in np.argsort(-np.load(e.CACHE/'rms.npy'),axis=1)[:,:4]])
    dev=tab.joint_dev.idxmax()
    choices={'fixed_dev':np.full(ev.N,dev),'learned':choose(features),'energy':energy_ids}
    block=np.floor(ev.T[ev.TEST]/60).astype(int)
    blocks=np.unique(block)
    base=hit[dev,ev.TEST]
    rows=[]
    for name,ids in choices.items():
        now=hit[ids,ev.W][ev.TEST]
        delta=now.astype(int)-base
        sums=np.array([delta[block==b].sum() for b in blocks])
        counts=np.array([(block==b).sum() for b in blocks])
        picks=rng.integers(0,len(blocks),(3000,len(blocks)))
        means=sums[picks].sum(axis=1)/counts[picks].sum(axis=1)
        rows.append(dict(policy=name,delta=delta.mean(),lo=np.quantile(means,.025),hi=np.quantile(means,.975),
                         nonempty_minutes=len(blocks)))
    ev.save_csv(rows,'paired_minute_bootstrap.csv')
    rows=[]
    for name,initial in choices.items():
        for hold in [0,.25,.5,1,2,5]:
            ids=initial.copy()
            blocks=ev.W if hold==0 else np.floor(ev.T/hold)
            test=ev.W[ev.TEST]
            for b in np.unique(blocks[test]):
                idx=test[blocks[test]==b]
                ids[idx]=initial[idx[0]]
            rows.append(dict(policy=name,hold_s=hold,both=hit[ids[test],test].mean(),
                             switches=np.count_nonzero(np.diff(ids[test])),decisions=len(np.unique(blocks[test]))))
    ev.save_csv(rows,'policy_hold.csv')
    records=[]
    # Test whether swapping subsets recovers the weak seat when full specifically misses it.
    fullweak=(e.P[ev.FULL['joint']]==ev.WEAK[:,None]).any(axis=1)
    for label,idx in choices.items():
        subweak=(e.P[pred[idx,ev.W]]==ev.WEAK[:,None]).any(axis=1)
        for gname,g in ev.GROUPS.items():
            rowsel=g&~fullweak
            records.append(dict(policy=label,group=gname,full_missed_weak=rowsel.sum(),
                                subset_recovers_weak=(rowsel&subweak).sum(),
                                subset_loses_weak=(g&fullweak&~subweak).sum()))
    ev.save_csv(records,'weak_rescue.csv')


def benchmark():
    w=e.waves()
    cs,z=ev.load(4,['joint'])
    feat=np.load(R/'pilot_features.npy')
    choose,_=ev.selector(feat,cs,z['joint']==ev.GT)
    lookup={ev.bitmask(c):i for i,c in enumerate(cs)}
    dev=pd.read_csv(R/'subsets-4.csv').joint_dev.idxmax()
    idx=np.flatnonzero(ev.TEST)
    pilot=list(e.PILOT)
    cal=np.load(e.CACHE/'cal.npy')
    pil_u=np.stack([e.m.template([w[i] for i in pilot],s['start']['frame']) for s in e.SLOTS],axis=2)
    from functools import lru_cache
    @lru_cache(None)
    def projector(c):
        cc=np.array(c)
        u=np.linalg.eigh(cal[:,:,cc,:][:,:,:,cc])[1][...,-1].transpose(1,2,0)
        a,b=u[:,:,e.P[:,0]],u[:,:,e.P[:,1]]
        d=b-a*(a.conj()*b).sum(axis=1)[:,None,:]
        v=d/np.linalg.norm(d,axis=1)[:,None,:]
        return u.conj(),v.conj()
    def online(x,proj):
        u,v=proj
        X=x.transpose(1,0,2)
        q=(abs(X@u)**2).sum(axis=(0,1))
        j=q[e.P[:,0]]+(abs(X@v)**2).sum(axis=(0,1))
        return j.argmax()
    methods=['Fixed 4','Energy 4','Pilot ridge 4','Pilot near 4','Full 16']
    rms=np.load(e.CACHE/'rms.npy')
    near=[e.proximity(p,4,False) for p in range(36)]
    rows=[]
    for i in idx[::3]:
        t=e.D.end_frame[i]
        p=np.argsort(-feat[i,:9])[:2]
        learned=choose(feat[i:i+1])[0]
        exp={'Fixed 4':cs[dev],'Energy 4':np.sort(np.argsort(-rms[i])[:4]),'Pilot ridge 4':cs[learned],
             'Pilot near 4':near[e.LOOK[tuple(p)]],'Full 16':e.MICS}
        for c in exp.values():projector(tuple(c))
        for method in np.random.default_rng(i).permutation(methods):
            start=time.perf_counter_ns()
            if method=='Energy 4':
                energy=[np.mean((v[t-e.m.BACK:t-e.m.END_GAP].astype(float)/2**31)**2) for v in w]
                c=np.sort(np.argsort(-np.array(energy))[:4])
            elif method.startswith('Pilot'):
                px=e.m.spectrum([w[j] for j in pilot],t-e.m.BACK,e.m.CONTEXT)
                f=ev.pilot_features(px,pil_u)
                if method=='Pilot ridge 4':c=cs[choose(f[None])[0]]
                else:c=near[e.LOOK[tuple(np.argsort(-f[:9])[:2])]]
            else:c=exp[method]
            mid=time.perf_counter_ns()
            # Deliberately charge repeat pilot FFT; frames are read via the same mmap API for all methods.
            x=e.m.spectrum([w[j] for j in c],t-e.m.BACK,e.m.CONTEXT)
            p=online(x,projector(tuple(c)))
            stop=time.perf_counter_ns()
            assert np.array_equal(c,exp[method])
            expected=ev.FULL['joint'][i] if len(c)==16 else z['joint'][lookup[ev.bitmask(c)],i]
            assert p==expected
            active=len(set(c)|set(pilot)) if method.startswith('Pilot') else (16 if method=='Energy 4' else len(c))
            rows.append(dict(method=method,end_frame=t,selected=ev.channel_text(c),both=p==ev.GT[i],
                             read_channels=active,select_ms=(mid-start)/1e6,total_ms=(stop-start)/1e6))
    ev.save_csv(rows,'timing_windows.csv')
    timing=pd.DataFrame(rows).groupby('method').agg(n=('total_ms','size'),median_ms=('total_ms','median'),
                   p90_ms=('total_ms',lambda t:t.quantile(.90)),median_selection_ms=('select_ms','median'),
                   avg_channels_read=('read_channels','mean'),timed_accuracy=('both','mean'))
    timing.to_csv(R/'timing.csv')


if __name__=='__main__':
    if '--bench' in sys.argv:benchmark()
    else:summarize()
