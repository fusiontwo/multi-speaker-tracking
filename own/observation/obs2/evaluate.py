"""Analysis for the subset census. Index columns by capture tick and subset bitmask."""
import gzip

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import experiment as e

OUT=e.OUT
RT=OUT/'results'
RT.mkdir(exist_ok=True)
N=len(e.D)
W=np.arange(N)
T=e.D.end_frame.to_numpy()/e.m.FS
TRAIN=T<=1620
TEST=T-e.m.BACK/e.m.FS>1620
GT=e.TRUTH
STRONG=e.D.stronger_seat.to_numpy()-1
WEAK=e.P[GT].sum(axis=1)-STRONG
ADJ=np.diff(e.P[GT],axis=1).ravel()==1
GAP=np.digitize(e.D.level_gap_db,[3,6,12,24])
GAPS=['0–3','3–6','6–12','12–24','≥24']
GROUPS={'all':np.ones(N,bool),'test':TEST,'dev':TRAIN,'adjacent':ADJ,'nonadjacent':~ADJ}
for g in range(5):
    GROUPS[f'gap{g}']=GAP==g
    for a in (0,1):
        GROUPS[f'gap{g}-adj{a}']=(GAP==g)&(ADJ==a)


def bitmask(channels):
    return sum(1<<int(x) for x in channels)


def channel_text(channels):
    return '+'.join(str(int(x)+1) for x in channels)


def load(k,keys):
    cat=np.load(OUT/f'catalog-{k}.npz')['channels']
    paths=[e.CACHE/f'k{k}-{i:04d}.npz' for i in range(0,len(cat),16)]
    data={key:[] for key in keys}
    for i,path in enumerate(paths):
        with np.load(path) as z:
            assert np.array_equal(z['channels'],cat[16*i:16*i+16])
            for key in keys:data[key].append(z[key])
    return cat,{key:np.concatenate(val) for key,val in data.items()}


def pilot_features(x,u):
    # x [time,frequency,2]. Everything here is computed from two pilot microphones.
    energy=np.sum(abs(x)**2,axis=(0,1))
    z=x.transpose(1,0,2)@u.conj()
    seats=(abs(z)**2).sum(axis=(0,1))/energy.sum()
    coh=abs((x[:,:,0].conj()*x[:,:,1]).sum(axis=0))**2
    norm=(abs(x[:,:,0])**2).sum(axis=0)*(abs(x[:,:,1])**2).sum(axis=0)
    return np.r_[seats,np.log(energy+1e-20),np.mean(coh/np.maximum(norm,1e-30))]


def pilot_data(w):
    w=[w[i] for i in e.PILOT]
    u=np.stack([e.m.template(w,s['start']['frame']) for s in e.SLOTS],axis=-1)
    return np.stack([pilot_features(e.m.spectrum(w,t-e.m.BACK,e.m.CONTEXT),u) for t in e.D.end_frame])


def selector(features,channels,hits):
    eligible=np.flatnonzero([set(e.PILOT)<=set(c) for c in channels])
    scale=StandardScaler().fit(features[TRAIN])
    model=Ridge(alpha=50).fit(scale.transform(features[TRAIN]),hits[eligible][:,TRAIN].T)
    def choose(x):
        return eligible[np.argmax(model.predict(scale.transform(x)),axis=1)]
    return choose,eligible


def save_csv(rows,name):
    pd.DataFrame(rows).to_csv(RT/name,index=False)


def groups_metrics(base,k,method,policy,exact,strong,weak,either,gain,loss):
    """Inputs can also be per-window expectations under uniform random selection."""
    rows=[]
    for name,g in GROUPS.items():
        if not g.any():continue
        rows.append(dict(k=k,method=method,policy=policy,group=name,n=g.sum(),
                         both=exact[g].mean(),strong=strong[g].mean(),weak=weak[g].mean(),either=either[g].mean(),
                         gain_all=gain[g].mean(),loss_all=loss[g].mean(),
                         recover_given_failure=gain[g].sum()/(~base[g]).sum() if (~base[g]).any() else np.nan,
                         lose_given_success=loss[g].sum()/base[g].sum() if base[g].any() else np.nan))
    return rows


def policy_stats(k,method,policy,pred,base):
    hit=pred==GT
    a,b=e.P[pred].T
    s=(a==STRONG)|(b==STRONG)
    w=(a==WEAK)|(b==WEAK)
    return groups_metrics(base,k,method,policy,hit,s,w,s|w,hit&~base,~hit&base)


def random_stats(k,method,arr,base):
    totals=np.zeros((4,N))
    for chunk in np.array_split(arr,max(1,len(arr)//128)):
        hit=chunk==GT
        a,b=e.P[chunk].transpose(2,0,1)
        s=(a==STRONG)|(b==STRONG)
        w=(a==WEAK)|(b==WEAK)
        totals+=np.stack([v.sum(axis=0) for v in (hit,s,w,s|w)])
    both,s,w,either=totals/len(arr)
    return groups_metrics(base,k,method,'random',both,s,w,either,both*~base,(1-both)*base)


def temporal(cs,pred,hit,choices,oracle,dev):
    sets=hit.sum(axis=0)
    rows=[]
    for i in range(1,N):
        inter=(hit[:,i]&hit[:,i-1]).sum()
        union=sets[i]+sets[i-1]-inter
        rows.append(dict(end_frame=e.D.end_frame[i],dt_s=T[i]-T[i-1],same_pair=GT[i]==GT[i-1],
                         jaccard=inter/union if union else np.nan))
    save_csv(rows,'success_set_overlap.csv')
    np.save(RT/'successful_counts.npy',sets)
    rows=[]
    for hold in (0,.25,.5,1,2,5):
        # Recording-clock bins. Decide on first scored window; greedy oracle sees the entire bin.
        gp=W if not hold else np.floor(T/hold).astype(int)
        idx_test=W[TEST]
        for name in ('learned','block_oracle'):
            selected=np.empty(len(idx_test),int)
            for block in np.unique(gp[idx_test]):
                loc=np.flatnonzero(gp[idx_test]==block)
                idx=idx_test[loc]
                selected[loc]=choices[idx[0]] if name=='learned' else hit[:,idx].sum(axis=1).argmax()
            switches=np.count_nonzero(np.diff(selected))
            rows.append(dict(hold_s=hold,policy=name,both=hit[selected,idx_test].mean(),switches=switches,
                             decisions=len(np.unique(gp[idx_test])),switches_per_100_windows=100*switches/(len(idx_test)-1),
                             switches_per_recording_minute=switches/((T[idx_test[-1]]-T[idx_test[0]])/60)))
    save_csv(rows,'hold.csv')
    pair_rows=[]
    for p in np.unique(GT):
        mask=GT==p
        rates=hit[:,mask].mean(axis=1)
        most=rates.argmax()
        pair_rows.append(dict(pair=channel_text(e.P[p]),n=mask.sum(),best=channel_text(cs[most]),best_rate=rates[most],
                              fixed_rate=hit[dev,mask].mean(),oracle_rate=(sets[mask]>0).mean(),
                              n_equal_best=(rates==rates.max()).sum()))
    save_csv(pair_rows,'by_pair.csv')
    full=e.LOOK[e.D.joint_a-1,e.D.joint_b-1]
    win=e.D.copy()
    win['test']=TEST
    win['success_count']=sets
    win['oracle_subset']=[channel_text(cs[i]) for i in oracle]
    win['policy_subset']=[channel_text(cs[i]) for i in choices]
    win['policy_pair']=[channel_text(e.P[p]) for p in pred[choices,W]]
    win['policy_hit']=hit[choices,W]
    win['fixed_hit']=hit[dev]
    win['full_hit']=full==GT
    win.to_csv(RT/'windows.csv',index=False)


def analyze(k):
    cs,z=load(k,['individual','joint','diag','similarity','condition']+(['margin'] if k==4 else []))
    masks=np.array([bitmask(c) for c in cs])
    lookup={v:i for i,v in enumerate(masks)}
    def pick(chan):
        return np.array([lookup[bitmask(c)] for c in chan])
    energy=pick(np.argsort(-np.load(e.CACHE/'rms.npy'),axis=1)[:,:k])
    geom={'spread':lookup[bitmask(e.spread(k))]}
    if k==4:
        for name,sel in [('corners',np.max(abs(e.POS),axis=1)==0),('inner',np.linalg.norm(e.POS,axis=1)<.04),
                         ('horizontal',e.POS[:,1]==e.POS[:,1].max()),('vertical',e.POS[:,0]==e.POS[:,0].max())]:
            if name=='corners':sel=np.linalg.norm(e.POS,axis=1)>.08
            geom[name]=lookup[bitmask(np.flatnonzero(sel))]
    pilot=np.argsort(-FEATURES[:,:9],axis=1)[:,:2]
    pilot_pair=e.LOOK[pilot[:,0],pilot[:,1]]
    policies={'energy':energy}
    for name,pp in [('oracle_proximity',GT),('pilot_proximity',pilot_pair)]:
        for bal in (False,True):
            ids=pick([e.proximity(i,k,bal) for i in range(36)])
            policies[name+('_balanced' if bal else '_nearest')]=ids[pp]
    stats=[]
    tbl=pd.DataFrame(z['diag'],columns=['mean_similarity','median_condition','p95_condition','max_condition',
                                         'joint_tie_fraction','median_joint_margin','min_pair_rank'])
    tbl['channels']=[channel_text(c) for c in cs]
    tbl['mask']=masks
    tbl['aperture_m']=[pdist(e.POS[c]).max() for c in cs]
    tbl['mean_distance_m']=[pdist(e.POS[c]).mean() for c in cs]
    if k==4:
        pd.DataFrame(z['similarity'],index=masks,columns=[channel_text(p) for p in e.P]).to_csv(RT/'pair_similarity.csv')
        pd.DataFrame(z['condition'],index=masks,columns=[channel_text(p) for p in e.P]).to_csv(RT/'pair_condition.csv')
    logs=[]
    for method in ('individual','joint'):
        pred=z[method]
        if k==2 and method=='joint':continue
        # Compact, lossless wide CSV: each entry indexes pair_lookup.csv.
        with gzip.open(RT/f'predictions-{k}-{method}.csv.gz','wt',compresslevel=1) as f:
            f.write('subset_mask,'+','.join(map(str,e.D.end_frame))+'\n')
            for mask,row in zip(masks,pred):
                f.write(str(mask)+','+','.join(PAIR_STR[row])+'\n')
        hit=pred==GT
        best=hit.mean(axis=1).argmax()
        dev=hit[:,TRAIN].mean(axis=1).argmax()
        oc=hit.argmax(axis=0)
        base=FULL[method]==GT
        tbl[method]=hit.mean(axis=1)
        tbl[method+'_dev']=hit[:,TRAIN].mean(axis=1)
        tbl[method+'_test']=hit[:,TEST].mean(axis=1)
        if k==4:
            tbl[method+'_adj']=hit[:,ADJ].mean(axis=1)
            tbl[method+'_nonadj']=hit[:,~ADJ].mean(axis=1)
        decisions={**policies,**geom,'fixed_posthoc':best,'fixed_dev':dev,'oracle':oc}
        if k==4 and method=='joint':
            choose,allowed=selector(FEATURES,cs,hit)
            selected=choose(FEATURES)
            # Oracle representative: among successful subsets use maximum top-two margin.
            oc=np.where(hit,z['margin'],-1).argmax(axis=0)
            decisions.update(oracle=oc,learned=selected,pilot_fixed=allowed[hit[allowed][:,TRAIN].mean(axis=1).argmax()])
            temporal(cs,pred,hit,selected,oc,dev)
            align=pd.read_csv(e.OUT/'repeat/alignment.csv')
            b1=np.concatenate([np.load(e.OUT/f'repeat/joint-{i:04}.npz')['joint'] for i in range(0,len(cs),16)])
            repeat=[]
            for name,ids in [('A1-oracle',oc),('A1-learned',selected),('A1-fixed',dev),('B1-oracle',(b1==GT).argmax(axis=0))]:
                for part,g in [('all',align.aligned_pair_ok.to_numpy()),('test',align.aligned_pair_ok.to_numpy()&TEST)]:
                    repeat.append(dict(policy=name,split=part,n=g.sum(),A1=hit[ids,W][g].mean(),B1=(b1[ids,W][g]==GT[g]).mean()))
            save_csv(repeat,'repeat.csv')
        stats.extend(random_stats(k,method,pred,base))
        stats.extend(policy_stats(k,method,'full',FULL[method],base))
        for name,ids in decisions.items():
            stats.extend(policy_stats(k,method,name,pred[ids,W],base))
        for name,i in [('fixed_posthoc',best),('fixed_dev',dev),('worst',hit.mean(axis=1).argmin()),*geom.items()]:
            logs.append(dict(k=k,method=method,policy=name,channels=channel_text(cs[i]),mask=masks[i]))
    tbl.to_csv(RT/f'subsets-{k}.csv',index=False)
    save_csv(stats,f'metrics-{k}.csv')
    save_csv(logs,f'fixed-{k}.csv')
    print('Analyzed K',k,flush=True)


PAIR_STR=np.array([str(i) for i in range(36)])
FULL={'individual':e.LOOK[e.D.ranked_first-1,e.D.ranked_second-1],'joint':e.LOOK[e.D.joint_a-1,e.D.joint_b-1]}
if __name__=='__main__':
    import sys
    FEATURES=pilot_data(e.waves())
    np.save(RT/'pilot_features.npy',FEATURES)
    pd.DataFrame(e.P+1,columns=['seat_a','seat_b']).rename_axis('pair_index').to_csv(RT/'pair_lookup.csv')
    for k in map(int,sys.argv[1:] or [16,4,2,3,6,8,12]):
        analyze(k)
