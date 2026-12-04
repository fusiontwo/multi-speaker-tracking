"""Real seven-channel NOTSOFAR with each mask enrolled from its own channels."""
from itertools import combinations
import time
from study import *
from common.data_adapters.audio_features import notsofar,load,distance,circular
dst=out(13);arr=notsofar()
en=pd.read_csv(ROOT/'manifests/S/enrollment.csv');ev=pd.read_csv(ROOT/'manifests/S/evaluation.csv')
folder=dst/'notsofar_masks';folder.mkdir(exist_ok=True)
dist=np.linalg.norm(arr.xy[:,None]-arr.xy[None,:],axis=-1)
def geom(k,name,theta=None):
    if k==7:return tuple(range(7))
    if name=='central':return tuple(sorted(np.argsort(np.linalg.norm(arr.xy,axis=1),kind='stable')[:k]))
    ds=dist
    if theta is not None:
        t=np.deg2rad(theta); coords=arr.xy@np.array([-np.sin(t),np.cos(t)]);ds=abs(coords[:,None]-coords)
    i,j=np.unravel_index(ds.argmax(),ds.shape);sel=[i,j]
    while len(sel)<k:
        x=ds[:,sel];score=x.min(1) if name=='distributed' else x.sum(1);score[sel]=-np.inf;sel.append(score.argmax())
    return tuple(sorted(sel))
def spectrum(row):
    x=load([ROOT/'data'/p for p in json.loads(row.channels)],row.start_time,row.end_time)
    phat=arr.phat(x);allpairs=np.einsum('gpf,pf->gp',arr.steer,phat).real
    return allpairs,np.mean(x*x,axis=0)
def bits(mask):return np.isin(arr.i,mask)&np.isin(arr.j,mask)
sizes=[2,4,6,7];fixed={k:{s:geom(k,s) for s in ['central','distributed','aperture']}|{f'random{seed}':tuple(sorted(np.random.default_rng(seed).permutation(7)[:k])) for seed in [7,19,31]} for k in sizes}
for mid,g in ev.groupby('meeting_id'):
    target=folder/(mid+'.csv')
    if target.exists():continue
    by={}; enroll_power=[]
    for r in en[en.meeting_id.eq(mid)].itertuples():
        spec,powr=spectrum(r);by.setdefault(r.speaker,[]).append(spec);enroll_power.append(powr)
    centers={}
    def profile(mask):
        if mask not in centers:
            idx=bits(mask)
            centers[mask]={s:circular([arr.grid[v[:,idx].sum(1).argmax()] for v in vv]) for s,vv in by.items()}
        return centers[mask]
    rows=[]
    for r in g.itertuples():
        full,power=spectrum(r);pilot=geom(4,'distributed')
        pangle=arr.grid[full[:,bits(pilot)].sum(1).argmax()]
        for k in sizes:
            choices=fixed[k]|{'speaker':geom(k,'aperture',pangle),'quality':tuple(sorted(np.argsort(-power)[:k])),'enroll_quality':tuple(sorted(np.argsort(-np.mean(enroll_power,axis=0))[:k]))}
            for name,mask in choices.items():
                sel=bits(mask)
                theta=arr.grid[full[:,sel].sum(1).argmax()]
                ctr=profile(mask);angs={s:distance(theta,v) for s,v in ctr.items()};ordered=sorted(angs.values())
                rows.append(dict(meeting_id=mid,utterance_id=r.utterance_id,k=k,strategy=name,mask=' '.join(map(str,mask)),prediction=min(angs,key=angs.get),doa=theta,margin=ordered[1]-ordered[0],accessed_channels=7 if name=='quality' else len(set(pilot)|set(mask)) if name=='speaker' else k))
    csv(pd.DataFrame(rows),target)
print('meetings',len(list(folder.glob('*.csv'))))
d=aligned()
z=pd.concat([pd.read_csv(f) for f in sorted(folder.glob('*.csv'))],ignore_index=True).merge(d[KEY+['speaker','Spatial','duration','short_utterances','spatial_ambiguity','split']],on=KEY,validate='many_to_one')
control=z[(z.k==7)&z.strategy.eq('distributed')]
print('full-control differences',sum(control.prediction!=control.Spatial))
assert (control.prediction==control.Spatial).all()
base=z[(z.k==4)&z.strategy.eq('distributed')][KEY+['prediction']].rename(columns={'prediction':'base'})
z=z.merge(base,on=KEY,validate='many_to_one')
summary=[]
for (k,strategy),g in z.groupby(['k','strategy']):
    for split,part in [('all',g),('eval',g[g.split=='eval_set'])]:
        for group,t in [('all',part),('short',part[part.short_utterances.eq(1)]),('close',part[part.spatial_ambiguity.eq(1)])]:
            err=t.prediction!=t.speaker;baseline=t.base!=t.speaker;rate,lo,hi=cluster(t,err,np.ones(len(t)));delta,dlo,dhi=cluster(t,baseline.astype(int)-err.astype(int),np.ones(len(t)))
            summary.append(dict(k=k,strategy=strategy,split=split,group=group,n=len(t),errors=err.sum(),sae=rate,low=lo,high=hi,recovered=(baseline&~err).sum(),introduced=(~baseline&err).sum(),net=baseline.sum()-err.sum(),net_pp=delta,net_low=dlo,net_high=dhi,avg_accessed=t.accessed_channels.mean()))
csv(pd.DataFrame(summary),dst/'notsofar_summary.csv')
dump(dict(status='PARTIAL',expected_samples=len(d),processed_samples=len(control),failed_samples=0,verification_status='Subset-specific enrollment; full seven-channel control exactly reproduces 902 frozen decisions',blocker='',next_action='Integrate separately with physical UMA replay and computation benchmarks'),dst/'notsofar_status.json')
