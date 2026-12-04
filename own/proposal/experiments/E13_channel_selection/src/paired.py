"""Incremental physical enhancement effects and evaluated-mask oracle on identical natural windows."""
from study import *
dst=out(13);d=aligned()
master=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv')
env=master[master.evaluation_status.eq('included')][KEY+['estimated_snr']]
t=d.merge(env,on=KEY,validate='one_to_one');threshold=float(t[t.split.eq('dev_set')].estimated_snr.quantile(.25))
z=pd.concat([pd.read_csv(f) for f in (dst/'notsofar_masks').glob('*.csv')]).merge(t[KEY+['speaker','split','duration','estimated_snr']],on=KEY,validate='many_to_one')
base=z[z.k.eq(4)&z.strategy.eq('distributed')][KEY+['prediction']].rename(columns={'prediction':'base'})
z=z[z.split.eq('eval_set')].merge(base,on=KEY,validate='many_to_one')
report=[]
def evaluate(name,g,k):
    for cond,part in [('all',g),('low estimated SNR',g[g.estimated_snr<=threshold])]:
        if part.empty:continue
        err=part.prediction.ne(part.speaker);before=part.base.ne(part.speaker);rate,lo,hi=cluster(part,err,np.ones(len(part)))
        delta,dl,dh=cluster(part,before.astype(int)-err.astype(int),np.ones(len(part)))
        r=part.assign(H=part.prediction,H_ok=True);der=sum(gr.loc[~mapped(gr,'H'),'duration'].sum() for _,gr in r.groupby('meeting_id'))
        report.append(dict(condition=cond,k=k,strategy=name,n=len(part),meetings=part.meeting_id.nunique(),dev_snr_threshold_db=threshold,base_errors=before.sum(),errors=err.sum(),
                           recovered=(before&~err).sum(),introduced=(~before&err).sum(),net_pp=delta,net_low=dl,net_high=dh,sae=rate,low=lo,high=hi,der=100*der/part.duration.sum()))
for k,g in z.groupby('k'):
    for name,h in g.groupby('strategy'):evaluate(name,h,k)
    # When all available masks fail, use a fixed distributed mask for scoring the remaining error.
    keys=set(map(tuple,g[g.prediction.eq(g.speaker)][KEY].values))
    h=g[g.strategy.eq('distributed')].copy()
    h['prediction']=[gold if (mid,u) in keys else p for mid,u,gold,p in zip(h.meeting_id,h.utterance_id,h.speaker,h.prediction)]
    evaluate('oracle among evaluated masks',h,k)
csv(pd.DataFrame(report),dst/'natural_mask_oracle_and_snr.csv')
a=pd.read_csv(dst/'predictions.csv')
p=a[(a.phase=='test')&a.strategy.isin(['central_ch1','DAS','MVDR'])].pivot(index=['id','episode','speaker','duration'],columns='strategy',values='prediction').reset_index()
rows=[]
for name in ['DAS','MVDR']:
    for label,g in [('all',p),('short',p[p.duration<=.75])]:
        before=g.central_ch1!=g.speaker;err=g[name]!=g.speaker
        q=g.assign(delta=before.astype(int)-err.astype(int)).groupby('id').delta.mean()
        w=draws(q.index,2500);ci=bounds(100*(w@q)/len(q))
        # Fixed source windows, zero collar, single target. Optimize a permutation once per replay.
        calc=g.assign(H=g[name],H_ok=True);der_sec=sum(r.loc[~mapped(r,'H'),'duration'].sum() for _,r in calc.groupby('episode'))
        rows.append(dict(reference='central_ch1 ECAPA',model=name+' to ECAPA',group=label,n=len(g),unique_sources=len(q),recordings=g.episode.nunique(),
                         recovered=(before&~err).sum(),introduced=(~before&err).sum(),net_pp=100*q.mean(),source_ci_low=ci[0],source_ci_high=ci[1],
                         oracle_window_der=100*der_sec/g.duration.sum()))
csv(pd.DataFrame(rows),dst/'physical_enhancement_recovery.csv')
