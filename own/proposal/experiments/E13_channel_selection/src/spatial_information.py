"""Select among measured geometry masks by their observed candidate margin; count all accessed channels."""
from study import *
dst=out(13);rows=[]
def choose(g,cols,model):
    g=g.sort_values(cols+['mask','strategy'],kind='stable').drop_duplicates(cols+['mask'])
    pick=g.loc[g.groupby(cols).margin.idxmax()].copy()
    # Obtaining the margins of all candidate masks costs at least their sensor union and each score calculation.
    union=g.groupby(cols)['mask'].agg(lambda arr:len(set().union(*(set(str(z).split()) for z in arr))))
    count=g.groupby(cols).size()
    p=pick.set_index(cols);p['observed_channels']=union;p['mask_evaluations']=count;p['policy']='maximum candidate score margin';p['dataset']=model
    return p.reset_index()
natural=pd.concat([pd.read_csv(p) for p in (dst/'notsofar_masks').glob('*.csv')],ignore_index=True)
allowed=['central','distributed','aperture','random7','random19','random31']
n=natural[natural.strategy.isin(allowed)]
p=choose(n,KEY+['k'],'NOTSOFAR')
fixed=n[n.strategy.eq('distributed')&n.k.eq(4)][KEY+['prediction']].rename(columns={'prediction':'base'})
a=p.merge(aligned()[KEY+['speaker','split']],on=KEY,validate='many_to_one').merge(fixed,on=KEY,validate='many_to_one')
for k,g in a[a.split.eq('eval_set')].groupby('k'):
    e=g.prediction.ne(g.speaker);b=g.base.ne(g.speaker);delta,lo,hi=cluster(g,b.astype(int)-e.astype(int),np.ones(len(g)))
    rows.append(dict(dataset='NOTSOFAR B',k=k,n=len(g),meetings=g.meeting_id.nunique(),sae=100*e.mean(),recovered=(b&~e).sum(),introduced=(~b&e).sum(),net_pp=delta,low=lo,high=hi,
                     avg_channels_observed=g.observed_channels.mean(),avg_masks_scored=g.mask_evaluations.mean()))
u=pd.read_csv(dst/'predictions.csv');u=u[u.phase.eq('test')&u.strategy.isin(allowed)]
uk=['episode','id']
pu=choose(u,uk+['k'],'UMA replay');bu=u[u.strategy.eq('distributed')&u.k.eq(4)][uk+['prediction']].rename(columns={'prediction':'base'})
q=pu.merge(bu,on=uk,validate='many_to_one')
for k,g in q.groupby('k'):
    e=g.prediction.ne(g.speaker);b=g.base.ne(g.speaker);vec=g.assign(diff=b.astype(int)-e.astype(int)).groupby('id')['diff'].mean()
    lo,hi=bounds(100*draws(vec.index,2500)@vec/len(vec))
    rows.append(dict(dataset='UMA physical replay',k=k,n=len(g),meetings=1,sae=100*e.mean(),recovered=(b&~e).sum(),introduced=(~b&e).sum(),net_pp=100*vec.mean(),low=lo,high=hi,
                     avg_channels_observed=g.observed_channels.mean(),avg_masks_scored=g.mask_evaluations.mean()))
csv(pd.DataFrame(rows),dst/'observed_spatial_information.csv')
csv(a,dst/'information_natural_predictions.csv');csv(q,dst/'information_physical_predictions.csv')
