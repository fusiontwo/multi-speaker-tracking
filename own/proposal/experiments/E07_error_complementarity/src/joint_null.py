"""Keep paired LLM outputs together when randomizing their alignment within a meeting."""
from study import *
d=aligned();rng=np.random.default_rng(SEED);n=10000
terms=['Qwen correct','Astra correct','Qwen only','Astra only','both','at least one']
sims={a:np.zeros(n,int) for a in terms};observed={a:0 for a in terms}
def terms_for(q,a):return dict(zip(terms,[q,a,q&~a,a&~q,a&q,a|q]))
for mid,g in d.groupby('meeting_id'):
    mask=g.Spatial_err&g.Acoustic_err
    if not mask.any():continue
    truth=g.loc[mask,'speaker'].to_numpy(dtype='U2')
    names=g[['Qwen','Astra']].to_numpy(dtype='U2');k=len(truth)
    origins=np.argsort(rng.random((n,len(g))),axis=1)[:,:k]
    sampled=names[origins]
    for t,a in terms_for(sampled[:,:,0]==truth,sampled[:,:,1]==truth).items():sims[t]+=a.sum(1)
    actual=names[mask]
    for t,a in terms_for(actual[:,0]==truth,actual[:,1]==truth).items():observed[t]+=a.sum()
rows=[]
for t in terms:
    dist=sims[t];actual=observed[t]
    rows.append(dict(statistic=t,observed=actual,n_joint=13,expected_within_meeting=dist.mean(),null_low=np.quantile(dist,.025),null_high=np.quantile(dist,.975),
                     p_higher=(1+(dist>=actual).sum())/(1+n),seed=SEED,permutations=n,
                     null='Joint Qwen/Astra predicted labels permuted intact over all targets inside each meeting; fixed truth and fixed S/V error membership'))
csv(pd.DataFrame(rows),out(7)/'joint_language_alignment_null.csv')
