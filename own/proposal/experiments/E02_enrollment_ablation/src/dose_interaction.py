"""Test model-by-enrollment changes on the same official targets with both completed seed draws."""
import itertools
from study import KEY,cluster,csv,np,out,pd
dst=out(2)/'astra_dose'
if not (dst/'local_scored.csv').exists() or not (dst/'scored_doses.csv').exists():raise SystemExit(0)
a=pd.read_csv(dst/'scored_doses.csv').query("split=='eval_set'").copy()
q=pd.read_csv(dst/'local_scored.csv').query("split=='eval_set' and checkpoint=='4b-control'").copy()
key=KEY+['seed','count','prompt_hash']
g=a.merge(q[key+['answer','status','returned']].rename(columns={'returned':'local_returned'}),on=key,validate='one_to_one')
g['complete']=g.returned&g.local_returned
done=g.groupby(KEY).complete.sum()
g=g[pd.MultiIndex.from_frame(g[KEY]).isin(done[done.eq(4)].index)]
if not len(g):raise SystemExit(0)
assert g.groupby(KEY+['seed'])['count'].nunique().eq(2).all()
compare={}
for name,pred,valid in [('Qwen4Q','answer',g.status.eq('ok')),('Astra','language',g.valid.eq(True)),('Spatial','spatial',True),('Acoustic','acoustic',True)]:
    with_error=g.assign(error=~(g[pred].eq(g.speaker)&valid))
    wide=with_error.pivot(index=KEY+['seed'],columns='count',values='error').astype(float)
    compare[name]=(wide[1]-wide[3]).groupby(level=KEY).mean()
rows=[]
for a,b in itertools.combinations(compare,2):
    d=(compare[a]-compare[b]).rename('difference').reset_index()
    mean,lo,hi=cluster(d,d.difference,np.ones(len(d)))
    v=d.difference.to_numpy();v=v[v!=0]
    if len(v)<=16:
        null=np.asarray(list(itertools.product([-1,1],repeat=len(v)))).reshape(2**len(v),len(v))@v
        p=(np.abs(null)>=abs(v.sum())).mean()
    else:
        null=np.random.default_rng(20261203).choice([-1,1],size=(50000,len(v)))@v
        p=(1+(np.abs(null)>=abs(v.sum())).sum())/(1+len(null))
    rows.append(dict(a=a,b=b,n=len(d),meetings=d.meeting_id.nunique(),gain_a=100*compare[a].mean(),gain_b=100*compare[b].mean(),
                     difference_pp=mean,low=lo,high=hi,meeting_swap_p=p,all_official_targets=len(d)==34))
table=pd.DataFrame(rows).sort_values('meeting_swap_p')
table['holm_six']=np.minimum(1,np.maximum.accumulate(table.meeting_swap_p*np.arange(len(table),0,-1)))
csv(table,dst/'matched_modality_dose_interaction.csv')
