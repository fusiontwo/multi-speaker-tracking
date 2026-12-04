"""Compare measured routing paths to random mixtures of fixed paths at equal mean cost or error."""
from itertools import combinations
from study import KEY,aligned,csv,draws,np,out,pd

dst=out(14)
if not (dst/'endpoint_benchmark_ready.json').exists():raise SystemExit(0)
raw=pd.concat([pd.read_csv(p) for p in sorted((dst/'endpoint_traces').glob('*.csv'))],ignore_index=True)
truth=aligned()[KEY+['speaker']]
scored=raw.merge(truth,on=KEY,validate='many_to_one')
scored['wrong']=scored.prediction.ne(scored.speaker)
meetings=sorted(scored.meeting_id.unique())
weights=np.row_stack([np.ones(len(meetings)),draws(meetings)])
models={}
for name,g in scored.groupby('policy'):
    t=g.groupby('meeting_id').agg(wall=('wall_ms','sum'),errors=('wrong','sum'),count=('wrong','size')).reindex(meetings)
    n=weights @ t['count'].to_numpy()
    models[name]=(weights @ t.wall.to_numpy()/n, 100*(weights @ t.errors.to_numpy())/n)
fixed=['voice','spatial','uniform'];rows=[]
def envelope(policy,axis):
    # Coordinates to minimize: SAE at a wall-time ceiling or wall time at an SAE ceiling.
    target=models[policy][axis]
    other=models[policy][1-axis]
    candidates=[];mixes=[];labels=[]
    for name in fixed:
        x,y=models[name][axis],models[name][1-axis]
        candidates.append(np.where(x<=target,y,np.inf));mixes.append(np.zeros(len(x)));labels.append((name,name))
    for left,right in combinations(fixed,2):
        x0,y0=models[left][axis],models[left][1-axis];x1,y1=models[right][axis],models[right][1-axis]
        w=np.divide(target-x0,x1-x0,out=np.full_like(target,np.nan),where=np.abs(x1-x0)>1e-12)
        valid=(w>=0)&(w<=1)
        candidates.append(np.where(valid,y0+(y1-y0)*w,np.inf));mixes.append(w);labels.append((left,right))
    all_values=np.stack(candidates)
    best=all_values.min(axis=0);which=all_values.argmin(axis=0);delta=best-other
    boot=delta[1:][np.isfinite(delta[1:])]
    j=int(which[0])
    return dict(policy=policy,comparison='equal wall time' if axis==0 else 'equal SAE',targets=len(scored)//5,meetings=len(meetings),
                measured_limit=target[0],measured_other=other[0],best_fixed_mix_other=best[0] if np.isfinite(best[0]) else np.nan,
                routing_gain=delta[0] if np.isfinite(delta[0]) else np.nan,
                low=np.quantile(boot,.025) if len(boot) else np.nan,high=np.quantile(boot,.975) if len(boot) else np.nan,
                bootstrap_feasible=len(boot),bootstrap_total=len(delta)-1,first_fixed=labels[j][0],second_fixed=labels[j][1],
                second_probability=mixes[j][0],other_unit='percentage points SAE' if axis==0 else 'milliseconds per target')
for policy in ['duration','margin']:
    for axis in [0,1]:rows.append(envelope(policy,axis))
csv(pd.DataFrame(rows),dst/'equal_budget_fixed_mixtures.csv')
