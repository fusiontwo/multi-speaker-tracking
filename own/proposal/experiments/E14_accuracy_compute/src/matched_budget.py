"""Compare a measured adaptive trace to outcome-blind controls at equal calls and equal CPU budget."""
from study import *
dst=out(14);d=pd.read_csv(dst/'notsofar_policy_predictions.csv')
base=d[d.method.eq('4 distributed')].set_index(KEY).sort_index()
extra=d[d.method.eq('7 distributed')].set_index(KEY).reindex(base.index)
e4=base.prediction.ne(base.speaker).astype(int).to_numpy();e7=extra.prediction.ne(extra.speaker).astype(int).to_numpy()
cost4=base.cpu_ms.to_numpy();cost7=extra.cpu_ms.to_numpy();rng=np.random.default_rng(SEED)
group=list(base.reset_index().groupby('meeting_id').indices.values())
res=[];trace=[]
for name,t in d[d.method.str.startswith('Adaptive')].groupby('method'):
    t=t.set_index(KEY).reindex(base.index);fire=t.invocations.eq(2).to_numpy();err=t.prediction.ne(t.speaker).astype(int).to_numpy()
    assert np.array_equal(err,np.where(fire,e7,e4))
    target_extra=cost7[fire].sum()
    for mode in ['same calls within each meeting','same total buffered CPU budget']:
        draws_err=[];cpu=[];calls=[]
        for rep in range(300):
            dispatch=np.zeros(len(t),bool)
            if mode.startswith('same calls'):
                for idx in group:
                    idx=np.asarray(idx);dispatch[rng.permutation(idx)[:fire[idx].sum()]]=True
            else:
                perm=rng.permutation(len(t));cs=np.cumsum(cost7[perm]);dispatch[perm[cs<=target_extra]]=True
            h=np.where(dispatch,e7,e4);draws_err.append(h)
            cpu.append((cost4+dispatch*cost7).mean());calls.append(int(dispatch.sum()))
            trace.append(dict(policy=name,control=mode,rep=rep,errors=int(h.sum()),extra_calls=int(dispatch.sum()),mean_cpu_ms=cpu[-1]))
        errors=np.mean(draws_err,axis=0)
        delta,lo,hi=cluster(base.reset_index(),errors-err,np.ones(len(t)))
        res.append(dict(policy=name,control=mode,n=len(t),meetings=len(group),replicates=300,actual_errors=err.sum(),mean_control_errors=errors.sum(),
                        actual_sae=100*err.mean(),control_sae=100*errors.mean(),improvement_pp=delta,low=lo,high=hi,actual_extra_calls=fire.sum(),
                        control_extra_calls=np.mean(calls),actual_cpu_ms=(cost4+fire*cost7).mean(),control_cpu_ms=np.mean(cpu),
                        randomization_tail=(1+np.sum(np.sum(draws_err,axis=1)<=err.sum()))/301))
csv(pd.DataFrame(res),dst/'matched_budget_controls.csv');csv(pd.DataFrame(trace),dst/'budget_control_draws.csv')
