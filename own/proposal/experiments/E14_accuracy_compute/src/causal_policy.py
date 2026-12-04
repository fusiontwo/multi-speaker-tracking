"""Fit a causal pilot margin threshold on independent dev meetings and score the frozen routes."""
from study import *

dst=out(14)
if not (dst/'causal_acquisition.json').exists():
    raise SystemExit(0)
traces=pd.concat([pd.read_csv(p,keep_default_na=False) for p in (dst/'causal_channel_traces').glob('*.csv')])
d=aligned()
g=traces.merge(d[KEY+['split','speaker','duration']],on=KEY,validate='one_to_one')
assert set(map(tuple, g[KEY].to_numpy()))==set(map(tuple,d[d.split.isin(['dev_set','eval_set'])][KEY].to_numpy()))
control=pd.read_csv(dst/'notsofar_policy_predictions.csv')
for k in (4,6,7):
    t=g[g.split.eq('eval_set')].merge(control[control.method.eq(f'{k} distributed')][KEY+['prediction']],on=KEY)
    assert t['fixed'+str(k)].eq(t.prediction).all()
dev=g[g.split.eq('dev_set')];t=g[g.split.eq('eval_set')].copy()
# A declared average budget of 6 simultaneously processed channels over speech time.
# Only unbuffered outcomes on validation enter the choice of threshold.
def dispatch(z,th):
    return z.prefix_margin.lt(th)&z.observed_prefix_s.ge(.25)&z.duration.gt(.25+1e-8)
def channels(z,go):
    return 4+3*(go*z.suffix_s).sum()/z.duration.sum()
def result(z,go,buffered):
    yes=(go if buffered else (go & z.can_switch))
    return np.where(yes,z.fixed7 if buffered else z.suffix7,z.fixed4)
candidates=[]
for threshold in np.r_[-np.inf,np.quantile(dev.prefix_margin,np.linspace(0,1,41)),np.inf]:
    fire=dispatch(dev,threshold)
    use=channels(dev,fire)
    if use<=6:
        candidates.append((np.mean(result(dev,fire,False)==dev.speaker),-use,-fire.sum(),threshold))
threshold=max(candidates)[-1]
go=dispatch(t,threshold);summ=[];records=[]
for policy in ['fixed4','fixed6','fixed7','unbuffered','buffered']:
    active=pd.Series(False,index=t.index)
    if policy.startswith('fixed'):
        k=int(policy[-1]);pred=t[policy];cpu=t[f'cpu{k}_ms'];wall=t[f'wall{k}_ms']
        recorded_s=k*t.duration;processed_s=recorded_s;passes=np.ones(len(t),int)
    else:
        buffered=policy=='buffered';pred=result(t,go,buffered);use=go if buffered else go&t.can_switch
        active=go
        # A short utterance may end before new channels produce a whole frame.
        # The decision to open the extra inputs never uses that future duration.
        # A completed pilot covering the entire turn is reused without a second pass.
        pilot_covers=t.duration.le(t.observed_prefix_s+1e-8)
        second=~pilot_covers
        cpu=t.pilot_cpu_ms+second*np.where(use,t.cpu7_ms if buffered else t.suffix7_cpu_ms,t.cpu4_ms)
        wall=t.pilot_wall_ms+second*np.where(use,t.wall7_ms if buffered else t.suffix7_wall_ms,t.wall4_ms)
        passes=1+second.astype(int)
        recorded_s=7*t.duration if buffered else 4*t.duration+3*go*t.suffix_s
        processed_s=4*t.observed_prefix_s+second*np.where(use,7*t.duration if buffered else 7*t.suffix_s,4*t.duration)
    err=np.asarray(pred!=t.speaker);baseline=(t.fixed4!=t.speaker).to_numpy();net=baseline.astype(int)-err.astype(int)
    sae,ll,ul=cluster(t,err,np.ones(len(t)));gain,lo,hi=cluster(t,net,np.ones(len(t)))
    joined=t.assign(H=pred,H_ok=True)
    der=100*sum(h.loc[~mapped(h,'H'),'duration'].sum() for _,h in joined.groupby('meeting_id'))/t.duration.sum()
    summ.append(dict(policy=policy,n=len(t),meetings=t.meeting_id.nunique(),threshold=str(threshold) if not policy.startswith('fixed') else '',
                     error=int(err.sum()),sae=sae,low=ll,high=ul,der=der,recovered=int((baseline&~err).sum()),introduced=int((~baseline&err).sum()),
                     net_pp=gain,net_low=lo,net_high=hi,extra_requests=int(active.sum()),new_channel_suffix_with_frame=int((active&t.can_switch).sum()),
                     captured_channels_per_s=float(np.sum(recorded_s)/t.duration.sum()),processed_channels_per_s=float(np.sum(processed_s)/t.duration.sum()),
                     invocations=int(np.sum(passes)),mean_cpu_ms=float(cpu.mean()),mean_wall_ms=float(wall.mean()),rtf=wall.sum()/1000/t.duration.sum()))
    records.append(t[KEY].assign(policy=policy,prediction=pred,trigger=active.to_numpy(),measured_cpu_ms=cpu,measured_wall_ms=wall))
csv(pd.concat(records),dst/'causal_policy_predictions.csv')
csv(pd.DataFrame(summ),dst/'causal_policy_metrics.csv')
dump(dict(validation_meetings=sorted(dev.meeting_id.unique()),test_meetings=sorted(t.meeting_id.unique()),threshold=str(threshold),
          maximum_dev_captured_channels_per_s=6,dev_selected_sae=100*(1-max(candidates)[0]),
          recomputation='Full second-pass CPU and read time charged. Prefix always read on four. Buffered policy continuously captures all seven. Unbuffered suffix begins after pilot and measured 20 ms scheduling tick.'),
     dst/'causal_policy_config.json')
predictions=pd.concat(records).pivot(index=KEY,columns='policy',values='prediction')
truth=t.set_index(KEY).reindex(predictions.index).speaker
contrasts=[]
for before_name,after_name in [('unbuffered','buffered'),('fixed6','unbuffered'),('fixed6','buffered'),('fixed7','unbuffered')]:
    before=predictions[before_name].ne(truth);after=predictions[after_name].ne(truth)
    net,lo,hi=cluster(predictions.reset_index(),before.astype(int)-after.astype(int),np.ones(len(t)))
    contrasts.append(dict(baseline=before_name,policy=after_name,n=len(t),recovered=(before&~after).sum(),introduced=(~before&after).sum(),net_pp=net,low=lo,high=hi))
csv(pd.DataFrame(contrasts),dst/'causal_policy_contrasts.csv')
