"""Score captured endpoint decisions and pair timings on identical official-test utterances."""
from study import KEY, aligned, cluster, csv, dump, mapped, np, out, pd
import json

dst=out(14)
folder=dst/'endpoint_traces'
files=sorted(folder.glob('*.csv'))
if not files:raise SystemExit(0)
traces=pd.concat([pd.read_csv(path) for path in files],ignore_index=True)
assert not traces.duplicated(KEY+['policy']).any()
gold=aligned().query("split=='eval_set'")
traces=traces.merge(gold[KEY+['duration','speaker','Acoustic','Spatial']],on=KEY,validate='many_to_one')
old=pd.read_csv(out(11)/'policy_predictions.csv')
controls={'voice':'Acoustic','spatial':'Spatial','uniform':'SV uniform','duration':'Duration selector'}
provenance=[]
for name,prior in controls.items():
    x=traces[traces.policy.eq(name)].merge(old[old.policy.eq(prior)],on=KEY,validate='one_to_one')
    provenance.append(dict(policy=name,n=len(x),different_labels=int(x.prediction_x.ne(x.prediction_y).sum()),
                           different_calls=int((x.voice.ne(x.acoustic_called)|x.spatial.ne(x.spatial_called)).sum())))
csv(pd.DataFrame(provenance),dst/'endpoint_replay_checks.csv')
base=traces[traces.policy.eq('voice')].set_index(KEY)
results=[]
for name,g in traces.groupby('policy'):
    h=g.set_index(KEY).reindex(base.index)
    assert h.prediction.notna().all() and (h.channels_read==np.where(h.spatial,7,1)).all()
    ref=base.prediction.ne(base.speaker);err=h.prediction.ne(h.speaker)
    f=h.reset_index()
    gain,lo,hi=cluster(f,ref.astype(int)-err.astype(int),np.ones(len(h)))
    rate,slo,shi=cluster(f,err,np.ones(len(h)))
    dw,dl,dh=cluster(f,(base.wall_ms-h.wall_ms)/100,np.ones(len(h)))
    clock=pd.to_numeric(h.wall_ms)
    mean_wall,wall_lo,wall_hi=cluster(f,clock/100,np.ones(len(h)))
    mapped_frame=f.assign(H=f.prediction,H_ok=True)
    der=100*sum(t.loc[~mapped(t,'H'),'duration'].sum() for _,t in mapped_frame.groupby('meeting_id'))/h.duration.sum()
    results.append(dict(policy=name,n=len(h),meetings=h.reset_index().meeting_id.nunique(),seconds=h.duration.sum(),
                        errors=int(err.sum()),sae=rate,low=slo,high=shi,der=der,recovered=(ref&~err).sum(),introduced=(~ref&err).sum(),
                        gain_pp=gain,gain_low=lo,gain_high=hi,voice_calls=h.voice.sum(),spatial_calls=h.spatial.sum(),
                        mean_channels=h.channels_read.mean(),wall_ms=mean_wall,wall_low=wall_lo,wall_high=wall_hi,p95_wall_ms=clock.quantile(.95),
                        cpu_ms=h.cpu_ms.mean(),io_ms=h.io_ms.mean(),decision_us=1000*h.decision_ms.mean(),
                        mean_saved_ms_vs_voice=dw,saved_ms_low=dl,saved_ms_high=dh,rtf=clock.sum()/1000/h.duration.sum()))
t=pd.DataFrame(results)
t['pareto_wall']=[not ((t.wall_ms<=r.wall_ms)&(t.errors<=r.errors)&((t.wall_ms<r.wall_ms)|(t.errors<r.errors))).any() for r in t.itertuples()]
csv(t,dst/'endpoint_metrics.csv')
# Spend exactly the same number of extra calls in each measured meeting.
# Random calls choose the uniform S/V result; the number of triggers is observed, not the identity.
a=traces[traces.policy.eq('margin')].set_index(KEY).reindex(base.index)
mix=traces[traces.policy.eq('uniform')].set_index(KEY).reindex(base.index)
rng=np.random.default_rng(20261203)
change=base.prediction.ne(base.speaker).astype(int)-mix.prediction.ne(base.speaker).astype(int)
observed=int((base.prediction.ne(base.speaker).astype(int)-a.prediction.ne(base.speaker).astype(int)).sum())
null=np.zeros(10000,dtype=int)
for mid,z in a.groupby(level=0):
    k=int(z.spatial.sum())
    if k:
        chosen=np.argpartition(rng.random((len(null),len(z))),k-1,axis=1)[:,:k]
        null+=change.loc[z.index].to_numpy()[chosen].sum(axis=1)
dump(dict(seed=20261203,draws=len(null),meetings=len(files),n=len(a),calls=int(a.spatial.sum()),observed_net=observed,
          expected_random_net=float(null.mean()),random_95=np.quantile(null,[.025,.975]).tolist(),
          p_one_sided=(int((null>=observed).sum())+1)/(len(null)+1),
          scope='Exchangeable within-meeting trigger positions; conditional on identical actual numbers of calls. No timing is attributed to this simulated allocation.'),
     dst/'endpoint_matched_random.json')
# Replace the duration selector by the same count of spatial-only invocations per
# meeting. Both candidate paths were individually timed on every target, so the
# random allocation can also be charged its measured underlying processing cost.
dur=traces[traces.policy.eq('duration')].set_index(KEY).reindex(base.index)
sp=traces[traces.policy.eq('spatial')].set_index(KEY).reindex(base.index)
select=dur.spatial.astype(bool)
assert dur.prediction.eq(sp.prediction.where(select,base.prediction)).all()
delta=base.prediction.ne(base.speaker).astype(int)-sp.prediction.ne(sp.speaker).astype(int)
cost=(sp.wall_ms-base.wall_ms)
rng=np.random.default_rng(20261203)
random_gain=np.zeros(10000,dtype=int)
random_time=np.full(10000,base.wall_ms.sum())
for mid,z in dur.groupby(level=0):
    k=int(z.spatial.sum())
    if k:
        positions=np.argpartition(rng.random((len(random_time),len(z))),k-1,axis=1)[:,:k]
        random_gain+=delta.loc[z.index].to_numpy()[positions].sum(axis=1)
        random_time+=cost.loc[z.index].to_numpy()[positions].sum(axis=1)
random_time/=len(dur)
observed=int((select*delta).sum())
result=dict(seed=20261203,draws=len(random_gain),n=len(dur),meetings=len(files),spatial_only=int(select.sum()),
            acoustic_only=int((~select).sum()),duration_net=observed,random_mean_net=random_gain.mean(),
            random_net_95=np.quantile(random_gain,[.025,.975]).tolist(),
            random_at_least_observed_p=(1+np.count_nonzero(random_gain>=observed))/(len(random_gain)+1),
            duration_measured_ms=dur.wall_ms.mean(),duration_reconstructed_ms=base.wall_ms.where(~select,sp.wall_ms).mean(),
            random_mean_ms=random_time.mean(),random_ms_95=np.quantile(random_time,[.025,.975]).tolist(),
            scope='Oracle endpoint known. Equal per-meeting model invocation counts, different wall times because ECAPA cost scales with duration. Random times are computed from actually measured single-path times. Independent switch overhead is excluded from the random reconstruction.')
dump(result,dst/'duration_matched_invocations.json')
