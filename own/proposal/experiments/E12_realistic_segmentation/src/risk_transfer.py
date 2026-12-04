"""Pair policies on the same detected intervals and resample rooms as well as meetings."""
import itertools
from study import cluster,csv,np,out,pd
dst=out(12);path=dst/'routing_per_meeting.csv'
if not path.exists():raise SystemExit(0)
observed=pd.read_csv(path)
rooms=pd.read_csv(out(1)/'source_meeting_metadata.csv').set_index('meeting_id').room
all_rows=[]
for method,t in observed.groupby('method'):
    for baseline,policy in [('Acoustic','uniform_sv'),('Acoustic','acoustic_margin'),('uniform_sv','acoustic_margin')]:
        x=t[t.policy==baseline].set_index('meeting_id')
        y=t[t.policy==policy].set_index('meeting_id')
        same=x.index.intersection(y.index)
        if len(same)<2:continue
        x=x.reindex(same);y=y.reindex(same)
        assert np.array_equal(x.segments,y.segments) and np.allclose(x.reference,y.reference)
        delta=x.der_seconds-y.der_seconds
        for name,keys in [('meeting',pd.Series(same,index=same)),('room',rooms.reindex(same))]:
            assert keys.notna().all()
            frame=pd.DataFrame({'meeting_id':keys.to_numpy()});point,lo,hi=cluster(frame,delta,x.reference)
            net=pd.Series(delta.to_numpy(),index=keys.to_numpy()).groupby(level=0).sum().to_numpy()
            if len(net)<=16:
                null=np.asarray(list(itertools.product([-1,1],repeat=len(net))))@net
                p=(np.abs(null)>=abs(net.sum())-1e-8).mean()
            else:
                null=np.random.default_rng(20261203).choice([-1,1],(50000,len(net)))@net
                p=(1+np.count_nonzero(np.abs(null)>=abs(net.sum())-1e-8))/(1+len(null))
            all_rows.append(dict(method=method,baseline=baseline,policy=policy,unit=name,clusters=len(net),meetings=len(same),
                                 segments=int(y.segments.sum()),reference_s=x.reference.sum(),baseline_der=100*x.der_seconds.sum()/x.reference.sum(),
                                 der=100*y.der_seconds.sum()/x.reference.sum(),der_gain=point,low=lo,high=hi,paired_sign_p=p,
                                 logical_spatial_calls=int(y.spatial_calls.sum()),baseline_spatial_calls=int(x.spatial_calls.sum()),
                                 cpwer_gain=100*(x.cp_edits-y.cp_edits).sum()/x.cp_reference.sum()))
if all_rows:
    result=pd.DataFrame(all_rows)
    for _,g in result.groupby(['method','unit']):
        order=g.sort_values('paired_sign_p')
        result.loc[order.index,'holm_three']=np.minimum(1,np.maximum.accumulate(order.paired_sign_p*np.arange(len(order),0,-1)))
    csv(result,dst/'risk_transfer_contrasts.csv')
native=pd.read_csv(dst/'per_meeting.csv')
native=native[(native.method=='diarizen_native')&(native.model=='Diarizen')].set_index('meeting_id')
control=observed[(observed.method=='diarizen')&(observed.policy=='acoustic_margin')].set_index('meeting_id')
support=native.index.intersection(control.index)
if len(support)>1:
    n=native.loc[support];r=control.loc[support]
    assert np.allclose(n.reference,r.reference)
    rows=[]
    for label,g in [('native multi-speaker diarization',n),('one registered speaker per detected interval',r)]:
        point,lo,hi=cluster(g.reset_index(),g.der_seconds,g.reference)
        rows.append(dict(system=label,meetings=len(g),reference_s=g.reference.sum(),der=point,low=lo,high=hi,
                         miss_pct=100*g.miss.sum()/g.reference.sum(),false_alarm_pct=100*g.false_alarm.sum()/g.reference.sum(),
                         confusion_pct=100*g.confusion.sum()/g.reference.sum()))
    csv(pd.DataFrame(rows),dst/'native_vs_single_output.csv')
