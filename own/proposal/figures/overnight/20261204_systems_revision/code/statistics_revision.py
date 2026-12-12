from shared import *
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from study import aligned
def fold(t,num,den,unit='meeting_id',scale=100):
    d=pd.DataFrame({'m':t[unit].to_numpy(),'a':np.broadcast_to(np.asarray(num,float),len(t)),'b':np.broadcast_to(np.asarray(den,float),len(t))}).groupby('m').sum()
    if not len(d) or d.b.sum()<=0:return np.nan,np.nan,np.nan
    p=scale*d.a.sum()/d.b.sum()
    if len(d)<2:return p,np.nan,np.nan
    rng=np.random.default_rng(SEED);w=rng.multinomial(len(d),np.full(len(d),1/len(d)),4000)
    a=w@d.a.to_numpy();b=w@d.b.to_numpy();s=scale*a[b>0]/b[b>0]
    return p,*np.quantile(s,[.025,.975])
def metric(row,name,t,num,den=1,scale=100):
    v,lo,hi=fold(t,num,den,scale=scale);row.update({name:v,name+'_lo':lo,name+'_hi':hi})
def save(rows,name):pd.DataFrame(rows).to_csv(RES/(name+'.csv'),index=False)
def policies():
    raw=pd.read_csv(DATA/'policy_meetings.csv.gz')
    z=raw.groupby(['protocol','meeting_id','method','budget'],as_index=False).mean(numeric_only=True)
    rows=[]
    for (p,m,b),g in z.groupby(['protocol','method','budget']):
        base=z[(z.protocol==p)&(z.method=='voice')].set_index('meeting_id').reindex(g.meeting_id)
        row=dict(protocol=p,method=m,budget=b,meetings=len(g),n=int(g.n.sum()),calls=round(g.calls.sum()),recovered_s=g.recover.sum(),harmed_s=g.harm.sum())
        for term in ['der','miss','conf','fa']:metric(row,term,g,g[term],g.den)
        metric(row,'call_pct',g,g.calls,g.n);metric(row,'gain',g,base.der.to_numpy()-g.der,g.den)
        metric(row,'fixed_net',g,g.recover-g.harm,g.active);metric(row,'voice_calls_pct',g,g.voice_calls,g.n)
        if row['calls']:metric(row,'net_seconds_per_call',g,g.recover-g.harm,g.calls,1)
        rows.append(row)
    save(rows,'policy_rates')
    pivot=z[z.budget=='published'];paired=[]
    for protocol,pg in pivot.groupby('protocol'):
        for m,others in [('uncertainty',['random','oracle','post_veto','pre_value_post_veto','voice','uniform']),('pre_value_post_veto',['random_pre_value','oracle_pre_value','uniform'])]:
            g=pg[pg.method==m]
            for o in others:
                h=z[(z.protocol==protocol)&(z.method==o)&(z.budget==('baseline' if o in ['uniform','voice'] else 'published'))].set_index('meeting_id').reindex(g.meeting_id)
                row=dict(protocol=protocol,policy=m,comparison=o,calls=g.calls.sum(),other_calls=h.calls.sum());metric(row,'der_gain',g,h.der.to_numpy()-g.der,g.den)
                rooms=pd.read_csv(src(1)/'source_meeting_metadata.csv').set_index('meeting_id').room
                room=g.assign(room=g.meeting_id.map(rooms));point,lo,hi=fold(room,h.der.to_numpy()-g.der,g.den,unit='room');row.update(rooms=room.room.nunique(),room_low=lo,room_high=hi);paired.append(row)
    save(paired,'policy_paired')
    rows=[];b=pd.read_csv(DATA/'margin_meetings.csv')
    for (p,bin),g in b.groupby(['protocol','bin']):
        row=dict(protocol=p,bin=bin,min_margin=g.lo.iloc[0],max_margin=g.hi.iloc[0],n=int(g.n.sum()),meetings=int((g.n>0).sum()),unit='utterances' if p=='oracle_bounds' else 'active seconds',repaired=g.rec.sum(),damaged=g.harm.sum())
        for name,num,den in [('voice_error',g.vbad,g.active),('spatial_error',g.sbad,g.active),('correctable',g.rec,g.active),('damage',g.harm,g.active),('recovery_given_error',g.rec,g.vbad),('damage_given_correct',g.harm,g.active-g.vbad),('net',g.rec-g.harm,g.active),('share_all_requests_if_chosen',g.calls,g.all_calls),('published_requests_within_bin',g.published_calls,g.calls)]:
            metric(row,name,g,num,den)
        rows.append(row)
    save(rows,'margin_value')
    s=pd.read_csv(DATA/'segment_values.csv');config=readj(RES/'policy_design.json');rows=[]
    for p,g in s.groupby('protocol'):
        g=g[g.margin<readj(src(14)/'endpoint_config.json')['margin_threshold']].copy()
        for col,th in [('registered_separation',config[p]['dev_median_registered_sep']),('observed_angular_margin',config[p]['dev_median_observed_angular_margin'])]:
            for lbl,t in g.groupby(g[col]>=th):
                scale=1/t.duration if p=='oracle_bounds' else 1
                row=dict(protocol=p,signal=col,dev_threshold=th,high=lbl,n=len(t),meetings=t.meeting_id.nunique());metric(row,'net',t,(t.recover-t.harm)*scale,t.active*scale);metric(row,'risk',t,t.voice_wrong*scale,t.active*scale);rows.append(row)
    save(rows,'low_margin_spatial_reliability')
    check=pd.read_csv(src(12)/'real_segmentation_routing.csv').query("method=='diarizen'").set_index('policy')
    for key,lab in [('voice','Acoustic'),('uncertainty','acoustic_margin'),('uniform','uniform_sv')]:
        q=next(r for r in pd.read_csv(RES/'policy_rates.csv').itertuples() if r.protocol=='detected' and r.method==key and r.budget in ['baseline','published'])
        np.testing.assert_allclose([q.der,q.recovered_s,q.harmed_s],[check.loc[lab,'der'],check.loc[lab,'fixed_recovered_s'],check.loc[lab,'fixed_introduced_s']],atol=1e-7)
def costs():
    allrows=[];dif=[]
    for name in ['timing','timing_census']:
        files=list((RES/name).glob('*.csv'))
        if not files:continue
        g=pd.concat([pd.read_csv(p) for p in files]);assert (g.label==g.expected).all() and (g[g.method=='gate'].called==g[g.method=='gate'].stratum).all()
        t=g.groupby(['meeting_id','segment','method','weight'],as_index=False).median(numeric_only=True)
        for m,b in t.groupby('method'):
            row=dict(sample=name,method=m,n=len(b),meetings=b.meeting_id.nunique(),population=b.weight.sum(),repetitions=len(g[g.method==m])//len(b))
            for c in ['cpu_ms','wall_ms','io_ms','gate_ms','called']:metric(row,c,b,b[c]*b.weight,b.weight,100 if c=='called' else 1)
            allrows.append(row)
        v=t[t.method=='gate'];ix=['meeting_id','segment']
        for c in ['uniform','voice']:
            base=v.merge(t[t.method==c],on=ix,suffixes=('','_base'),validate='one_to_one')
            row=dict(sample=name,policy='gate',comparator=c,n=len(base),meetings=base.meeting_id.nunique())
            for k in ['wall_ms','cpu_ms']:
                delta=base[k+'_base']-base[k]
                metric(row,k+'_saved',base,delta*base.weight,base.weight,1)
                metric(row,k+'_pct_saved',base,delta*base.weight,base[k+'_base']*base.weight)
            dif.append(row)
    save(allrows,'timing_summary');save(dif,'timing_contrasts')
def channels():
    z=pd.read_csv(DATA/'channel_trials.csv',dtype={'core':str,'expanded':str})
    truth=aligned()[KEY+['speaker','duration','nearest_enrollment_gap_deg','room','condition']]
    d=z.merge(truth.drop(columns='duration'),on=KEY,validate='many_to_one');d['error']=d.pred.ne(d.speaker);d['k']=d.core.str.len();d['end_k']=d.expanded.str.len()
    six=d[(d.policy=='fixed')&(d.k==6)][KEY+['error','pred']].rename(columns={'error':'six_err','pred':'six_label'})
    d=d.merge(six,on=KEY,validate='many_to_one');d['recovered']=d.six_err&~d.error;d['harmed']=~d.six_err&d.error
    rows=[]
    for key,g in d.groupby(['policy','k','end_k','delay','history']):
        row=dict(zip(['policy','k','end_k','delay','history'],key));row.update(n=len(g),meetings=g.meeting_id.nunique(),errors=g.error.sum(),requests=g.request.sum(),six_errors=g.six_err.sum(),recovered=g.recovered.sum(),harmed=g.harmed.sum(),sample_visits=int(g.sample_visits.sum()),pair_frames=int(g.pair_frames.sum()),decision_sample_visits=int(g.decision_sample_visits.sum()),ring_bytes_capacity=int(64000*(key[2]-key[1])*key[4]),logical_capture_samples=int(g.captured_samples.sum()))
        # Direct replay computes all expanded pairs on the suffix before replacing its core pairs.
        ns=np.rint(g.duration.to_numpy()*16000).astype(int)
        corepairs=key[1]*(key[1]-1)//2
        frames=np.maximum(1,1+(ns-512)//256)
        pilot=np.maximum(1,1+(np.minimum(ns,2000)-512)//256) if key[0]=='dynamic' else 0
        start=int(np.ceil((key[3]-key[4])*16000/256))*256
        additional=np.where(g.request.to_numpy() & ((ns-start)>=512),1+(ns-start-512)//256,0)
        row['direct_pair_frames']=int(g.pair_frames.sum()+corepairs*additional.sum())
        row['direct_fft_input_channel_samples']=int(g.sample_visits.sum()+key[1]*np.where(additional>0,ns-start,0).sum())
        expected=corepairs*(frames+pilot)+(key[2]*(key[2]-1)//2-corepairs)*additional
        np.testing.assert_array_equal(g.pair_frames.to_numpy(),expected)
        metric(row,'sae',g,g.error);metric(row,'gain_vs6',g,g.recovered.astype(int)-g.harmed.astype(int));rows.append(row)
    save(rows,'channel_rates')
    pick=d[(d.k==4)&(d.end_k==7)&(d.delay==.25)&(d.history==.25)].copy()
    meta=pd.read_csv(src(1)/'source_meeting_metadata.csv').set_index('meeting_id');pick['scenario']=pick.meeting_id.map(meta.scenario).fillna('')
    inverse=d[(d.k==4)&(d.end_k==7)&(d.delay==.25)&(d.history==0)][KEY+['error']].rename(columns={'error':'suffix_error'})
    pick=pick.merge(inverse,on=KEY,validate='one_to_one');rows=[]
    selectors={'all':np.ones(len(pick),bool),'requested':pick.request,'no request':~pick.request,'short ≤0.75':pick.duration<=.75,'long >2':pick.duration>2,'close ≤15°':pick.nearest_enrollment_gap_deg<=15,'wide >60°':pick.nearest_enrollment_gap_deg>60}
    for tag in ['WalkAndTalk','LeaveAndJoin','TalkNearWhiteboard','ShortTurnsOverlap']:selectors[tag+' meeting']=pick.scenario.str.contains('#'+tag)
    for k,mask in selectors.items():
        g=pick[mask]
        if g.empty:continue
        row=dict(condition=k,n=len(g),meetings=g.meeting_id.nunique(),six_errors=g.six_err.sum(),dynamic_errors=g.error.sum(),six_wrong_dynamic_right=g.recovered.sum(),six_right_dynamic_wrong=g.harmed.sum(),buffer_fixes=(g.suffix_error&~g.error).sum(),buffer_harms=(~g.suffix_error&g.error).sum())
        metric(row,'dynamic_gain_vs6',g,g.six_err.astype(int)-g.error.astype(int));rows.append(row)
    save(rows,'channel_failure_breakdown')
    b=pd.read_csv(DATA/'channel_timings.csv')
    t=b.groupby(KEY+['policy','weight'],as_index=False).median(numeric_only=True)
    cmd={k:g for k,g in d.groupby(['policy','k','end_k','delay','history'])}
    for name,tg in b.groupby('policy'):
        key=('fixed',int(name[-1]),int(name[-1]),0.,0.) if name.startswith('fixed') else ('dynamic',4,7,.25,.25 if name=='buffer' else 0.)
        checked=tg.merge(cmd[key][KEY+['pred']],on=KEY,suffixes=('','_ref'));assert checked.pred.eq(checked.pred_ref).all(),name
    rows=[]
    for name,tg in t.groupby('policy'):
        row=dict(policy=name,n=len(tg),meetings=tg.meeting_id.nunique(),weight_sum=tg.weight.sum())
        for f in ['cpu_ms','wall_ms','decision_cpu_ms']:metric(row,f,tg,tg[f]*tg.weight,tg.weight,1)
        rows.append(row)
    save(rows,'channel_costs')
    rows=[];bufs=[]
    for (k,end),grp in d[d.policy=='dynamic'].groupby(['k','end_k']):
        for delay,tg in grp.groupby('delay'):
            zero=tg[tg.history==0][KEY+['error']].rename(columns={'error':'before'})
            for history,g1 in tg.groupby('history'):
                g1=g1.merge(zero,on=KEY,validate='one_to_one')
                for level,mask in [('all',np.ones(len(g1),bool)),('0–0.75 s',g1.duration<=.75),('0.75–2 s',(g1.duration>.75)&(g1.duration<=2)),('>2 s',g1.duration>2)]:
                    g=g1[mask];row=dict(core=k,expanded=end,delay=delay,history=history,length=level,n=len(g),requested=g.request.sum(),recovered=(g.before&~g.error).sum(),harmed=(~g.before&g.error).sum());metric(row,'gain',g,g.before.astype(int)-g.error.astype(int));metric(row,'error',g,g.error);bufs.append(row)
    save(bufs,'channel_buffer_doses')
    # Common eligible target set isolates delay at constant membership and prefix decisions.
    common=d[(d.k==4)&(d.end_k==7)&d.request&(d.duration>=1.04)]
    for (delay,h),g in common.groupby(['delay','history']):
        row=dict(delay=delay,history=h,n=len(g),meetings=g.meeting_id.nunique(),errors=g.error.sum());metric(row,'sae',g,g.error);rows.append(row)
    assert len({r['n'] for r in rows})==1;save(rows,'channel_delay_common')
def stress():
    x=pd.read_csv(DATA/'channel_detected_intervals.csv.gz');rows=[]
    for (p,cond),t in x.groupby(['policy','condition']):
        row=dict(method=p,condition=cond,n=(t.seconds>0).sum(),meetings=t[t.seconds>0].meeting_id.nunique(),active=t.seconds.sum(),recovered=t.recovered.sum(),harmed=t.harmed.sum());metric(row,'error_active',t,t.wrong_seconds,t.seconds);metric(row,'fixed_gain_vs6',t,t.recovered-t.harmed,t.seconds);rows.append(row)
    save(rows,'spatial_overlap_transfer');g=pd.read_csv(DATA/'channel_detected_meetings.csv');rows=[]
    for p,t in g.groupby('policy'):
        row=dict(method=p,n=t.n.sum(),meetings=len(t));metric(row,'der',t,t.der,t.den);rows.append(row)
    save(rows,'spatial_detected_der')
    a=pd.read_csv(DATA/'ami_channel_transfer.csv');rows=[]
    for cond,g in [('all',a),*list(a.groupby('annotation'))]:
        if g.empty:continue
        for p in ['fixed2','fixed4','fixed6','fixed8','buffer','suffix','Acoustic']:
            row=dict(condition=cond,model=p,n=len(g),meetings=g.meeting_id.nunique(),errors=(g[p]!=g.speaker).sum());metric(row,'error',g,g[p]!=g.speaker);rows.append(row)
    save(rows,'ami_channel_conditions')
    a=pd.read_csv(DATA/'open_roster.csv').query("split=='eval_set'");rows=[]
    for p in ['voice','spatial']:
        for novel,g in a.groupby('novel'):
            row=dict(model=p,novel=novel,n=len(g),meetings=g.meeting_id.nunique(),rejected=g[p+'_unknown'].sum());metric(row,'reject',g,g[p+'_unknown']);rows.append(row)
    save(rows,'open_roster_rates')
if __name__=='__main__':
    policies();costs();channels();stress()
