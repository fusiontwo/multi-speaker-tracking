"""Aggregate independent denominators, paired uncertainty, activity costs and ownership sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from common import OUT,CONFIG,cohort,read
from scoring import rates,refs

PRIMARY='extension'
METRICS={
 'first_id_accuracy':('birth_correct','new',100), 'confirmed_false_per_hour':('confirmed_false','audio_seconds',3600),
 'unresolved_per_hour':('birth_unresolved','audio_seconds',3600), 'correct_new_per_hour':('birth_correct','audio_seconds',3600),
 'recall30':('within30','eligible30',100),'restricted_delay30':('restricted_delay30_sum','eligible30',1),
 'retained_activity':('retained','baseline_correct',100),'abstention':('deferred','queries',100),
 'reuse_prebound':('reuse_correct_previously_registered','reuse_registered_opportunities',100),
 'switch_rate':('switches','transitions',100),'aux_correct_new_per_hour':('aux_correct_new','audio_seconds',3600),
 'rescued30':('rescued30','overlooked30',100)}

def column(d,name):
    return d.get(name,pd.Series(0.,index=d.index)).fillna(0)

def raw(stage):
    d=pd.read_csv(OUT/(stage+'_metrics_by_meeting.csv')).fillna(0)
    d['confirmed_false']=column(d,'birth_duplicate')+column(d,'birth_silence')
    return d

def intervals(d,stage):
    result=[]
    rng=np.random.default_rng(CONFIG['seed'])
    for co,f in d.groupby('cohort'):
        for unit in ['session','room']:
            groups=sorted(f[unit].unique());n=len(groups)
            bootstrap=rng.multinomial(n,np.full(n,1/n),size=5000)
            series={}
            for p,g in f.groupby('policy'):
                table=g.groupby(unit).sum(numeric_only=True).reindex(groups)
                for m,(num,den,scale) in METRICS.items():
                    a=column(table,num).to_numpy();b=column(table,den).to_numpy()
                    bd=bootstrap@b;an=bootstrap@a
                    series[p,m]=(a.sum()/b.sum()*scale if b.sum() else np.nan,
                                 np.divide(scale*an,bd,out=np.full(len(bd),np.nan),where=bd>0))
            for p,b in read(OUT/'design_lock.json')['comparisons']:
                for m in METRICS:
                    x,y=series[p,m];u,v=series[b,m]
                    lo,hi=np.nanpercentile(y-v,[2.5,97.5])
                    result.append(dict(cohort=co,cluster=unit,clusters=n,policy=p,comparison=b,metric=m,difference=x-u,q025=lo,q975=hi))
    pd.DataFrame(result).to_csv(OUT/(stage+'_paired_intervals.csv'),index=False)

def grouped(d,keys):
    return d.groupby(keys).sum(numeric_only=True)

def gate(stage):
    d=pd.read_csv(OUT/(stage+'_gate_metrics.csv.gz')).fillna(0)
    cost=pd.read_csv(OUT/(stage+'_gate_cost.csv.gz'))
    keys=['cohort','base','stride','variant']
    c=grouped(cost,keys);rows=[]
    for idx,z in grouped(d,keys).iterrows():
        v=c.loc[idx]
        rows.append(dict(zip(keys,idx))|rates(z)|{k:z.get(k,0) for k in ['new','birth_correct','birth_duplicate','birth_silence','birth_unresolved','audio_seconds','within30','eligible30','damaged','recovered']}|
             {k:v[k] for k in ['requested','completed','expired','vetoes','measured_s','common_budget_s']}|dict(milliseconds_per_audio_minute=60000*v.measured_s/z.audio_seconds))
    pd.DataFrame(rows).to_csv(OUT/(stage+'_verification_frontier.csv'),index=False)
    for typ,suffix,group in [('separator_metrics','.csv',['cohort','selection']),
                              ('equal_cost_metrics','.csv.gz',['cohort','base','stride','feature','selection'])]:
        t=pd.read_csv(OUT/(stage+'_'+typ+suffix))
        new=[]
        for idx,z in grouped(t,group).iterrows():
            costkey='measured_s' if typ=='separator_metrics' else 'exact_same_compute_s'
            new.append(dict(zip(group,idx))|rates(z)|dict(cost_s=z[costkey],birth_correct=z.birth_correct,
                confirmed_false=z.get('birth_silence',0)+z.get('birth_duplicate',0),unresolved=z.get('birth_unresolved',0),
                requested=z['requested' if typ=='separator_metrics' else 'calls'],milliseconds_per_audio_minute=60000*z[costkey]/z.audio_seconds))
        pd.DataFrame(new).to_csv(OUT/(stage+'_'+typ+'_summary.csv'),index=False)

def identification_bound(births,ref):
    # Optimistic matching assigns distinct people to unknown births from *any* annotated active source at the time;
    # a correctly witnessed birth is mandatory, confirmed false births may never be credited.
    fixed=set(births.loc[births.first_status=='correct','reference'])
    unknown=births[births.first_status=='unresolved'];k=len(ref['first'])
    if len(unknown)==0:return len(fixed)
    allowed=ref['coverage'][unknown.block.to_numpy()]>=.2
    if fixed:allowed[:,list(fixed)]=False
    i,j=linear_sum_assignment(-allowed.astype(int))
    return len(fixed)+int(allowed[i,j].sum())

def breakdown(stage,d):
    pe=pd.read_csv(OUT/(stage+'_people.csv.gz'));births=pd.read_csv(OUT/(stage+'_births.csv.gz'))
    totals=[];deadline=[];lim=[]
    for sid,x in births.groupby('session'):
        ref=refs(sid)
        for (co,p),g in x.groupby(['cohort','policy']):
            lim.append(dict(cohort=co,policy=p,session=sid,new=len(g),certified=(g.first_status=='correct').sum(),
                             optimistic=identification_bound(g,ref)))
    pd.DataFrame(lim).to_csv(OUT/(stage+'_first_id_bounds.csv'),index=False)
    for (co,p),g in pe.groupby(['cohort','policy']):
        z=d[(d.cohort==co)&(d.policy==p)].sum(numeric_only=True)
        h=births[(births.cohort==co)&(births.policy==p)]
        for sec in [5,15,30,60]:
            v=g[g.remaining_s>=sec]
            for label,w in [('all',v),('overlap_arrival',v[v.overlap_on_arrival]),('missed_by_mono_at30',v[v.baseline_missed30])]:
                deadline.append(dict(cohort=co,policy=p,deadline=sec,subset=label,people=len(w),
                   detected=int((w.detection_delay<=sec).sum()),correct=int((w.first_correct_delay<=sec).sum()),
                   restricted_delay=float(w.first_correct_delay.fillna(sec).clip(upper=sec).mean())))
        totals.append(dict(cohort=co,policy=p,people=len(g),observed_correct=len(g.dropna(subset='first_correct_delay')),
           median_detection_hit=g.detection_delay.median(),median_first_correct_hit=g.first_correct_delay.median(),
           p90_first_correct_hit=g.first_correct_delay.quantile(.9),new=len(h),auxiliary_births=int(h.branch.sum()),
           aux_certified=int(((h.branch==1)&(h.first_status=='correct')).sum()),
           aux_certified_earlier_than_mono=int(((h.branch==1)&(h.first_status=='correct')&h.target_unregistered_by_mono).sum()),
           new_confirmed_false=z.confirmed_false,unresolved_births=z.get('birth_unresolved',0),
           recovered_activity=z.get('recovered',0),damaged_activity=z.get('damaged',0),
           retained_activity=z.get('retained',0),baseline_correct_activity=z.get('baseline_correct',0)))
    pd.DataFrame(deadline).to_csv(OUT/(stage+'_deadlines.csv'),index=False)
    pd.DataFrame(totals).to_csv(OUT/(stage+'_identity_breakdown.csv'),index=False)

def controlled(stage):
    d=pd.read_csv(OUT/(stage+'_controlled_metrics.csv.gz')).fillna({'b_correct_within30':False})
    out=[]
    for (co,p,cond,db),v in d.groupby(['cohort','policy','condition','relative_db']):
        z=v.sum(numeric_only=True)
        out.append(dict(cohort=co,policy=p,condition=cond,relative_db=db,scenes=len(v),rooms_meetings=v.session.nunique(),
                   overlap_detect=int(v.b_present_first_overlap.sum()),overlap_correct=int(v.b_correct_during_first_overlap.sum()),
                   correct30=int(v.b_correct_within30.sum()),enrolled_before_return=int(v.b_registered_before_return.sum()),
                   returned_correct=int(v.b_reused_correct_on_return.sum()),aux_proposals=z.overlap_aux_queries,
                   aux_distinct=z.overlap_aux_distinct,first_id=rates(z)['first_id_accuracy'],false_births=z.get('birth_duplicate',0)+z.get('birth_silence',0)))
    pd.DataFrame(out).to_csv(OUT/(stage+'_control_summary.csv'),index=False)

if __name__=='__main__':
    import sys
    stage=sys.argv[1];d=raw(stage)
    intervals(d,stage);gate(stage);breakdown(stage,d);controlled(stage)
