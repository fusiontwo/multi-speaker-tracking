"""Determine whether missed people had any eligible evidence before the registration deadline."""
import sys
import numpy as np
import pandas as pd
from common import OUT,CONFIG,cohort,read
from scoring import refs,score_session
from inventory import load_features

def diagnose(stage):
    results=[];arrivals=[]
    for row in cohort(stage):
        sid=row['session'];g=refs(sid)
        raw=pd.read_csv(OUT/'blind'/stage/(sid+'.csv.gz'))
        mono=score_session(raw[raw.policy=='mono_immediate'].to_dict('records'),g)
        shared=raw[raw.policy=='immediate'][['block','branch']].to_numpy(dtype=int)
        for name in ['immediate','immediate_at_defer','acc_acoustic','acc_spatial','acc_combined','defer_acoustic','defer_combined','diverse_acoustic','diverse_spatial_voice']:
            v=raw[raw.policy==name].reset_index(drop=True);ev=v[['block','branch']].to_numpy(dtype=int);assert np.array_equal(ev,shared)
            s=score_session(v.to_dict('records'),g,details=True)
            logs=pd.DataFrame(s['logs'])
            for k,t in enumerate(g['first']):
                if len(g['uem'])-t<30:continue
                missed=mono['first'].get(k,np.inf)>t+30
                ok=s['first'].get(k,np.inf)<=t+30
                w=logs[(logs.block+1>=t)&(logs.emit_s<=t+30)]
                supported=w[w.witness==k]
                possible=w[(w.witness==k)|((w.witness==-2)&(g['coverage'][w.block,k]>=.2))]
                acts=supported[supported.action!='DEFER']
                if ok:outcome='correct_by_30'
                elif supported.empty:outcome='no_identified_candidate'
                elif acts.empty:outcome='all_supported_candidates_deferred'
                else:outcome='published_identity_incorrect'
                results.append(dict(session=sid,room=row['room'],cohort=row['cohort'],policy=name,person=k,
                        arrival=t,arrival_in_overlap=g['initial_overlap'][k],mono_missed=missed,outcome=outcome,
                        witnessed_mono=(supported.branch==0).any(),witnessed_aux=(supported.branch==1).any(),
                        possibly_in_candidates=not possible.empty,queries_supported=len(supported)))
    t=pd.DataFrame(results);t.to_csv(OUT/(stage+'_failure_pathways.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    cols=['cohort','policy','mono_missed','outcome']
    groups=t.groupby(cols)
    z=groups.size().rename('people').to_frame().join(groups[['witnessed_mono','witnessed_aux','possibly_in_candidates']].sum())
    z.to_csv(OUT/(stage+'_failure_pathway_summary.csv'))

def spatial_contrasts(stage):
    # Paired meeting bootstrap of the within-fixed-baseline discrimination difference.
    tab=pd.read_csv(OUT/(stage+'_shared_matched_panels.csv.gz'))
    rows=[]
    for co,u in tab.groupby('cohort'):
        for label,q in [('all',u),('primary',u[u.branch==0]),('auxiliary',u[u.branch==1])]:
            if q.empty:continue
            rng=np.random.default_rng(CONFIG['seed'])
            for mode,base in [('combined_score','acoustic_score'),('spatial_score','acoustic_score'),('context_both','context_voice')]:
                q=q.copy()
                q['weighted_diff']=q.pairs*(q[mode]-q[base])
                z=q.groupby('session')[['weighted_diff','pairs']].sum()
                n=len(z);b=rng.multinomial(n,np.full(n,1/n),size=5000)
                delta=(b@z.weighted_diff)/(b@z.pairs)
                rows.append(dict(cohort=co,branch=label,method=mode,comparison=base,meetings=n,positive_negative_pairs=z.pairs.sum(),
                       difference=z.weighted_diff.sum()/z.pairs.sum(),low=np.quantile(delta,.025),high=np.quantile(delta,.975)))
    pd.DataFrame(rows).to_csv(OUT/(stage+'_shared_paired_intervals.csv'),index=False)

def active_contrasts(stage):
    tab=pd.read_csv(OUT/(stage+'_equal_cost_metrics.csv.gz')).fillna(0)
    rows=[]
    for labels,v in tab.groupby(['cohort','base','stride','feature']):
        a=v[v.selection=='uncertain'].set_index('session').sort_index()
        b=v[v.selection=='fixed'].set_index('session').sort_index()
        assert a.index.equals(b.index) and np.allclose(a.exact_same_compute_s,b.exact_same_compute_s,atol=1e-12)
        n=len(a);rng=np.random.default_rng(CONFIG['seed']);w=rng.multinomial(n,np.full(n,1/n),size=5000)
        for metric in ['false_births','birth_correct','correct_activity','within30']:
            def counts(t):
                if metric=='false_births':return t.get('birth_duplicate',0)+t.get('birth_silence',0)
                return t[metric]
            h=a.audio_seconds.to_numpy()/3600
            delta=(counts(a)-counts(b)).to_numpy()
            rates=(w@delta)/(w@h)
            rows.append(dict(zip(['cohort','base','stride','feature'],labels))|dict(metric=metric,meetings=n,count_difference=delta.sum(),
                         per_hour=delta.sum()/h.sum(),low=np.quantile(rates,.025),high=np.quantile(rates,.975)))
    pd.DataFrame(rows).to_csv(OUT/(stage+'_equal_cost_intervals.csv'),index=False)

if __name__=='__main__':
    s=sys.argv[1];diagnose(s);spatial_contrasts(s);active_contrasts(s)
