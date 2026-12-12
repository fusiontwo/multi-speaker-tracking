"""Preserve corpus-specific counts, mask availability, and population denominators."""
from study import *
from oracle_metrics import score_meeting
from whisper_like import EnglishTextNormalizer
dst=out(9);flows=pd.read_csv(out(8)/'coverage.csv');sample=pd.read_csv(out(8)/'scored_cross.csv',keep_default_na=False)
raw=sample.merge(flows[['dataset','meeting_id','recording_span','channels']],on=['dataset','meeting_id'],validate='many_to_one')
norm=EnglishTextNormalizer()
rows=[];coverage=[]
for dataset,fg in flows.groupby('dataset'):
    for lo,hi in [(2,2),(3,4),(5,6),(7,8),(9,10),(11,100)]:
        f=fg[fg.roster.between(lo,hi)]
        coverage.append(dict(dataset=dataset,roster=f'{lo}–{hi}',source_meetings=len(f),meetings_with_targets=f.eligible.gt(0).sum(),
                             sampled_meetings=f.sampled.gt(0).sum(),raw_segments=f.raw.sum(),clean=f.clean.sum(),post_enrollment=f.eligible.sum(),sampled=f.sampled.sum()))
for dataset,g in raw.groupby('dataset'):
    for m in ['Qwen','Spatial','Acoustic']:
        if m=='Qwen':g0=g[g.Qwen_status.ne('')]
        elif m=='Spatial':g0=g[g.sp_available]
        else:g0=g
        tests=[('roster',f'{l}–{h}',g0.num_speakers.between(l,h)) for l,h in [(2,2),(3,4),(5,6),(7,8),(9,10),(11,100)]]
        tests += [('recording minutes',label,(g0.recording_span/60>l)&(g0.recording_span/60<=h)) for l,h,label in [(0,5,'≤5'),(5,15,'5–15'),(15,30,'15–30'),(30,60,'30–60'),(60,np.inf,'>60')]]
        for variable,bin_label,selected in tests:
            t=g0[selected];r=dict(dataset=dataset,model=m,variable=variable,bin=bin_label,n=len(t),meetings=t.meeting_id.nunique(),seconds=t.duration.sum())
            if len(t):
                ok=t.Qwen_status.eq('ok') if m=='Qwen' else t.status.eq('ok')
                err=~ok|t[m].ne(t.speaker);rate,lo,hi=cluster(t,err,np.ones(len(t)))
                z=t.assign(H_ok=ok,H_inference_status=np.where(ok,'ok','error'),H_predicted_speaker=t[m],words=t.text.map(norm))
                stat=[score_meeting(group,'H') for _,group in z.groupby('meeting_id')]
                complete=len(t)==len(g[g.meeting_id.isin(t.meeting_id)])
                der=100*sum(v['der_seconds'] for v in stat)/t.duration.sum()
                words=sum(v['reference_words'] for v in stat)
                cp=100*sum(v['edits'] for v in stat)/words if words else np.nan
                r.update(sae=rate,low=lo if r['meetings']>1 else np.nan,high=hi if r['meetings']>1 else np.nan,
                         complete_sampled_meetings=complete,der=der if complete else np.nan,cpwer=cp if complete else np.nan,
                         subset_refit_der=der,subset_refit_reassigned_reference_cpwer=cp,
                         fixed_id_time_error=100*t.loc[err,'duration'].sum()/t.duration.sum(),
                         chance_sae=100*(1-1/t.num_speakers).mean(),median_target_angle=pd.to_numeric(t.target_gap,errors='coerce').dropna().median() if pd.to_numeric(t.target_gap,errors='coerce').notna().any() else np.nan)
            rows.append(r)
csv(pd.DataFrame(rows),dst/'external_duration_and_roster.csv');csv(pd.DataFrame(coverage),dst/'external_enrollment_coverage.csv')
