"""Construct three-example causal text views also for previously excluded overlapping speech."""
from study import *
dst=out(1);master=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv',keep_default_na=False)
pack=[]
for mid,g in master.groupby('meeting_id'):
    en=g[g.exclusion_reason.eq('enrollment')].sort_values(['start_time','end_time','utterance_id'])
    if not len(en) or not en.groupby('speaker_alias').size().eq(3).all():continue
    profile={s:list(rows.transcript) for s,rows in en.groupby('speaker_alias')}
    valid=g[(g.duration>0)&(~g.transcript.str.strip().isin(['','<BA/>']))].sort_values(['start_time','end_time','utterance_id'])
    for r in valid[(valid.start_time>=en.end_time.max())&valid.evaluation_status.ne('included')].itertuples():
        past=list(valid.loc[valid.end_time.le(r.start_time),'transcript'].iloc[-10:])
        pack.append(dict(meeting_id=mid,utterance_id=r.utterance_id,profile=profile,history=past,text=r.transcript))
dump(pack,ROOT/'common/manifests'/RID/'coverage_text_blind.json')
print('additional causal text targets',len(pack))
