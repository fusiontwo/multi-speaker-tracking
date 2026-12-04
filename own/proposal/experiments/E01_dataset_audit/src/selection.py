"""Quantify selection bias by meeting-speaker, and isolate coverage from reference dose."""
from study import *

dst = out(1)
master = pd.read_csv(ROOT / 'common/manifests' / RID / 'master_evaluation_only.csv')
inventory = pd.read_csv(dst / 'meeting_inventory.csv')
speakers = pd.read_csv(dst / 'speaker_coverage.csv')
selected = master[master.evaluation_status.eq('included')]
summary = []
for phase, frame in [('all transcribed', inventory), ('resident array', inventory[inventory.available_channels.eq(7)]),
                     ('controlled A', inventory[inventory.evaluation.gt(0)])]:
    keys = set(frame.meeting_id)
    turns = master[master.meeting_id.isin(keys)]
    summary.append(dict(phase=phase, meetings=len(frame), available_recordings=frame.recording_seconds.notna().sum(),
                        recording_hours=frame.recording_seconds.sum()/3600,
                        annotated_span_hours=frame.annotated_span.sum()/3600,
                        raw_aliases=turns.speaker_id.nunique(), roster_instances=frame.participants.sum(),
                        selected_aliases=selected[selected.meeting_id.isin(keys)].speaker_id.nunique(),
                        selected_seconds=selected[selected.meeting_id.isin(keys)].duration.sum()))
csv(pd.DataFrame(summary),dst/'recording_coverage.csv')
panels=[]
for population, frame in [('all annotated',speakers),('meetings entering A',speakers[speakers.meeting_id.isin(selected.meeting_id)])]:
    for field in ['raw_turns','raw_seconds','mean_snr']:
        eligible=frame.dropna(subset=[field]).copy()
        eligible['quartile']=pd.qcut(eligible[field],4,labels=False,duplicates='drop')
        for quartile, group in eligible.groupby('quartile'):
            kept=group.selected.gt(0)
            rr,lo,hi=cluster(group,kept,np.ones(len(group)))
            panels.append(dict(population=population,measure=field,quartile=int(quartile)+1,
                               minimum=group[field].min(),maximum=group[field].max(),instances=len(group),
                               meetings=group.meeting_id.nunique(),retained=kept.sum(),retained_pct=rr,low=lo,high=hi,
                               raw_turns=group.raw_turns.sum(),selected_turns=group.selected.sum()))
csv(pd.DataFrame(panels),dst/'speaker_selection_quartiles.csv')
b=pd.read_csv(dst/'protocol_B.csv').set_index(KEY)
c=pd.read_csv(out(8)/'scored_C.csv').set_index(KEY)
assert b.index.isin(c.index).all() and b.speaker.eq(c.loc[b.index,'speaker']).all()
result=[]
for population,g in [('all C',c),('B keys',c.loc[b.index]),('additional C keys',c[~c.index.isin(b.index)])]:
    for model in ['Spatial','Acoustic','Qwen']:
        group=g[g[model].notna()] if model=='Qwen' else g
        if group.empty:continue
        err=group[model].ne(group.speaker)
        rr,lo,hi=cluster(group.reset_index(),err,np.ones(len(group)))
        item=dict(population=population,model=model,n=len(group),meetings=group.reset_index().meeting_id.nunique(),errors=int(err.sum()),sae=rr,low=lo,high=hi)
        if population=='B keys':
            base=b.loc[group.index,model].ne(group.speaker)
            diff,dl,dh=cluster(group.reset_index(),err.astype(int)-base.astype(int),np.ones(len(group)))
            item.update(B_sae=100*base.mean(),delta_C_minus_B=diff,delta_low=dl,delta_high=dh)
        result.append(item)
csv(pd.DataFrame(result),dst/'protocol_C_vs_B.csv')
