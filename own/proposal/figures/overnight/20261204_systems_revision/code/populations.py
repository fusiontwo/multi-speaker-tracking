from shared import *
import pandas as pd,numpy as np
from conditions import durbin,gapbin
def run():
    a=pd.read_csv(DATA/'condition_targets.csv');ext=pd.read_csv(src(8)/'scored_cross.csv')
    reg=pd.read_csv(ROOT/'manifests/enrollment.csv');rows=[]
    def put(name,g):
        rows.append(dict(population=name,n=len(g),meetings=g.meeting_id.nunique(),meeting_target_speakers=len(g[['meeting_id','speaker']].drop_duplicates()),unique_source_aliases=g.source_speaker.nunique() if 'source_speaker' in g else np.nan,target_seconds=g.duration.sum(),registered_count_policy='3 historical per participant' if name.startswith('NOTSOFAR') else 'corpus-specific archived protocol'))
    for name,d in [('NOTSOFAR A',a),('NOTSOFAR B',a[a.split=='eval_set']),('NOTSOFAR development',a[a.split=='dev_set']),('NOTSOFAR training',a[a.split=='train_set'])]:put(name,d)
    for corpus,g in ext.groupby('dataset'):put(corpus+' voice',g);put(corpus+' full array',g[g.sp_available])
    pd.DataFrame(rows).to_csv(RES/'protocol_counts.csv',index=False)
    b=a[a.split=='eval_set'].copy();b['dur']=durbin(b.duration);b['gap']=gapbin(b.nearest_enrollment_gap_deg)
    desc=[]
    for (d,gap),g in b.groupby(['dur','gap'],observed=True):
        desc.append(dict(duration=d,gap=gap,n=len(g),meetings=g.meeting_id.nunique(),speaker_instances=len(g[['meeting_id','speaker']].drop_duplicates()),rooms=g.room.nunique(),seconds=g.duration.sum()))
    pd.DataFrame(desc).to_csv(RES/'condition_grid_denominators.csv',index=False)
    c=reg.groupby('split').source_speaker.apply(set)
    rr=readj(src(14)/'endpoint_config.json')
    writej(RES/'split_receipt.json',dict(A_meetings=a.meeting_id.nunique(),eval_meetings=b.meeting_id.nunique(),speaker_alias_overlap={f'{l} and {h}':sorted(c[l]&c[h]) for l in c.index for h in c.index if l<h},rooms=b.room.nunique(),dev_meetings=rr['development_meetings'],eval_is_part_of_A=True))
if __name__=='__main__':run()
