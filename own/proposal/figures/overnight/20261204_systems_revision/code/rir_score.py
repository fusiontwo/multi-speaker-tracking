from shared import *
from statistics_revision import fold
import pandas as pd,numpy as np
def run():
    x=pd.concat([pd.read_csv(p) for p in sorted((RES/'rir_joint').glob('*.csv'))],ignore_index=True)
    assert len(x)==6*1456 and not x.duplicated(['pair','person','rt60','distance_m','swapped','gap','duration','crop_start']).any()
    old=pd.read_csv(src(5)/'measured_rir_decisions.csv').rename(columns={'rt60_label_s':'rt60','separation':'gap'})
    matched=x[(x.duration==2)&(x.gap>0)].merge(old,on=['pair','person','gap','distance_m','swapped','rt60'],validate='one_to_one')
    assert len(matched)==576 and (matched.spatial==matched.predicted).all() and (matched.doa==matched.estimated_deg).all()
    v=x.voice.eq(x.person);s=x.spatial.eq(x.person);x=x.assign(v_wrong=~v,s_wrong=~s,v_only=v&~s,s_only=~v&s,both=v&s,neither=~v&~s,delta=v.astype(int)-s.astype(int))
    rows=[]
    for grouping in [['duration','gap','swapped'],['duration','gap','swapped','rt60','distance_m']]:
        for keys,g in x.groupby(grouping):
            r=dict(zip(grouping,keys));r.update(scope='pooled physical settings' if len(grouping)==3 else 'per physical setting',decisions=len(g),pairs=g.pair.nunique(),source_clips=g.recording.nunique())
            # Every speaker is one source clip. Average its positions and fixed RIR conditions before resampling pairs.
            units=g.groupby(['pair','recording'],as_index=False)[['v_wrong','s_wrong','v_only','s_only','both','neither','delta']].mean().rename(columns={'pair':'meeting_id'})
            for m in ['v_wrong','s_wrong','v_only','s_only','both','neither','delta']:
                r[m],r[m+'_lo'],r[m+'_hi']=fold(units,units[m],1)
            rows.append(r)
    pd.DataFrame(rows).to_csv(RES/'rir_joint_rates.csv',index=False)
if __name__=='__main__':run()
