"""Speaker count sensitivity with real enrollment coverage and candidate similarities."""
from study import *
dst=out(9);d=aligned();e=pd.read_csv(out(6)/'enrollment_similarity.csv')
bf=pd.read_csv(out(4)/'blind_scores.csv')
g=d.merge(e,on=['meeting_id','speaker'],validate='many_to_one').merge(bf[KEY+['entropy']],on=KEY,validate='one_to_one')
inventory=pd.read_csv(out(1)/'meeting_inventory.csv')
rows=[]
for lo,hi in [(2,2),(3,4),(5,6),(7,8),(9,10),(11,100)]:
    pop=inventory[inventory.participants.between(lo,hi)];t=g[g.num_speakers.between(lo,hi)]
    r=dict(roster=f'{lo}–{hi}',population_meetings=len(pop),registration_eligible=int(pop.eligible.sum()),meetings_with_targets=int(pop.evaluation.gt(0).sum()),controlled_targets=len(t))
    for col in ['nearest_other_centroid','within_reference_dispersion','nearest_enrollment_gap_deg','entropy']:
        val=t[col].dropna();r[col+'_median']=val.median() if len(val) else None
    rows.append(r)
csv(pd.DataFrame(rows),dst/'roster_profile_diagnostics.csv')
