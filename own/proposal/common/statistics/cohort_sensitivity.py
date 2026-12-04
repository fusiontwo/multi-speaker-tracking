"""Re-evaluate meeting-bootstrap conclusions under shared rooms and annotated speaker rosters."""
from study import KEY, aligned, bounds, csv, draws, keyhash, out, ratio
import numpy as np
import pandas as pd

d=aligned()
inventory=pd.read_csv(out(1)/'meeting_inventory.csv').set_index('meeting_id')
rooms=pd.read_csv(out(1)/'source_meeting_metadata.csv').set_index('meeting_id').room
panels={'A':d,'B':d[d.split.eq('eval_set')]}
transfer_file=out(11)/'external_policy_predictions.csv'
if transfer_file.exists():
    transfer=pd.read_csv(transfer_file)
    panels['C-new']=transfer.query("dataset=='NOTSOFAR C' and policy=='SV uniform'").copy()
rows=[];groups=[];overlap=[]
def memberships(meetings):
    rosters={m:frozenset(inventory.loc[m,'aliases'].split(',')) for m in meetings}
    open_groups=set(meetings);components={}
    while open_groups:
        component={min(open_groups)}
        while True:
            aliases=set().union(*(rosters[m] for m in component))
            expanded={m for m in open_groups if aliases & rosters[m]}
            if expanded==component:
                break
            component=expanded
        for m in component:
            components[m]=keyhash(sorted(component))[:12]
        open_groups-=component
    return pd.DataFrame([dict(meeting_id=m,meeting=m,room=rooms[m],roster=keyhash(sorted(rosters[m]))[:12],
                              alias_component=components[m]) for m in sorted(meetings)])

def estimate(population, metric, frame, numerator, denominator, second_num=None, second_den=None):
    values=frame[['meeting_id']].copy()
    for key,array in [('a',numerator),('n',denominator),('b',second_num),('m',second_den)]:
        if array is not None:
            values[key]=np.asarray(array,float)
    units=memberships(set(frame.meeting_id))
    values=values.merge(units,on='meeting_id',validate='many_to_one')
    for group in ['meeting','room','roster','alias_component']:
        sums=values.groupby(group)[['a','n']+(['b','m'] if second_num is not None else [])].sum()
        def contrast(w):
            estimate=ratio(sums.a,sums.n,w)
            if second_num is not None:
                estimate-=ratio(sums.b,sums.m,w)
            return estimate
        k=len(sums)
        point=contrast(np.ones((1,k)))[0]
        ci=bounds(contrast(draws(sums.index))) if k>=3 else (np.nan,np.nan)
        loo=contrast(1.-np.eye(k)) if k>1 else np.array([np.nan])
        valid=loo[np.isfinite(loo)]
        rows.append(dict(population=population,metric=metric,cluster=group,n=len(values),clusters=k,point=point,
                         low=ci[0],high=ci[1],smallest_omit_one=valid.min() if len(valid) else np.nan,
                         largest_omit_one=valid.max() if len(valid) else np.nan,valid_omissions=len(valid)))

for population,frame in panels.items():
    ids=set(frame.meeting_id);membership=memberships(ids)
    groups.append(membership.assign(population=population))
    if population=='C-new':
        before=memberships(set(panels['B'].meeting_id))
        aliases=set().union(*(set(inventory.loc[m,'aliases'].split(',')) for m in panels['B'].meeting_id.unique()))
        joint=set(zip(before.room,before.roster))
        for label,mask in [('same room',membership.room.isin(before.room)),('identical roster',membership.roster.isin(before.roster)),
                           ('same room and identical roster together',pd.Series([key in joint for key in zip(membership.room,membership.roster)],index=membership.index)),
                           ('at least one shared alias',membership.meeting_id.map(lambda m:bool(aliases & set(inventory.loc[m,'aliases'].split(',')))))]:
            f=frame[frame.meeting_id.isin(membership.loc[mask,'meeting_id'])]
            overlap.append(dict(comparison='C-new vs B',criterion=label,meetings=f.meeting_id.nunique(),targets=len(f),
                                population_meetings=len(membership),population_targets=len(frame)))
        gain=frame.acoustic.ne(frame.speaker).astype(int)-frame.prediction.ne(frame.speaker).astype(int)
        estimate(population,'uniform SV error reduction vs acoustic',frame,gain,np.ones(len(frame)))
        continue
    short=frame.duration.le(.75)
    estimate(population,'acoustic short minus longer SAE',frame,short & frame.Acoustic_err,short,~short & frame.Acoustic_err,~short)
    estimate(population,'spatial recovery by acoustic',frame,frame.Spatial_err & ~frame.Acoustic_err,frame.Spatial_err)
    estimate(population,'acoustic recovery by spatial',frame,frame.Acoustic_err & ~frame.Spatial_err,frame.Acoustic_err)
    if population=='B' and (out(11)/'policy_predictions.csv').exists():
        p=pd.read_csv(out(11)/'policy_predictions.csv').pivot(index=KEY,columns='policy',values='prediction')
        gold=frame.set_index(KEY).reindex(p.index).speaker
        for base,alt in [('Acoustic','SV uniform'),('Acoustic','SV adaptive weight'),('SV uniform','SV + Astra uniform')]:
            delta=p[base].ne(gold).astype(int)-p[alt].ne(gold).astype(int)
            estimate('B',alt+' error reduction vs '+base,p.reset_index(),delta,np.ones(len(p)))
csv(pd.concat(groups),out(1)/'scoring_cluster_membership.csv')
csv(pd.DataFrame(overlap),out(1)/'C_new_overlap_with_B.csv')
csv(pd.DataFrame(rows),out(7)/'cluster_sensitivity.csv')
build=set(d[d.split.ne('eval_set')].meeting_id)
def identities(meetings):
    return set().union(*(set(inventory.loc[m,'aliases'].split(',')) for m in meetings))
development=[]
for label in ('B','C-new'):
    if label not in panels:
        continue
    meetings=set(panels[label].meeting_id)
    development.append(dict(population=label,meetings=len(meetings),development_meetings=len(build),
                            eval_aliases=len(identities(meetings)),development_aliases=len(identities(build)),
                            overlapping_aliases=len(identities(meetings)&identities(build)),
                            eval_rooms=rooms.loc[list(meetings)].nunique(),development_rooms=rooms.loc[list(build)].nunique(),
                            overlapping_rooms=len(set(rooms.loc[list(meetings)])&set(rooms.loc[list(build)]))))
csv(pd.DataFrame(development),out(1)/'policy_development_overlap.csv')
