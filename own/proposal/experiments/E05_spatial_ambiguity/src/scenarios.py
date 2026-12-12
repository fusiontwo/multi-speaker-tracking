"""Use official assigned meeting scenarios as retrospective evidence separately from tracked motion."""
import re
from study import *
dst=out(5);d=aligned();meta=pd.read_csv(out(1)/'source_meeting_metadata.csv').set_index('meeting_id')
d['scenario']=d.meeting_id.map(meta.scenario)
rows=[]
for tag in ['NaturalMeeting','WalkAndTalk','TalkNearWhiteboard','StandNearPlaza','LeaveAndJoin','FarLowTalker','LowTalkers','Crowded','ShortTurnsOverlap','TurnsNoOverlap','ReadText','WatchSlides']:
    g=d[d.scenario.str.contains('#'+tag+r'(?=[=,\s]|$)',regex=True,na=False)].copy()
    if len(g)==0:continue
    named=g.scenario.str.extract('#'+tag+r'=([^,\s]+)',expand=False)
    named_flag=[s in str(target).split('+') if pd.notna(target) else False for s,target in zip(g.source_speaker,named)]
    g['targeted']=named_flag
    for subtype,t in [('all in tagged meetings',g),('named participant',g[g.targeted]),('other participants in named scenario',g[named.notna()&~g.targeted])]:
        if not len(t):continue
        for m in MODELS:
            err=t[m+'_err'];sae,lo,hi=cluster(t,err,np.ones(len(t)));fix,_,_=cluster(t,err*t.duration,t.duration)
            der=100*sum(v.loc[~mapped(v,m),'duration'].sum() for _,v in t.groupby('meeting_id'))/t.duration.sum()
            rows.append(dict(scenario=tag,group=subtype,model=m,n=len(t),meetings=t.meeting_id.nunique(),speakers=len(t[['meeting_id','speaker']].drop_duplicates()),
                             seconds=t.duration.sum(),sae=sae,low=lo,high=hi,fixed_time=fix,der=der))
csv(pd.DataFrame(rows),dst/'official_scenario_results.csv')
