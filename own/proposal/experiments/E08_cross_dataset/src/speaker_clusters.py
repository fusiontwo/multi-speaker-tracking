"""Sensitivity of the ECAPA short-turn association to recurring speakers across meetings."""
from xml.etree import ElementTree as ET
from study import *

dst=out(8)
xml=ROOT.parents[1]/'ami-test-data/amicorpus/ami_public_manual_1.6.2/corpusResources/meetings.xml'
ami={m.get('observation'):{s.get('global_name') for s in m.findall('speaker') if s.get('global_name')} for m in ET.parse(xml).iter('meeting')}
d=pd.read_csv(dst/'scored_cross.csv',keep_default_na=False)
# The enrollment manifest includes every registered participant, including those
# who never happened to be selected as a target in the 32-window limit.
ref=pd.read_csv(dst/'private_reference.csv',keep_default_na=False)
rows=[];maps=[]
for dataset,g in d.groupby('dataset'):
    names={m:(ami[m] if dataset=='AMI' else set(ref[ref.meeting_id.eq(m)].source_alias)) for m in g.meeting_id.unique()}
    assert all(vals for vals in names.values())
    components=[];remain=set(names)
    while remain:
        chunk={min(remain)}
        while True:
            persons=set.union(*(names[k] for k in chunk))
            expanded={m for m in remain if persons & names[m]}
            if chunk==expanded:break
            chunk=expanded
        components.append(sorted(chunk));remain-=chunk
    which={m:keyhash(dataset,group)[:12] for group in components for m in group}
    rosters={m:keyhash(dataset,sorted(v))[:12] for m,v in names.items()}
    for m in names:maps.append(dict(dataset=dataset,meeting_id=m,connected_speaker_component=which[m],identical_roster_group=rosters[m],roster_count=len(names[m])))
    methods={'meeting':g.meeting_id,'same complete roster':g.meeting_id.map(rosters),'any transitive shared person':g.meeting_id.map(which)}
    if dataset=='AMI':methods['scenario meeting series']=g.meeting_id.str[:-1]
    for label,group in methods.items():
        short=g.duration.le(.75);err=g.Acoustic.ne(g.speaker)|g.status.ne('ok')
        ag=pd.DataFrame(dict(cluster=group,s=short&err,ns=short,l=~short&err,nl=~short)).groupby('cluster').sum()
        w=draws(ag.index);lo,hi=bounds(ratio(ag.s,ag.ns,w)-ratio(ag.l,ag.nl,w)) if len(ag)>1 else (np.nan,np.nan)
        rows.append(dict(dataset=dataset,cluster_unit=label,n=len(g),clusters=len(ag),meetings=g.meeting_id.nunique(),speakers=len(set.union(*names.values())),
                         short_minus_long_pp=100*(ag.s.sum()/ag.ns.sum()-ag.l.sum()/ag.nl.sum()),low=lo,high=hi,largest_cluster_fraction=(ag.ns+ag.nl).max()/len(g)))
csv(pd.DataFrame(rows),dst/'short_speaker_cluster_sensitivity.csv');csv(pd.DataFrame(maps),dst/'speaker_group_membership.csv')
