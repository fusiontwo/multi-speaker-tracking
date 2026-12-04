"""Reconcile official meeting durations, scenarios, named roles and device rosters against disk."""
from study import *
dst=out(1);inv=pd.read_csv(dst/'meeting_inventory.csv').set_index('meeting_id');rows=[];devices=[]
resolver=dst/'official_metadata_resolver.json'
if resolver.is_file():
    docs={(r['meeting'],r['kind']):Path(r['path']) for r in json.loads(resolver.read_text()) if r['path']}
    metas=[p for (m,k),p in docs.items() if k=='gt_meeting_metadata.json']
else:
    metas=sorted((ROOT/'data').glob('*/*/*/MTG/*/gt_meeting_metadata.json'));docs={}
for path in metas:
    m=json.loads(path.read_text());mid=path.parent.name;actual=inv.loc[mid]
    rows.append(dict(meeting_id=mid,split=actual['split'],version=actual.version,selected=int(actual.evaluation),official_recording_seconds=m.get('MeetingDurationSec'),
                     actual_recording_seconds=actual.recording_seconds,annotated_span_seconds=actual.annotated_span,scenario=m.get('Hashtags'),topic=m.get('Topic'),room=m.get('Room'),
                     meeting_type=m.get('MtgType'),official_roster_size=m.get('NumParticipants'),annotation_roster_size=actual.participants,
                     official_alias_count=len(m.get('ParticipantAliases') or [])))
    source=docs.get((mid,'devices.json'),path.with_name('devices.json'))
    if source.exists():
        for r in json.loads(source.read_text()):
            devices.append(dict(meeting_id=mid,device=r.get('device_name'),reported_channels=r.get('channels_num'),multi=r.get('is_mc'),close_talk=r.get('is_close_talk')))
g=pd.DataFrame(rows);assert not g.meeting_id.duplicated().any()
csv(g,dst/'source_meeting_metadata.csv');csv(pd.DataFrame(devices),dst/'source_devices.csv')
stats=[]
for name,t in [('all',g),('physical header present',g[g.actual_recording_seconds.notna()]),('selected A',g[g.selected>0]),('official eval release',g[g.split=='eval_set'])]:
    stats.append(dict(cohort=name,meetings=len(t),official_duration_n=t.official_recording_seconds.notna().sum(),official_recording_hours=t.official_recording_seconds.sum()/3600,
                      header_n=t.actual_recording_seconds.notna().sum(),header_hours=t.actual_recording_seconds.sum()/3600,rooms=t.room.nunique(),topics=t.topic.nunique(),
                      special_natural_meeting_tag=t.scenario.eq('#NaturalMeeting').sum(),max_official_header_seconds_abs=(t.actual_recording_seconds-t.official_recording_seconds).abs().max(),
                      official_roster_disagreements=int((t.official_roster_size!=t.annotation_roster_size).sum())))
csv(pd.DataFrame(stats),dst/'official_time_coverage.csv')
