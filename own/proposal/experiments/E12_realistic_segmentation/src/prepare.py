from study import *
d=aligned();en=pd.read_csv(ROOT/'manifests/enrollment.csv'); inv=pd.read_csv(out(1)/'meeting_inventory.csv').set_index('meeting_id')
s=pd.read_csv(ROOT/'manifests/S/evaluation.csv').groupby('meeting_id').first()
target=out(12)
items=[]
for mid in sorted(d.meeting_id.unique()):
    cutoff=en[en.meeting_id==mid].end_time.max(); channels=[str(ROOT/'data'/x) for x in json.loads(s.loc[mid,'channels'])]
    items.append(dict(meeting_id=mid,start=cutoff,end=inv.loc[mid,'recording_seconds'],channels=channels))
dump(items,target/'recordings.json')
dump(dict(status='PARTIAL',expected_samples=len(items),processed_samples=len(items),failed_samples=0,verification_status='Full post-registration recording UEM, all known speakers and overlap scored',blocker='',next_action='Common VAD, ASR timestamps and acoustic/spatial reattribution'),target/'prepare_status.json')
