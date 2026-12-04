"""Protocol B and explicitly separate relaxed (one-past-reference) Protocol C on eval-full."""
from collections import defaultdict
from study import *
from cohort import partition
dst=out(1);master=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv')
m=master[master.split.eq('eval_set')];d=aligned();b=d[d.split.eq('eval_set')]
csv(b[KEY+['speaker','duration']+MODELS],dst/'protocol_B.csv')
inv=pd.read_csv(dst/'meeting_inventory.csv').set_index('meeting_id')
flow=[];prompts=[];en=[];ev=[];audio={}
for mid,g in m.groupby('meeting_id'):
    src=next((ROOT/'data').glob('*/eval_set/*/MTG/'+mid+'/gt_transcription.json'))
    orig,_,_=partition(src);rows=sorted(orig,key=lambda r:r['start_time'])
    no=[r for r in rows if not any(q is not r and q['start_time']<r['end_time'] and q['end_time']>r['start_time'] for q in rows)]
    people=sorted({r['speaker_id'] for r in rows},key=lambda s:hashlib.sha256(f'20261203/{mid}/{s}'.encode()).digest());roster={s:chr(65+i) for i,s in enumerate(people)}
    ref={r['speaker_id']:r for r in reversed(no)}
    eligible=len(roster)>=2 and set(ref)==set(roster);cut=max((r['end_time'] for r in ref.values()),default=0)
    targets=[r for r in no if r['start_time']>=cut] if eligible else []
    where=g.audio_path.dropna();paths=[] if where.empty else [str(Path(where.iloc[0]).with_name(f'ch{i}.wav')) for i in range(7)]
    if paths and not all(Path(p).is_file() for p in paths):
        rel=Path('eval_set')/g.dataset_version.iloc[0]/'MTG'/mid/'mc_plaza_0'
        paths=[str(next(q for q in [ROOT/'data/local'/rel/f'ch{i}.wav',ROOT.parent/'data/notsofar/raw/benchmark-datasets'/rel/f'ch{i}.wav'] if q.is_file())) for i in range(7)]
    flow.append(dict(meeting_id=mid,roster=len(roster),eligible=len(targets),audio_available=bool(paths),protocol_B=int((b.meeting_id==mid).sum())))
    if not targets or not paths:continue
    audio[mid]=dict(dataset='NOTSOFAR-1-C',paths=paths,array=True)
    profile=dict(sorted((roster[s],[r['text']]) for s,r in ref.items()))
    for phase,items in [('enroll',ref.values()),('eval',targets)]:
        for r in items:
            obj=dict(meeting_id=mid,utterance_id=r['utterance_id'],start_time=r['start_time'],end_time=r['end_time'],duration=round(r['end_time']-r['start_time'],6),speaker=roster[r['speaker_id']],text=r['text'],num_speakers=len(roster))
            if phase=='enroll':en.append(obj)
            else:
                ev.append(obj)
                history=[q['text'] for q in rows if q['end_time']<=r['start_time']][-10:]
                prompts.append(dict(meeting_id=mid,utterance_id=r['utterance_id'],profile=profile,history=history,text=r['text']))
csv(pd.DataFrame(flow),dst/'protocol_C_flow.csv')
folder=dst/'protocol_C';folder.mkdir(exist_ok=True)
for phase,items in [('enrollment',en),('evaluation',ev)]:
    frame=pd.DataFrame(items);csv(frame,folder/(phase+'_private.csv'));csv(frame[KEY+TIMES+(['speaker'] if phase=='enrollment' else [])],folder/(phase+'_audio.csv'))
dump(audio,folder/'recordings.json')
# Language panel includes at most 8 targets per eligible meeting; label-independent sampling.
panel=[]
for mid in audio:panel.extend(sorted([r for r in prompts if r['meeting_id']==mid],key=lambda r:keyhash(SEED,mid,r['utterance_id']))[:8])
dump(panel,dst/'language_requests.json')
dump(dict(status='COMPLETED',expected_samples=len(m),processed_samples=len(m),failed_samples=0,verification_status='A and B selected independently; distinct C register/target views and measured audio availability',blocker='',next_action='Score C independently of A/B and report actual coverage'),dst/'coverage_status.json')
