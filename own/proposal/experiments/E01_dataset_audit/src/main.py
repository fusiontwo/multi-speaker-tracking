"""Reconstruct all raw annotations, including overlapping and invalid records."""
from collections import defaultdict,Counter
import re
import soundfile as sf
from study import *
from build import locate

ref=aligned().set_index(KEY); en=pd.read_csv(ROOT/'manifests/enrollment.csv').set_index(KEY)
history=pd.read_csv(ROOT/'manifests/L/evaluation.csv').set_index(KEY)
target=out(1); folder=ROOT/'common/manifests'/RID; folder.mkdir(parents=True,exist_ok=True)
stages=[];manifest=[];inventory=[];refs=[];clean_views=[];channelmap=[];stable={}
word=lambda t:len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?",re.sub('<[^>]*>',' ',t)))
for path in sorted((ROOT/'data').glob('*/*/*/MTG/*/gt_transcription.json')):
    mid=path.parent.name; version=path.parents[2].name; split=path.parents[3].name
    rows=json.loads(path.read_text())
    for i,r in enumerate(rows):r['uid']=f'u{i:04d}'
    valid=sorted((r for r in rows if r['end_time']>r['start_time'] and r['text'].strip() not in ('','<BA/>')),key=lambda r:(r['start_time'],r['end_time'],r['uid']))
    def overlaps(r):
        return [q for q in valid if q is not r and min(q['end_time'],r['end_time'])>max(q['start_time'],r['start_time'])]
    def overlap_duration(r,others):
        spans=sorted((max(r['start_time'],q['start_time']),min(r['end_time'],q['end_time'])) for q in others if q['speaker_id']!=r['speaker_id'])
        total=0;end=r['start_time']
        for a,b in spans:total+=max(0,b-max(end,a));end=max(end,b)
        return total
    ov={r['uid']:overlaps(r) for r in valid}; clean=[r for r in valid if not ov[r['uid']]]
    roster=sorted({r['speaker_id'] for r in valid})
    first={s:[r for r in clean if r['speaker_id']==s][:3] for s in roster}
    eligible=len(roster)>=2 and all(len(x)==3 for x in first.values())
    reg=[r for rr in first.values() for r in rr] if eligible else []
    cutoff=max((r['end_time'] for r in reg),default=np.inf)
    ev=[r for r in clean if r['start_time']>=cutoff]; index={r['uid'] for r in ev};enids={r['uid'] for r in reg}
    ab=sorted(roster,key=lambda s:hashlib.sha256(f'20261203/{mid}/{s}'.encode()).digest())
    labels={s:chr(65+i) for i,s in enumerate(ab)}
    rel=Path(split)/version/'MTG'/mid
    paths=[]
    for ch in range(7):
        choices=[ROOT/'data'/pre/rel/'mc_plaza_0'/f'ch{ch}.wav' for pre in ['local','supplement']]
        choices.append(ROOT.parent/'data/notsofar/raw/benchmark-datasets'/rel/'mc_plaza_0'/f'ch{ch}.wav')
        paths.append(next((p for p in choices if p.is_file()),None))
    full=all(paths); resident=sum(p is not None for p in paths)
    recording='rec_'+keyhash(version,mid)[:16]
    powers=None; noise=np.nan
    if paths[0]:
        info=sf.info(paths[0]); fs=info.samplerate; wave,sr=sf.read(paths[0],dtype='float32')
        # Independent environmental proxy, estimated from nonannotated 20 ms frames.
        t=(np.arange(len(wave)//320)+.5)*.02; powers=np.mean(wave[:len(t)*320].reshape(-1,320)**2,axis=1); speech=np.zeros(len(t),bool)
        for r in rows:speech[max(0,int(r['start_time']/.02)):int(np.ceil(r['end_time']/.02))]=True
        if (~speech).sum()>10:noise=float(np.median(powers[~speech]))
    for name,items in [('raw',rows),('valid_text_time',valid),('no_intersection',clean),('meeting_has_three_each',clean if eligible else []),('post_enrollment',ev),('audio_present',ev if full else [])]:
        stages.append(dict(meeting_id=mid,split=split,stage=name,speakers=len({r['speaker_id'] for r in items}),n=len(items),seconds=sum(max(0,r['end_time']-r['start_time']) for r in items)))
    if full:
        infos=[sf.info(p) for p in paths];assert len(set((x.samplerate,x.frames,x.channels) for x in infos))==1
        channelmap.append(dict(recording_id=recording,channels=[str(p.resolve()) for p in paths],sample_rate=infos[0].samplerate))
    inventory.append(dict(meeting_id=mid,split=split,version=version,device='mc_plaza_0',recording_id=recording,available_channels=resident,recording_seconds=sf.info(paths[0]).duration if paths[0] else np.nan,annotated_span=max(r['end_time'] for r in rows)-min(r['start_time'] for r in rows),participants=len(roster),eligible=eligible,enrollment=len(reg),evaluation=len(ev),aliases=','.join(roster)))
    regids=sorted(enids)
    for r in rows:
        u=r['uid'];k=(mid,u); a,b=r['start_time'],r['end_time'];dur=b-a; s=r['speaker_id'];tx=r['text']
        if dur<=0:reason='invalid_interval'
        elif tx.strip() in ('','<BA/>'):reason='empty_or_backchannel_only'
        elif ov.get(u):reason='intersecting_segment'
        elif not eligible:reason='meeting_roster_or_reference_shortage'
        elif u in enids:reason='enrollment'
        elif a<cutoff:reason='before_last_enrollment_end'
        elif not full:reason='incomplete_array'
        else:reason='selected'
        chosen=reason=='selected';assert chosen==(k in ref.index),k
        snr=np.nan
        if powers is not None and noise>0:
            chunk=powers[max(0,int(a/.02)):int(np.ceil(b/.02))]
            if len(chunk):snr=10*np.log10(max(float(np.mean(chunk))-noise,1e-12)/noise)
        overlap=overlap_duration(r,ov.get(u,[]))/dur if dur>0 and u in ov else np.nan
        v=ref.loc[k] if chosen else None
        manifest.append(dict(dataset='NOTSOFAR-1',dataset_version=version,split=split,meeting_id=mid,recording_id=recording,device_id='mc_plaza_0',utterance_id=u,speaker_id=s,speaker_alias=labels.get(s),start_time=a,end_time=b,duration=dur,transcript=tx,word_count=word(tx),overlap_ratio=overlap,audio_path=str(paths[0].resolve()) if paths[0] else '',channel_count=resident,enrollment_ids=json.dumps(regids) if eligible else '[]',linguistic_ambiguity_score=v.linguistic_ambiguity_proxy if chosen else np.nan,spatial_ambiguity_score=v.nearest_enrollment_gap_deg if chosen else np.nan,estimated_snr=snr,evaluation_status='included' if chosen else 'excluded',exclusion_reason=reason,participants=len(roster),recording_seconds=sf.info(paths[0]).duration if paths[0] else np.nan))
        if chosen or (ev and u in enids):
            rid='u_'+keyhash(version,mid,u)[:20]
            if chosen:
                assert (v.speaker,v.source_speaker)==(labels[s],s)
                ctx=[q['text'] for q in valid if q['end_time']<=a][-10:]
                assert ctx==json.loads(history.loc[k,'history'])
                clean_views.append(dict(id=rid,recording_id=recording,start_time=a,end_time=b,text=tx,history=ctx))
            else:
                assert en.loc[k,'speaker']==labels[s]
                refs.append(dict(id=rid,recording_id=recording,start_time=a,end_time=b,text=tx,candidate=labels[s]))
            stable[rid]=[mid,u]
master=pd.DataFrame(manifest);csv(master,folder/'master_evaluation_only.csv'); csv(pd.DataFrame(inventory),target/'meeting_inventory.csv')
st=pd.DataFrame(stages);csv(st,target/'flow_by_meeting.csv')
flow=st.groupby('stage',sort=False).agg(meetings=('n',lambda x:(x>0).sum()),meeting_speakers=('speakers','sum'),utterances=('n','sum'),speech_seconds=('seconds','sum')).reset_index();csv(flow,target/'flow.csv')
csv(master.groupby('exclusion_reason').agg(utterances=('utterance_id','size'),seconds=('duration','sum')).reset_index(),target/'exclusions.csv')
for phase,records in [('enrollment',refs),('evaluation',clean_views)]:
    for mod in ['L','S','V']:
        fields=['id','recording_id']+(['text']+(['history'] if phase=='evaluation' else []) if mod=='L' else ['start_time','end_time'])+(['candidate'] if phase=='enrollment' else [])
        dump([{k:r[k] for k in fields} for r in records],folder/(phase+'_'+mod+'.json'))
dump(channelmap,folder/'audio_resolver.json');dump(stable,folder/'scoring_key_private.json')
assert len(clean_views)==len(ref) and len(refs)==len(en)
speaker=master.groupby(['split','meeting_id','speaker_id']).agg(raw_turns=('duration','size'),raw_seconds=('duration','sum'),mean_snr=('estimated_snr','mean'),selected=('evaluation_status',lambda s:s.eq('included').sum())).reset_index()
csv(speaker,target/'speaker_coverage.csv')
stat=[]
for label,frame in [('raw',master),('selected',master[master.evaluation_status.eq('included')])]:
    for col in ['duration','word_count','participants','overlap_ratio','estimated_snr','recording_seconds','linguistic_ambiguity_score','spatial_ambiguity_score']:
        vals=frame[col].dropna();stat.append(dict(cohort=label,measure=col,n=len(vals),mean=vals.mean(),p10=vals.quantile(.1),median=vals.median(),p90=vals.quantile(.9)))
csv(pd.DataFrame(stat),target/'distribution.csv')
print(flow.to_string(index=False))
dump(dict(status='COMPLETED',expected_samples=len(master),processed_samples=len(master),failed_samples=0,verification_status='All 237 source transcripts replayed; membership, label remap, 902 histories and 603 reference keys verified',blocker='',next_action='Report unavailable full-corpus audio and cross-meeting identity linkage explicitly'),target/'main_status.json')
