from collections import defaultdict
import re,zipfile,xml.etree.ElementTree as ET
from study import *
import soundfile as sf
project=ROOT.parents[1];ami=project/'ami-test-data/amicorpus';annotations=ami/'ami_public_manual_1.6.2'
icsi=project/'ICSI';dst=out(8);manifest=[];flow=[];audio={};prompts=[];reserve=[]
def cohort(dataset,mid,rows,paths,channels_verified):
    # Identity remap is deterministic and meeting-local. No path or real identity is passed to the LLM.
    items=sorted([r for r in rows if r['b']>r['a'] and r['text'].strip()],key=lambda r:(r['a'],r['b'],r['id']))
    people=sorted({r['who'] for r in items},key=lambda s:keyhash(SEED,mid,s))
    if not people:return
    code={s:chr(65+i) for i,s in enumerate(people)}
    # Sweep for symmetric strict interval intersections, including nested/same-speaker intervals.
    clean=[];prior=-np.inf
    for i,r in enumerate(items):
        nxt=items[i+1]['a'] if i+1<len(items) else np.inf
        if prior<=r['a'] and nxt>=r['b']:clean.append(r)
        prior=max(prior,r['b'])
    groups={s:[r for r in clean if r['who']==s][:3] for s in people}
    ok=len(people)>=2 and all(len(x)==3 for x in groups.values())
    reg=[r for rr in groups.values() for r in rr] if ok else []
    cutoff=max((r['b'] for r in reg),default=np.inf)
    eligible=[r for r in clean if r['a']>=cutoff]
    selected=eligible if channels_verified else sorted(eligible,key=lambda r:keyhash(SEED,mid,r['id']))[:32]
    selected=sorted(selected,key=lambda r:r['a'])
    flow.append(dict(dataset=dataset,meeting_id=mid,raw=len(rows),valid=len(items),roster=len(people),clean=len(clean),enrollment=len(reg),eligible=len(eligible),sampled=len(selected) if paths else 0,channels=len(paths),recording_span=max(r['b'] for r in items),geometry='nominal AMI Array1 circle' if channels_verified else 'single distant channel used'))
    if not selected or not paths:return
    selected_ids={r['id'] for r in selected}
    for r in clean:
        if r['id'] not in selected_ids:
            reserve.append(dict(dataset=dataset,meeting_id=mid,utterance_id=r['id'],speaker=code[r['who']],start_time=r['a'],end_time=r['b'],text=r['text']))
    audio[mid]=dict(dataset=dataset,paths=[str(p) for p in paths],array=channels_verified)
    profile={code[s]:[r['text'] for r in rr] for s,rr in groups.items()}
    for phase,arr in [('enroll',reg),('evaluation',selected)]:
        for r in arr:
            manifest.append(dict(dataset=dataset,meeting_id=mid,utterance_id=r['id'],speaker=code[r['who']],source_alias=r['who'],start_time=r['a'],end_time=r['b'],duration=r['b']-r['a'],text=r['text'],num_speakers=len(people),phase=phase))
            if phase=='evaluation':
                history=[q['text'] for q in items if q['b']<=r['a']][-10:]
                prompts.append(dict(meeting_id=mid,utterance_id=r['id'],profile=dict(sorted(profile.items())),history=history,text=r['text']))
sourced={}
for base in [ROOT.parent/'baseline/.artifacts/data/asr-ami',ROOT.parent/'baseline/.artifacts/data/ami-dev',ROOT.parent/'baseline/.artifacts/data/ami/sdm',ami/'ES2004a/audio',project/'practice/datasets/ami_meeting_corpus/amicorpus']:
    if not base.is_dir():continue
    for f in base.rglob('*.Array1-01.wav'):
        if f.is_file():sourced[f.name.split('.')[0]]=f
for mid,f in sorted(sourced.items()):
    mult=[f.with_name(f'{mid}.Array1-{i:02d}.wav') for i in range(1,9)]
    known=all(p.is_file() for p in mult)
    rows=[]
    for p in sorted((annotations/'segments').glob(mid+'.*.segments.xml')):
        s=p.name.split('.')[1];words=list(ET.parse(annotations/'words'/(mid+'.'+s+'.words.xml')).getroot())
        ids={el.get('{http://nite.sourceforge.net/}id'):i for i,el in enumerate(words)}
        for j,seg in enumerate(ET.parse(p).getroot()):
            parts=[]
            for child in seg:
                targets=re.findall(r'id\(([^)]+)\)',child.get('href',''))
                if targets and all(x in ids for x in targets):
                    parts.extend(el.text or '' for el in words[ids[targets[0]]:ids[targets[-1]]+1] if el.tag.split('}')[-1]=='w')
            rows.append(dict(id=f'{s}_{j:06}',who=s,a=float(seg.get('transcriber_start')),b=float(seg.get('transcriber_end')),text=' '.join(parts).strip()))
    # IDs derived from source speaker are scoring-only. Replace before creating blind requests.
    for i,r in enumerate(rows):r['id']=keyhash(mid,r['id'])[:16]
    cohort('AMI',mid,rows,mult if known else [f],known)
with zipfile.ZipFile(icsi/'annotations/ICSI_original_transcripts.zip') as z:
    for f in sorted(z.namelist()):
        if not f.endswith('.mrt') or Path(f).name=='preambles.mrt':continue
        mid=Path(f).stem;root=ET.fromstring(z.read(f));pre=root.find('Preamble')
        channels=[icsi/'Signals'/mid/c.get('AudioFile') for c in pre.find('Channels') if c.get('Mic')=='p1' and c.get('AudioFile')]
        paths=[p for p in channels if p.is_file()][:1]
        rows=[]
        for i,s in enumerate(root.find('Transcript').iter('Segment')):
            if not s.get('Participant') or s.get('DigitTask')=='true':continue
            tx=' '.join(''.join(s.itertext()).split())
            if tx:rows.append(dict(id=f'u{i:06d}',a=float(s.get('StartTime')),b=float(s.get('EndTime')),who=s.get('Participant'),text=tx))
        cohort('ICSI',mid,rows,paths,False)
csv(pd.DataFrame(reserve),dst/'non_evaluation_reference_pool.csv');csv(pd.DataFrame(flow),dst/'coverage.csv');table=pd.DataFrame(manifest);csv(table,dst/'private_reference.csv')
# Structured unlabeled windows for audio inference.
csv(table[table.phase.eq('evaluation')][KEY+TIMES],dst/'evaluation_audio.csv')
csv(table[table.phase.eq('enroll')][KEY+TIMES+['speaker']],dst/'enrollment_audio.csv')
dump(audio,dst/'recordings.json');dump(prompts,dst/'language_requests.json')
print(pd.DataFrame(flow).groupby('dataset').agg(meetings=('meeting_id','size'),pooled=('sampled','sum')))
dump(dict(status='PARTIAL',expected_samples=len(prompts),processed_samples=len(prompts),failed_samples=0,verification_status='AMI NXT and ICSI MRT selection replayed with strict three-reference rule, blind target IDs, causal dialogue and meeting-level coverage',blocker='',next_action='Run cached ECAPA and Qwen; verify physical geometry separately'),dst/'prepare_status.json')
