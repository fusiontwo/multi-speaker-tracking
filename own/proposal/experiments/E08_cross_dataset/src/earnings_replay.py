"""Build causal panels for a second physical UMA-16 recording with independently transcribed turns."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import csv as csvlib
import soundfile as sf
from study import ROOT, SEED, csv, dump, keyhash, out, pd

base=ROOT.parents[1]/'data-gen-test/recordings/20261111_205142_006869_conference_16ch'
dst=out(8)/'earnings16'
dst.mkdir(exist_ok=True)
receipt=json.loads((base/'completion_summary.json').read_text())
validation=json.loads((base/'main/validation.json').read_text())
manifest=json.loads((base/'ground_truth/manifest.json').read_text())
assert receipt['status']=='complete' and validation['passed'] and receipt['all_saved_channels_bit_exact']
assert receipt['channels']==16 and receipt['sample_rate']==16000 and receipt['all_19_turns_received']
raw=Path(receipt['raw'])
info=sf.info(raw)
assert (info.channels,info.samplerate)==(16,16000) and abs(info.duration-receipt['recorded_seconds'])<1e-6
inputs=list(map(json.loads,(base/'ground_truth/utterances_recording_estimated.jsonl').read_text().splitlines()))
assert all(r['alignment']['accepted'] for r in inputs)
aliases={s:chr(ord('A')+i) for i,s in enumerate(sorted({r['speaker'] for r in inputs},key=lambda s:keyhash(SEED,'earnings',s)))}
meet='UMA_Earnings21_4385388'
turns=[]
for item in sorted(inputs,key=lambda v:v['start']):
    turns.append(dict(id=keyhash(meet,'turn',item['utterance_id'])[:18],s=item['start'],e=item['end'],
                      speaker=aliases[item['speaker']],text=item['text'],clean=item['clean_reference'],
                      source_turn_id=item['source_turn_id'],source_identity=item['source_speaker_id']))
assert len({r['source_identity'] for r in turns})==len(aliases)==10
turn_by_id={r['id']:r for r in turns}
active=[]
for line in (base/'ground_truth/reference_recording_estimated.rttm').read_text().splitlines():
    _,_,_,start,length,_,_,who,*_=line.split()
    active.append((float(start),float(start)+float(length),aliases[who]))
windows=[]
for turn in turns:
    for start,end,who in active:
        if who!=turn['speaker'] or not turn['s']<=(start+end)/2<=turn['e']:
            continue
        a=max(turn['s'],start)+.12
        limit=min(turn['e'],end)-.12
        while a+1<=limit:
            if not any(q!=who and left<a+1 and right>a for left,right,q in active):
                windows.append(dict(id=keyhash(meet,'second',round(a,5))[:18],s=a,e=a+1,
                                    speaker=who,turn=turn['id'],clean=turn['clean']))
            a+=1
windows.sort(key=lambda r:r['s'])
reference=defaultdict(list)
for r in windows:
    if len(reference[r['speaker']])<3:
        reference[r['speaker']].append(r)
ref_ids={v['id'] for vs in reference.values() for v in vs}
assert len(reference)==10 and len(ref_ids)==30
queries=[];gold=[];audio={r['id']:(r['s'],r['e']) for r in turns}
def add_query(panel,r,profile,parent):
    assert len(profile)>=2 and all(ref['e']<=r['s'] for refs in profile.values() for ref in refs)
    assert all(ref['id']!=r['id'] for refs in profile.values() for ref in refs)
    queries.append(dict(panel=panel,id=r['id'],references={s:[x['id'] for x in v] for s,v in sorted(profile.items())}))
    gold.append(dict(panel=panel,id=r['id'],meeting_id=meet,turn_id=parent,source_identity=r['speaker'],clean=r['clean'],
                     registered=len(profile),in_roster=r['speaker'] in profile,
                     same_turn_reference=any(parent==x.get('turn',x['id']) for v in profile.values() for x in v)))
language=[]
for r in turns:
    past=[v for v in turns if v['e']<=r['s']]
    prior=defaultdict(list)
    for v in past:
        if not prior[v['speaker']]:
            prior[v['speaker']].append(v)
    if len(prior)>=2:
        add_query('whole_turn_one_prior_turn',r,prior,r['id'])
        language.append(dict(condition='earnings_one_turn',meeting_id=meet,utterance_id=r['id'],
                             profile={s:[v[0]['text']] for s,v in sorted(prior.items())},
                             history=[q['text'] for q in past[-10:]],text=r['text']))
by_turn=defaultdict(list)
for r in windows:
    if r['id'] not in ref_ids:
        by_turn[r['turn']].append(r)
for parent,options in by_turn.items():
    # At most eight time-guarded windows per original turn. Selection is independent of scores.
    for r in sorted(options,key=lambda q:keyhash(SEED,q['id']))[:8]:
        prior={s:vs for s,vs in reference.items() if vs[-1]['e']<=r['s']}
        if len(prior)>=2:
            add_query('one_second_three_prior_windows',r,prior,parent)
            audio[r['id']]=(r['s'],r['e'])
for vs in reference.values():
    for r in vs:audio[r['id']]=(r['s'],r['e'])
csv(pd.DataFrame([dict(id=k,start=a,end=b) for k,(a,b) in audio.items()]),dst/'blind_audio.csv')
dump(queries,dst/'blind_profiles.json');dump(language,dst/'language_requests.json')
csv(pd.DataFrame(gold),dst/'scoring_key_private.csv')
csv(pd.DataFrame(turns),dst/'turn_reference_private.csv')
with (base/'ground_truth/source_reference.nlp').open() as f:
    lexical=list(csvlib.DictReader(f,delimiter='|'))
dump(dict(source=str(base),raw=str(raw),recording_seconds=info.duration,channels=info.channels,sample_rate=info.samplerate,
          original_pcm_sha256=receipt['raw_pcm_sha256'],revision=manifest['source_revision'],source_file_id=manifest['source_file_id'],
          verified_source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [base/'completion_summary.json',base/'ground_truth/reference_recording_estimated.rttm',base/'ground_truth/utterances_recording_estimated.jsonl']},
          min_alignment_correlation=receipt['minimum_turn_correlation'],turns=len(turns),clean_turns=sum(r['clean'] for r in turns),
          speakers=len(aliases),whole_turn_all_ten_three_reference_targets=sum(all(sum(v['speaker']==s and v['e']<=r['s'] for v in turns)>=3 for s in aliases.values()) for r in turns),
          words_with_source_timestamps=sum(bool(r['ts'] and r['endTs']) for r in lexical),source_words=len(lexical),
          design='Recorded playback of edited, role-structured earnings-call speech. Known prior identities only. Open-roster misses are scored separately. Three one-second enrollment windows may come from one source turn; report same-turn and held-out-turn separately. Native word timing absent. No language inference on artificial windows. No independently verified array coordinates for this capture; phase similarity does not output DOA.'),dst/'protocol.json')
