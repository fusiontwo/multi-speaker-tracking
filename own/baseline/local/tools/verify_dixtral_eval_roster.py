"""Compare the complete public NSF-QA eval annotations, Table 1, and every attached two-device question."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
data = root/'data'
qa = data/'nsf-qa'
release = json.loads((base/'locks/nsf-qa.json').read_text())
labels = {}
source = defaultdict(Counter)
categories = Counter()
summary_prompts = set()
for row in release['files']:
    path = qa/row['rfilename']
    raw = path.read_bytes()
    assert len(raw)==row['size'] and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==row['blobId']
    labels[row['rfilename']] = hashlib.sha256(raw).hexdigest()
    annotations = json.loads(raw)
    if path.name=='eval_qa_flat.json':
        for question in annotations:
            source[question['session_id']][(question['speaker'], question['category'], question['type'], question['question'], question['answer'])] += 1
            categories[question['type']] += 1
    else:
        assert path.name==annotations['session_id']+'_summaries.json'
        for speaker, references in annotations['speaker_summaries'].items():
            assert len(references)==5
            for answer in references:
                source[annotations['session_id']][(speaker,'summary','summary','',answer)] += 1
assert len(source)==80 and len(labels)==81
corpus = json.loads((base/'locks/nsf-audio.json').read_text())
hashes = {r['rfilename']:r['lfs']['sha256'] for r in corpus['files'] if r['rfilename'].endswith('.wav')}
assert len(hashes)==160
cutset, = (data/'manifests/notsofar1').glob('*_qa.jsonl.gz')
devices = defaultdict(dict)
with gzip.open(cutset, 'rt') as stream:
    for line in stream:
        cut = json.loads(line)
        meeting = re.search(r'MTG_\d+', cut['id'])[0]
        track, = cut['recording']['sources']
        audio = Path(track['source'])
        with audio.open('rb') as waveform:
            audio_sha = hashlib.file_digest(waveform,'sha256').hexdigest()
        assert audio_sha == hashes[str(audio.relative_to(data/'nsf-audio'))]
        attached = Counter()
        for speaker, questions in cut['custom']['speakers'].items():
            for item in questions:
                assert item['speaker']==speaker
                prompt = item['prompt']
                if item['qa_type']=='summary':
                    summary_prompts.add(prompt)
                    prompt = ''
                attached[(speaker,item['qa_category'],item['qa_type'],prompt,item['gt_answer'])] += 1
        assert attached == source[meeting]
        assert audio.parent.name not in devices[meeting]
        devices[meeting][audio.parent.name] = dict(cut=cut['id'], audio_file_sha256=audio_sha, attached_references=attached.total())
assert set(devices)==set(source) and all(len(v)==2 for v in devices.values()) and len(summary_prompts)==1
scopes = {(meeting,k[0]) for meeting,items in source.items() for k in items if k[2]=='summary'}
published = dict(entity=1092, topic=1114, yes_no=1515, detail=753, emotion=1145, summary_speakers=379)
measured = dict(categories,summary_speakers=len(scopes))
report = dict(qa_revision=release['sha'],cutset_sha256=hashlib.sha256(cutset.read_bytes()).hexdigest(),
              original_qa_pairs=categories.total(),source_meetings=len(source),recordings=sum(map(len,devices.values())),
              source_summary_speakers=len(scopes),source_summary_references=5*len(scopes),published=published,
              public_annotation_counts=measured,differences={k:measured[k]-v for k,v in published.items()},
              expanded_qa_pairs=2*categories.total(),expanded_summary_references=2*5*len(scopes),
              matched_public_pairs_in_each_device=True,annotation_file_hashes=labels,meetings=devices)
(base/'evidence/inputs/dixtral-eval-roster.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['public_annotation_counts'],report['differences'],report['expanded_qa_pairs'],flush=True)
