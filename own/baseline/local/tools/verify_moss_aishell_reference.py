"""Check the public MOSS reference against each original AISHELL-4 speaker tier, text and timestamp."""
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import textgrid

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
roster=json.loads((base/'evidence/inputs/moss-benchmarks.json').read_text())['aishell']['pairs']
origin=json.loads((base/'locks/aishell4.json').read_text())
locked={r['rfilename']:r for r in origin['files']}
meta=root/'data/moss-aishell/validation/metadata.jsonl'
rows={Path(r['file_name']).name:r for ln in meta.read_text().splitlines() if (r:=json.loads(ln))}
assert len(rows)==len(roster)==20
pattern=re.compile(r'\[([\d.]+)\]\[(S\d+)\](.*?)\[([\d.]+)\](?=\s*(?:\[[\d.]+\]\[S\d+\]|$))',re.S)
reports=[]
for pair in roster:
    uid=Path(pair['raw']).stem
    key='test/TextGrid/'+uid+'.TextGrid'
    p=root/'data/aishell4'/key
    raw=p.read_bytes()
    source=locked[key]
    if source.get('lfs'):
        assert hashlib.sha256(raw).hexdigest()==source['lfs']['sha256']
    else:
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==source['blobId']
    grid=textgrid.TextGrid()
    grid.read(str(p),round_digits=15)
    original=defaultdict(list)
    for tier in grid:
        for turn in tier:
            if turn.mark.strip():
                original[tier.name].append((Decimal(f'{turn.minTime:.2f}'),Decimal(f'{turn.maxTime:.2f}'),turn.mark.strip()))
    released=defaultdict(list)
    text=rows[pair['published']]['transcription']
    assert not pattern.sub('',text).strip()
    for start,speaker,words,end in pattern.findall(text):
        released[speaker].append((Decimal(start),Decimal(end),words.strip()))
    truth=Counter(t for turns in original.values() for t in turns)
    public=Counter(t for turns in released.values() for t in turns)
    matching_speakers={spk:[s for s,turns in released.items() if Counter(turns)==Counter(segments)]
                       for spk,segments in original.items()}
    # A signed timestamp, transcription and time-sorted speaker partition check are all required.
    exact=truth==public and len(original)==len(released) and all(len(m)==1 for m in matching_speakers.values())
    def examples(diff):return [[str(start),str(end),words] for start,end,words in list(diff)[:3]]
    reports.append(dict(uid=uid,published=pair['published'],TextGrid_sha256=hashlib.sha256(raw).hexdigest(),
        source_speakers=len(original),release_speakers=len(released),original_turns=sum(truth.values()),released_turns=sum(public.values()),
        exact_turns=sum((truth & public).values()),exact_speaker_mapping=matching_speakers,exact=exact,
        original_only_examples=examples(truth-public),released_only_examples=examples(public-truth)))
result=dict(release_metadata_sha256=hashlib.sha256(meta.read_bytes()).hexdigest(),source_revision=origin['sha'],
    recordings=len(reports),full_matches=sum(r['exact'] for r in reports),original_turns=sum(r['original_turns'] for r in reports),
    released_turns=sum(r['released_turns'] for r in reports),exact_turns=sum(r['exact_turns'] for r in reports),items=reports)
(base/'evidence/inputs/moss-aishell-reference.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print({k:v for k,v in result.items() if k!='items'},flush=True)
