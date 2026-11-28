"""Which RAMC test reference do the pyannote benchmark and the BUT recipes score against?  (no inference, read-only)

    /home/yereum/miniconda3/envs/dv/bin/python -I tools/ramc_reference_definition.py

Candidates, all built from the 43 OpenSLR-123 test transcripts in .artifacts/data/ramc/transcripts:
  A  publisher RTTM: every row, the placeholder G00000000 kept as a third label
  B  the two participants only: every G00000000 row dropped
  C  FrenchKrab/datasets-pyannote converter: the two participants, "[+]" rows of G00000000 marked as both speaking
Evidence 1: per-frame reference targets of pyannote's private protocol RAMC.SpeakerDiarization.Benchmark (test), published by
            Plaquet & Bredin in aplaquet/IS2024-powerset-calibration (written from file["annotation"], one ref_i column per label).
Evidence 2: per-file scored reference time ("Time", dscore) in the RAMC result tables of BUTSpeechFIT/DiaPer.
Writes evidence/inputs/ramc-official-reference-definition.json.
"""
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import fsspec
import numpy as np
import pyarrow.parquet as pq

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
HF = 'aplaquet/IS2024-powerset-calibration'
MEMBER = 'model_inference/pretrained_checkpoint_@RAMC.SpeakerDiarization.Benchmark.test@ramc.inf.parquet'
DIAPER = '3c4af3cbc8e9c1840a276cc07f2c564adcd6bb2e'
TABLES = ['results/baseline_VBx/16kHz/RAMC/test/result_collar0.0'] + [
    f'results/DiaPer/{a}attractors/RAMC/{ft}/test/result_collar0.0' for a in (10, 20) for ft in ('withFT', 'withoutFT')]
G = 'G00000000'
CHUNK, STEP, FRAMES, MARGIN = 5.0, 1.25, 293, 0.06  # sliding window of the published inference files; boundary guard in seconds
stamp = re.compile(r'\[(\d+\.\d+),(\d+\.\d+)\]')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'python-urllib'}), timeout=120) as reply:
        return reply.read()


def rows(path):
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            part = line.split('\t')
            start, end = stamp.match(part[0]).groups()
            out.append((float(start), float(end), part[1].strip(), part[3].strip()))
    return out


def inside(times, segments):
    out = np.zeros(times.shape, bool)
    for start, end in segments:
        out[np.searchsorted(times, start, 'left'):np.searchsorted(times, end, 'left')] = True
    return out


def union(segments):
    total, last = 0.0, None
    for start, end in sorted(segments):
        if last is None or start > last[1]:
            if last:
                total += last[1]-last[0]
            last = [start, end]
        else:
            last[1] = max(last[1], end)
    return total+(last[1]-last[0] if last else 0.0)


transcripts = sorted((root/'data/ramc/transcripts').glob('*.txt'))
assert len(transcripts) == 43
text = {p.stem: rows(p) for p in transcripts}
revision = json.loads(fetch(f'https://huggingface.co/api/models/{HF}'))['sha']
listing = {r['path']: r for r in json.loads(fetch(f'https://huggingface.co/api/models/{HF}/tree/{revision}/model_inference'))}
meta = fetch(f'https://huggingface.co/{HF}/resolve/{revision}/{MEMBER.replace(".inf.parquet", ".meta.yaml")}')

# Evidence 1: frame targets of the benchmark protocol.  Only uri, uem and ref_* are read (HTTP ranges).
with fsspec.filesystem('http', block_size=2**20).open(f'https://huggingface.co/{HF}/resolve/{revision}/{MEMBER}', 'rb',
                                                      cache_type='readahead') as stream:
    file = pq.ParquetFile(stream, read_dictionary=['uri'])
    labels = [n for n in file.schema_arrow.names if n.startswith('ref_')]
    table = file.read(columns=['uri', 'uem']+labels)
uri = table.column('uri').combine_chunks()
names = [str(u) for u in uri.dictionary.to_pylist()]
index = uri.indices.to_numpy(zero_copy_only=False)
uem = table.column('uem').combine_chunks().to_numpy(zero_copy_only=False).astype(bool)
targets = [table.column(n).combine_chunks().to_numpy(zero_copy_only=False) for n in labels]
missing = int(sum(np.isnan(t).sum() for t in targets))
assert set(names) == set(text) and labels == ['ref_0', 'ref_1']
regions = {k: Counter() for k in ('all', 'no placeholder', 'inside [+]', 'inside other placeholder rows')}
files = {}
for k, name in enumerate(names):
    rows_of = np.flatnonzero(index == k)
    low, high = rows_of[0], rows_of[-1]+1
    assert high-low == len(rows_of)
    count = sum((t[low:high] > .5).astype(np.int8) for t in targets)
    position = np.arange(high-low)
    time = (position//FRAMES)*STEP+(position % FRAMES+.5)*CHUNK/FRAMES
    order = np.argsort(time, kind='stable')
    back = np.empty_like(order)
    back[order] = position
    ordered = time[order]
    record = text[name]
    people = sorted({speaker for _, _, speaker, _ in record if speaker != G})
    assert len(people) == 2
    speaking = sum(inside(ordered, [(s, e) for s, e, who, _ in record if who == p]).astype(np.int8) for p in people)[back]
    plus = inside(ordered, [(s, e) for s, e, who, what in record if who == G and what == '[+]'])[back]
    other = inside(ordered, [(s, e) for s, e, who, what in record if who == G and what != '[+]'])[back]
    edge = np.zeros(len(position), bool)
    for bound in sorted(x for s, e, _, _ in record for x in (s, e)):
        edge[np.searchsorted(ordered, bound-MARGIN, 'left'):np.searchsorted(ordered, bound+MARGIN, 'right')] = True
    clear = ~edge[back]
    expected = dict(B=speaking, C=np.where(plus, 2, speaking), A=np.minimum(speaking+(plus | other), 2))
    for region, mask in (('all', clear), ('no placeholder', clear & ~plus & ~other), ('inside [+]', clear & plus),
                         ('inside other placeholder rows', clear & other & ~plus)):
        regions[region]['frames'] += int(mask.sum())
        for key, value in expected.items():
            regions[region]['disagree_'+key] += int((count[mask] != value[mask]).sum())
    files[name] = dict(frames=int(high-low), scored_fraction=float(uem[low:high].mean()),
                       last_frame_s=float(time.max()), last_transcript_end_s=max(e for _, e, _, _ in record))

# Evidence 2: reference time per file in the BUT result tables against each candidate.
segments = {name: dict(
    A=[[(s, e) for s, e, who, _ in record if who == label] for label in sorted({w for _, _, w, _ in record})],
    B=[[(s, e) for s, e, who, _ in record if who == label] for label in sorted({w for _, _, w, _ in record} - {G})],
) for name, record in text.items()}
for name, record in text.items():
    marks = [(s, e) for s, e, who, what in record if who == G and what == '[+]']
    segments[name]['C'] = [part+marks for part in segments[name]['B']]
seconds = {name: {k: sum(union(part) for part in parts) for k, parts in candidate.items()} for name, candidate in segments.items()}
local = {}
for name in text:  # the participant RTTM the project scores with (publisher rounding of durations)
    turns = [line.split() for line in (root/'data/ramc-speaker-reference'/f'{name}.rttm').read_text().splitlines()]
    speakers = {t[7] for t in turns}
    assert speakers == {w for _, _, w, _ in text[name]} - {G}
    local[name] = sum(union([(float(t[3]), float(t[3])+float(t[4])) for t in turns if t[7] == s]) for s in speakers)
tables = {}
for path in TABLES:
    data = fetch(f'https://raw.githubusercontent.com/BUTSpeechFIT/DiaPer/{DIAPER}/{path}')
    blob = hashlib.sha1(b'blob %d\0' % len(data)+data).hexdigest()
    time_of = {}
    for line in data.decode().splitlines():
        field = line.split()
        if len(field) == 7 and field[0].startswith('CTS-'):
            head, tail = field[0].rsplit('-', 1)
            time_of[f'{head}-{int(tail)}'] = float(field[6])
    assert set(time_of) == set(text)
    tables[path] = dict(git_blob=blob, files=len(time_of), total_s=round(sum(time_of.values()), 2),
                        max_abs_difference_s={k: max(abs(time_of[n]-seconds[n][k]) for n in text) for k in 'ABC'},
                        max_abs_difference_to_scored_participant_rttm_s=max(abs(time_of[n]-local[n]) for n in text))

result = dict(
    candidates=dict(A='publisher RTTM with G00000000', B='two participants, every G00000000 row dropped',
                    C='two participants with [+] rows marked as overlap (FrenchKrab/datasets-pyannote ramc/prepare_uri_rttm.py)'),
    transcripts=dict(source='OpenSLR-123 test', files=len(text),
                     sha256_of_sorted_file_hashes=sha(''.join(sha(p.read_bytes()) for p in transcripts).encode())),
    scored_participant_rttm_sha256_of_sorted_file_hashes=sha(''.join(sha((root/'data/ramc-speaker-reference'/f'{n}.rttm').read_bytes())
                                                              for n in sorted(text)).encode()),
    reference_seconds={k: round(sum(seconds[n][k] for n in text), 3) for k in 'ABC'},
    pyannote_benchmark_protocol=dict(
        repository=f'https://huggingface.co/{HF}', revision=revision, member=MEMBER,
        lfs_sha256=listing[MEMBER]['lfs']['oid'], bytes=listing[MEMBER]['size'], meta_yaml=meta.decode(),
        writer='FrenchKrab/powerset_calibration@5be6d10 src/powerset_calibration/inference.py L179-216: reference = file["annotation"], one ref_i per label',
        reference_columns=labels, missing_values=missing, files=len(names), frames=int(len(index)),
        boundary_guard_s=MARGIN, regions={k: dict(v) for k, v in regions.items()},
        scored_fraction_minimum=min(f['scored_fraction'] for f in files.values()),
        last_frame_minus_last_transcript_end_s=dict(min=min(f['last_frame_s']-f['last_transcript_end_s'] for f in files.values()),
                                                    max=max(f['last_frame_s']-f['last_transcript_end_s'] for f in files.values()))),
    but_result_tables=dict(repository='https://github.com/BUTSpeechFIT/DiaPer', commit=DIAPER, tables=tables),
    conclusion=dict(
        pyannote='B: the published benchmark targets have two labels in all 43 files and never differ from B outside the boundary guard',
        but='B: the scored reference time of every file equals B within rounding in five tables; A and C differ by minutes',
        limits=['The pyannote parquet is dated 2024-02-02; that the August 2025 Community-1 benchmark used the same protocol is inferred.',
                'DiaPer is the same laboratory as DiariZen, not the DiariZen release itself; DiariZen papers state two speakers per RAMC recording.']),
    command=[sys.executable, '-I', 'tools/ramc_reference_definition.py'],
    tool_sha256=sha(Path(__file__).read_bytes()),
    git_head=subprocess.check_output(['git', '-C', str(base), 'rev-parse', 'HEAD'], text=True).strip())
target = base/'evidence/inputs/ramc-official-reference-definition.json'
target.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False)+'\n')
print(json.dumps({k: result[k] for k in ('reference_seconds', 'conclusion')}, indent=1, ensure_ascii=False))
print(json.dumps(result['pyannote_benchmark_protocol']['regions'], indent=1))
print(json.dumps({p: {k: v for k, v in t.items() if k != 'git_blob'} for p, t in tables.items()}, indent=1))
