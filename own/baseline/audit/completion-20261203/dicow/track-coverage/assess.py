"""Check conditioning duration and reference overlap of every estimated speaker stream."""
from collections import defaultdict
from decimal import Decimal
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import speakers


def sha(data):
    return hashlib.sha256(data).hexdigest()


def union(intervals):
    merged = []
    for begin, end in sorted(intervals):
        assert end >= begin
        if end == begin:
            continue
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((begin, end))
    return merged


def overlap(left, right):
    total = 0
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        if d <= b:
            j += 1
    return total


def numeric(value):
    return Decimal(str(value))


def measure(side):
    key = 'nsf-diar-' + side + '.json'
    receipt_raw = (speakers.BOUND / key).read_bytes()
    native = json.loads(receipt_raw)
    checked = json.loads((speakers.OUT / key).read_bytes())
    assert checked['receipt_sha256'] == sha(receipt_raw) and not checked['foreign']
    entry, = [v for v in native['command'] if v.startswith('data.eval_diar_cutsets=[')]
    path = Path(entry.split('=[', 1)[1][:-1])
    packed = path.read_bytes()
    assert sha(packed) == native['mask_sha256']
    roster = {}
    for line in gzip.decompress(packed).splitlines():
        c = json.loads(line, parse_float=Decimal)
        uid = c['recording']['id']
        assert uid not in roster and c['start'] == 0
        roster[uid] = c
    assert len(roster) == 160 and set(roster) == set(native['per_session'])
    transcripts = Path(native['table']).parent / 'wer'
    rows = []
    no_segments = {}
    for uid, cut in sorted(roster.items()):
        details = native['per_session'][uid]
        assert cut['id'] == details['cut_id']
        masks = defaultdict(list)
        for s in cut['supervisions']:
            assert uid == s['recording_id']
            masks[s['speaker']].append((s['start'], s['start'] + s['duration']))
        data = {}
        for name, filename in (('ref', 'ref.json'), ('hyp', 'tcp_wer_hyp.json')):
            raw = (transcripts / uid / filename).read_bytes()
            assert sha(raw) == details[name + '_sha256']
            data[name] = json.loads(raw, parse_float=Decimal)
            assert all(r['session_id'] == uid for r in data[name])
        speech = union((numeric(r['start_time']), numeric(r['end_time'])) for r in data['ref'] if r['words'].split())
        outputs = defaultdict(list)
        for seg in data['hyp']:
            outputs[str(seg['speaker'])].append(seg)
        assert set(outputs) <= set(masks)
        for spk, segments in sorted(masks.items()):
            mask = union(segments)
            duration = sum(e - b for b, e in mask)
            common = overlap(mask, speech)
            second = sum(max(0, min(b, d) - max(a, c)) for a, b in mask for c, d in speech)
            assert duration > 0 and 0 <= common <= duration and common == second
            hyp = outputs.get(spk, [])
            rows.append(dict(session=uid, speaker=spk, input_intervals=len(segments), mask_seconds=str(duration),
                             reference_overlap_seconds=str(common), emitted_segments=len(hyp),
                             emitted_words=sum(len(s['words'].split()) for s in hyp)))
            if not hyp:
                no_segments.setdefault(uid, []).append(spk)
    assert no_segments == checked['silent_or_unemitted'] and len(rows) == checked['items'] == 777
    assert any(r['emitted_words'] and numeric(r['reference_overlap_seconds']) > 0 for r in rows)
    missing = [r for r in rows if not r['emitted_segments']]
    result = dict(side=side, receipt_sha256=sha(receipt_raw), mask_sha256=sha(packed), tracks=len(rows),
                  analysis_sha256=sha(Path(__file__).read_bytes()), registration_sha256=sha((HERE/'registration.md').read_bytes()),
                  no_emitted_segments=len(missing), empty_normalized_only=sum(r['emitted_segments']>0 and not r['emitted_words'] for r in rows),
                  missing_with_reference_overlap=sum(numeric(r['reference_overlap_seconds'])>0 for r in missing),
                  missing_tracks=missing, rows=rows)
    destination = HERE / (side + '.json')
    encoded = json.dumps(result, indent=1) + '\n'
    if destination.exists():
        assert destination.read_text() == encoded
    else:
        tmp = destination.with_suffix('.pending')
        tmp.write_text(encoded)
        tmp.replace(destination)
    print({k: result[k] for k in ('side','tracks','no_emitted_segments','empty_normalized_only','missing_with_reference_overlap')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('side', choices=('a','b'))
    assert union([(0, 2), (1, 3), (4, 4)]) == [(0, 3)]
    assert overlap([(1, 3)], [(0, 1), (3, 4)]) == 0 and overlap([(1, 3)], [(2, 4)]) == 1
    measure(parser.parse_args().side)
