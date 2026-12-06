"""Compare newly committed decoder tracks, retaining the earlier comparison as an input."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prefix_words import assert_binding, cached, read, row_hash, source_function


def main():
    from transformers import WhisperTokenizerFast
    previous_path = HERE / 'prefix-words.json'
    previous = read(previous_path)
    archive_path = HERE.parent / 'recovery/verified/nsf-diar-a.json'
    assert cached.sha(archive_path) == previous['source_sha256'][str(archive_path)]
    archive = read(archive_path)
    start = previous['B_batches']
    origins = {}
    for trace in cached.WORK.glob('decode-*/batch-origins.jsonl'):
        for line in trace.read_bytes().split(b'\n')[:-1]:
            event = json.loads(line)
            index = event['batch']
            if event['mode'] == 'raw' and index >= start:
                assert index not in origins and event['source'] == str(trace.parent)
                origins[index] = (event['source'], event['receipt_sha256'])
    stop = start + len(origins)
    assert sorted(origins) == list(range(start, stop)) and start < stop <= 389
    destination = HERE / f'words-{start}-{stop}.json'
    if destination.exists():
        raise SystemExit(f'Interval already compared: {destination}')

    sources = cached.ART / 'src/ts-asr-pristine-4f100c039dd1-b/src'
    sys.path.insert(0, str(sources))
    from txt_norm.english import EnglishTextNormalizer
    normalize = EnglishTextNormalizer()
    trim = runpy.run_path(str(sources / 'data/postprocess.py'))['truncate_at_repeating_ngram']
    parse = source_function(sources / 'utils/evaluation.py', 'parse_string_to_objects')
    tok = WhisperTokenizerFast.from_pretrained(str(cached.ART / 'models/dicow'), predict_timestamps=True, local_files_only=True)
    # Retain the same tokenizer, timestamp parser and normalization files used on the earlier prefix.
    for filename, checksum in previous['source_sha256'].items():
        path = Path(filename)
        if path.is_relative_to(sources) or path.is_relative_to(cached.ART / 'models/dicow') or 'transformers' in path.parts:
            assert cached.sha(path) == checksum
    mask_report = read(HERE.parent / 'nsf-mask-equivalence.json')
    raw_dir = Path(origins[start][0])
    config, = raw_dir.glob('outputs/*/*/.hydra/config.yaml')
    lines = config.read_text().splitlines()
    mask = Path(lines[lines.index('  eval_diar_cutsets:') + 1].removeprefix('  - '))
    assert cached.sha(mask) == mask_report['archive_sha256'][1]
    known = previous['meetings']
    totals = Counter()
    meetings = {}
    cursor = 0
    with gzip.open(mask, 'rt') as stream:
        for line in stream:
            cut = json.loads(line)
            sid = cut['recording']['id']
            speakers = sorted({s['speaker'] for s in cut['supervisions']})
            if cursor + len(speakers) <= 2 * start:
                assert known[sid]['full_roster']
                cursor += len(speakers)
                continue
            if cursor >= 2 * stop:
                break
            proof = archive['per_session'][sid]
            path = Path(archive['table']).parent / 'wer' / sid / 'tcp_wer_hyp.json'
            assert proof['cut_id'] == cut['id'] and cached.sha(path) == proof['hyp_sha256']
            original = read(path)
            observed = {}
            for speaker in speakers:
                batch, row = divmod(cursor, 2)
                if batch >= stop:
                    break
                cursor += 1
                if batch < start:
                    assert speaker in known[sid]['normalized_track_hashes']
                    continue
                if row == 0:
                    payload = cached.WORK / 'tokens' / f'{batch:05d}.npz'
                    receipt = payload.with_suffix('.json')
                    record = read(receipt)
                    assert record['request']['index'] == batch and assert_binding(record, payload, receipt, origins[batch])
                    tokens, labels = cached.cached_arrays(payload)
                label = tok.decode([t for t in labels[row] if t != -100], skip_special_tokens=True)
                assert label == cut['id'] + ',' + speaker
                raw = tok.decode([tok.pad_token_id if t == -100 else t for t in tokens[row]],
                                 skip_special_tokens=True, decode_with_timestamps=True)
                b = [(s['start'] + cut['start'], s['end'] + cut['start'], normalize(trim(s['text'])))
                     for s in parse(raw) if s['end'] <= cut['duration'] + 5]
                a = [(s['start_time'], s['end_time'], s['words']) for s in original if s['speaker'] == speaker]
                observed[speaker] = dict(batch=batch, row=row, a=row_hash(a), b=row_hash(b),
                                         segments=len(b), words=sum(len(w.split()) for _, _, w in b))
                totals.update(tracks=1, equal_tracks=int(a == b), empty_both=int(not a and not b),
                              b_segments=len(b), b_words=observed[speaker]['words'])
            old = known.get(sid, {}).get('normalized_track_hashes', {})
            assert set(old).isdisjoint(observed)
            complete = set(old) | set(observed) == set(speakers)
            equal = all(a == b for a,b in old.values()) and all(v['a'] == v['b'] for v in observed.values())
            meetings[sid] = dict(complete=complete, equal=equal, new_tracks=observed)
    assert totals['tracks'] == min(stop * 2, 777) - 2 * start
    result = dict(first_batch=start, end_exclusive=stop, previous_sha256=cached.sha(previous_path),
                  source_sha256=cached.sha(Path(__file__)), mask_sha256=cached.sha(mask),
                  new_batch_receipts={i: h for i, (_, h) in origins.items()}, new_totals=totals, meetings=meetings,
                  cumulative_equal_tracks=previous['totals']['equal_tracks'] + totals['equal_tracks'],
                  cumulative_complete_equal_sessions=previous['complete_identical_meetings'] +
                  sum(m['complete'] and m['equal'] for m in meetings.values()), official_b_score=None)
    with tempfile.NamedTemporaryFile(dir=HERE, mode='w', delete=False) as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, destination)
    print(totals, result['cumulative_complete_equal_sessions'], flush=True)


if __name__ == '__main__':
    main()
