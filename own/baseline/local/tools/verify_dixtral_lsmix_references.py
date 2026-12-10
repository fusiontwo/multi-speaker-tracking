"""Trace Dixtral Table 3 one-speaker references to LibriSpeech text and both original decodes."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import meeteval
from rapidfuzz.distance import Levenshtein

from dixtral_asr_runs import base, datasets, native_batches, native_group, root, roster, run_paths, sha

sys.path.insert(0, str(root / 'src/dixtral/src'))
from txt_norm import get_text_norm

inputs = base / 'evidence/inputs'


def compare(count, pinned=False, cross_runtime=None):
    protocol = json.loads((inputs / 'dixtral-asr-protocol.json').read_bytes())
    spec = protocol['table_3'][datasets['lsmix-1']]
    manifest = root / 'data/manifests' / spec['manifest']
    assert sha(manifest) == spec['cutset_sha256']
    cuts = roster(manifest)
    assert 0 < count <= len(cuts) == spec['cuts'] == 2620
    origin = json.loads((inputs / 'librispeech-test-clean.json').read_bytes())
    files = root / 'data/libri-verified'
    norm = get_text_norm('whisper_nsf')

    @lru_cache(maxsize=None)
    def chapter(path):
        assert sha(path) == origin['files'][str(path.relative_to(files))]
        return dict(line.split(' ', 1) for line in path.read_text().splitlines())

    checked = {}
    differences = []
    hashes = hashlib.sha256()
    for cut in cuts:
        rec = cut['recording']
        uid = rec['id']
        assert cut['type'] == 'MonoCut' and uid not in checked
        path = Path(rec['sources'][0]['source'])
        assert path.stem == uid and len(rec['sources']) == 1
        audio_sha = sha(path)
        assert audio_sha == origin['files'][str(path.relative_to(files))]
        text = chapter(path.with_name('-'.join(uid.split('-')[:2]) + '.trans.txt'))[uid]
        segments = sorted(cut['supervisions'], key=lambda s:s['start'])
        assert all(s['recording_id'] == uid and s['speaker'] == uid.split('-')[0] for s in segments)
        raw_join = ' '.join(s['text'] for s in segments).split()
        from_cuts = [word for segment in segments for word in norm(segment['text']).split()]
        from_text = norm(text).split()
        if raw_join != text.split() or from_cuts != from_text:
            differences.append(dict(recording=uid, raw_word_edits=Levenshtein.distance(raw_join, text.split()),
                                    normalized_word_edits=Levenshtein.distance(from_cuts, from_text)))
        checked[uid] = audio_sha, from_cuts, from_text
        hashes.update(json.dumps([uid, audio_sha, from_cuts, from_text], separators=(',', ':')).encode() + b'\n')

    rows = {}
    if cross_runtime:
        runs=[('torch28', cross_runtime=='independent', False),('torch210', cross_runtime=='independent', True)]
    else:
        runs=[('primary',False,pinned),('independent',True,pinned)]
    for role, independent, pinned_run in runs:
        folder, env = run_paths('lsmix-1', independent=independent, pinned=pinned_run)
        role_rows = {}
        for start, end in native_batches(cuts, 32):
            if start >= count:
                break
            receipt, = (folder / f'group-{start:05d}').glob('attempt-*/completed.json')
            group = native_group(receipt.parent, cuts[start:end], protocol['checkpoint_revision'], env)
            assert group == json.loads(receipt.read_bytes())
            native, = (receipt.parent / 'decode').rglob('all_session_wer.csv')
            with native.open() as stream:
                reported = {r['session_id']:r for r in csv.DictReader(stream)}
            for cut in cuts[start:min(end, count)]:
                uid = cut['recording']['id']
                audio_sha, segmented, full_text = checked[uid]
                fs = native.parent / 'wer' / uid
                ref, hyp = [meeteval.io.SegLST.load(fs / fname) for fname in ('ref.json', 'tcp_wer_hyp.json')]
                native_words = ' '.join(s['words'] for s in sorted(ref.segments, key=lambda s:s['start_time'])).split()
                assert native_words == segmented and all(s['speaker'] == uid.split('-')[0] for s in ref.segments)
                assert len({s['speaker'] for s in hyp.segments}) <= 1
                hyp_words = ' '.join(s['words'] for s in sorted(hyp.segments, key=lambda s:s['start_time'])).split()
                errors = Levenshtein.distance(segmented, hyp_words)
                assert (errors, len(segmented)) == (int(reported[uid]['cp_errors']), int(reported[uid]['cp_length']))
                role_rows[uid] = dict(source_flac_sha256=audio_sha, words=len(segmented), errors=errors,
                                      full_text_errors=Levenshtein.distance(full_text, hyp_words),
                                      ref_hyp_sha256=group['transcript_sha256'][uid], native_csv_sha256=group['native_csv_sha256'])
        rows[role] = role_rows
    a, b = rows.values()
    assert len(a) == count and a.keys() == b.keys()
    assert all(a[uid]['ref_hyp_sha256'][0] == b[uid]['ref_hyp_sha256'][0] for uid in a)
    totals = {role:{key:sum(row[key] for row in items.values()) for key in ('words','errors','full_text_errors')}
              for role, items in rows.items()}
    report = dict(roster_size=len(cuts), cutset_sha256=sha(manifest), official_release_sha256=origin['archive_sha256'],
                  ordered_input_and_reference_sha256=hashes.hexdigest(), original_and_segment_reference_differences=differences,
                  normalized_reference_words=sum(len(r[1]) for r in checked.values()),
                  original_normalized_words=sum(len(r[2]) for r in checked.values()), independently_decoded_recordings=count,
                  same_hypothesis_files=sum(a[u]['ref_hyp_sha256'][1] == b[u]['ref_hyp_sha256'][1] for u in a),
                  totals=totals, rows=rows, protocol_sha256=sha(inputs / 'dixtral-asr-protocol.json'),
                  scope='Checks all released source audio and transcripts. Scorer checks cover only the specified paired '
                        'prefix, using the official segment-wise normalization and the exact one-speaker edit distance.')
    if pinned or cross_runtime:
        report['wheel_lock_sha256'] = sha(base/'locks/dixtral-torch210-cuda.json')
    tag = '-torch210' if pinned else ''
    if cross_runtime:
        report['compared_recordings']=report.pop('independently_decoded_recordings')
        report['scope']='Original audio and scoring compared between two CUDA PyTorch releases in the specified role; paired paper-runtime environments are audited separately.'
        report['different_hypotheses']=[uid for uid in a if a[uid]['ref_hyp_sha256'][1]!=b[uid]['ref_hyp_sha256'][1]]
        report['installation_role']=cross_runtime
        tag='-torch28-vs-210-'+cross_runtime
    dest = inputs / f'dixtral{tag}-lsmix1-references-{count}.json'
    if dest.is_file():
        assert json.loads(dest.read_bytes())==report, dest
    else:
        pending = dest.with_suffix('.pending')
        pending.write_text(json.dumps(report, indent=2) + '\n')
        pending.replace(dest)
    print(len(cuts), len(differences), count, report['same_hypothesis_files'], totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, required=True)
    runtime=parser.add_mutually_exclusive_group()
    runtime.add_argument('--pinned-runtime',action='store_true')
    runtime.add_argument('--cross-runtime',choices=('primary','independent'))
    args=parser.parse_args()
    compare(args.count,args.pinned_runtime,args.cross_runtime)
