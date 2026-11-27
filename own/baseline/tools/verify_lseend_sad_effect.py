"""Measure each intervention in the released LS-EEND oracle SAD, using the fixed AMI hypotheses."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from pyannote.core import Annotation, Segment

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
repo = root / 'src/lseend'
src = repo / 'LS-EEND'
sys.path.insert(0, str(src))
from sad_post_process import sad_func


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def published_der():
    pdf = root / 'docs/lseend.pdf'
    digest = sha(pdf)
    assert [r['sha256'] for r in read(base / 'evidence/paper-files.json') if r['file'] == pdf.name] == [digest]
    paper = subprocess.check_output(['pdftotext', '-raw', pdf, '-'], text=True)
    table = paper.split('TABLE VII: DERs (%) on AMI.', 1)[1].split('TABLE ', 1)[0]
    assert 'Dev Eval' in table
    regular, oracle = table.split('Online (with oracle SAD)', 1)
    def columns(block):
        row, = [line for line in block.splitlines() if line.startswith('LS-EEND (prop.) ')]
        latency, dev, test = map(float, row.removeprefix('LS-EEND (prop.) ').split())
        assert latency == 1
        return dev, test
    return digest, dict(zip(('dev', 'test'), zip(columns(regular), columns(oracle))))


def load_h5(path, expected):
    assert sha(path) == expected
    with h5py.File(path) as file:
        return file['T_hat'][:]


def coincident_segments():
    # gen_ref passes torch scalar endpoints to pyannote. Converting those
    # endpoints to Python integers before insertion changes default-track behavior.
    counts = {}
    for name, cast in [('torch', torch.tensor), ('int', int)]:
        annotation = Annotation()
        for speaker in ('A', 'B'):
            annotation[Segment(cast(1), cast(10))] = speaker
        counts[name] = len(list(annotation.itertracks()))
    assert counts == {'torch': 2, 'int': 1}
    return counts


def score(reference, hypothesis):
    predicted = np.repeat(hypothesis, 10, axis=0)
    assert len(reference) == len(predicted)
    paired = reference.T.astype(np.int64) @ predicted.astype(np.int64)
    left, right = linear_sum_assignment(-paired)
    correct = int(paired[left, right].sum())
    nr, nh = reference.sum(axis=1, dtype=int), predicted.sum(axis=1, dtype=int)
    return {'total': int(nr.sum()), 'correct': correct,
            'confusion': int(np.minimum(nr, nh).sum()) - correct,
            'false alarm': int(np.maximum(nh - nr, 0).sum()),
            'missed detection': int(np.maximum(nr - nh, 0).sum())}


def labels(segments, frames):
    speakers = sorted({s for s, _, _ in segments})
    result = np.zeros((frames, len(speakers)), dtype=bool)
    for speaker, a, b in segments:
        start, end = (int(np.rint(t * 8000 / 80)) for t in (a, b))
        result[start:end, speakers.index(speaker)] = True
    # The released evaluation sorts reference speakers on their first active frame.
    return result[:, np.argsort(np.argmax(result, axis=0), kind='stable')]


def interventions(raw, coarse_speech, official):
    active = raw > .5
    removed = active & coarse_speech[:, None]
    missed = coarse_speech & ~active.any(axis=1)
    columns = np.argmax(raw[missed], axis=1)
    filled = active.copy()
    filled[missed, columns] = True
    both = removed.copy()
    both[missed, columns] = True
    native = sad_func(torch.from_numpy(active.astype(np.float32)),
                      torch.from_numpy(coarse_speech[:, None].astype(np.float32)), torch.from_numpy(raw))
    assert np.array_equal(both, native.numpy()) and np.array_equal(both, official)
    return dict(raw=active, suppress_only=removed, fill_only=filled, oracle=both)


def errors(components):
    return sum(components[k] for k in ('missed detection', 'false alarm', 'confusion'))


def compare_split(split, pilot, published):
    raw_folder = root / 'outputs' / ('lseend-native-' + split)
    independent = root / 'outputs' / ('lseend-native-independent-' + split)
    filtered = raw_folder.with_name(raw_folder.name + '-oracle-sad')
    second = independent.with_name(independent.name + '-oracle-sad')
    sox = root / 'outputs' / ('lseend-upstream-sox-' + split)
    sox_sad = sox.with_name(sox.name + '-oracle-sad')
    kaldi = {name: sha(raw_folder / name) for name in ('reco2dur', 'segments', 'utt2spk')}
    assert all(sha(independent / name) == value for name, value in kaldi.items())
    speaker = dict(s.split() for s in (raw_folder / 'utt2spk').read_text().splitlines())
    segments = defaultdict(list)
    for s in (raw_folder / 'segments').read_text().splitlines():
        utterance, uid, start, end = s.split()
        segments[uid].append((speaker[utterance], float(start), float(end)))
    roster = sorted((root / 'src/ami/lists' / (split + '.meetings.txt')).read_text().split())
    assert set(roster) == segments.keys()
    audio_dir = root / 'data' / ('ami-dev' if split == 'dev' else 'ami')
    manifest = audio_dir / 'manifest.json'
    audio = {r['session']: r for r in read(manifest) if r['channel'] == 'ihm'}
    assert audio.keys() == segments.keys()
    trials = [{r['uid']: r for r in read(d / 'score.json')['inputs']} for d in (filtered, second)]
    assert all(rows.keys() == segments.keys() for rows in trials)
    results = {}
    totals = defaultdict(lambda: defaultdict(Counter))
    for uid in (roster[:1] if pilot else roster):
        fname = uid + '.h5'
        a, b = [rows[uid] for rows in trials]
        original = load_h5(raw_folder / fname, a['posterior_sha256'])
        actual = load_h5(filtered / fname, a['output_sha256'])
        repeat = load_h5(independent / fname, b['posterior_sha256'])
        repeat_sad = load_h5(second / fname, b['output_sha256'])
        audio_row = audio[uid]
        assert sha(audio_dir / audio_row['file']) == audio_row['sha256'] == a['raw_sha256'] == b['raw_sha256']
        assert np.array_equal(original > .5, repeat > .5)
        assert np.array_equal(actual, repeat_sad)
        raw_receipt, sad_receipt = [read(d / (uid + '.json')) for d in (sox, sox_sad)]
        logits_path = sox / (uid + '.npy')
        assert sha(logits_path) == raw_receipt['output_sha256'] == sad_receipt['logits_sha256']
        assert raw_receipt['original_sha256'] == a['raw_sha256']
        alternate = 1 / (1 + np.exp(-np.load(logits_path, allow_pickle=False)))
        alt_sad = load_h5(sox_sad / fname, sad_receipt['output_sha256'])
        reference = labels(segments[uid], len(actual) * 10)
        coarse = reference[::10].any(axis=1)
        row = dict(audio_sha256=a['raw_sha256'], native_posterior_sha256=a['posterior_sha256'],
                   independent_posterior_sha256=b['posterior_sha256'], native_sad_sha256=a['output_sha256'],
                   independent_sad_sha256=b['output_sha256'], sox_source_receipt_sha256=sha(sox / (uid + '.json')),
                   sox_sad_receipt_sha256=sha(sox_sad / (uid + '.json')), samples_100ms=len(coarse),
                   fine_label_sha256=hashlib.sha256(reference.tobytes()).hexdigest(), variants={})
        for method, raw, post, idx in [('baseline', original, actual, 0), ('sox', alternate, alt_sad, 1)]:
            masks = interventions(raw, coarse, post)
            scores = {name: score(reference, mask) for name, mask in masks.items()}
            assert scores['raw'] == raw_receipt['components'][idx], (uid, method, scores['raw'], raw_receipt['components'][idx])
            if method == 'sox':
                assert scores['oracle'] == sad_receipt['components'][idx], uid
            for name, value in scores.items():
                totals[method][name].update(value)
            row['variants'][method] = dict(removed_speaker_frames=int((masks['raw'] & ~masks['suppress_only']).sum()),
                                          filled_speech_frames=int((~masks['raw'] & masks['fill_only']).sum()), scores=scores)
        results[uid] = row
    conditions = {}
    for method, scores in totals.items():
        n = scores['raw']['total']
        assert all(c['total'] == n for c in scores.values())
        rates = {name: 100 * errors(c) / n for name,c in scores.items()}
        if not pilot and method == 'baseline':
            for name, paths in [('raw', (raw_folder, independent)), ('oracle', (filtered, second))]:
                assert all(scores[name] == read(d / 'score.json')['components'] for d in paths)
        gains = {name: rates['raw'] - rates[name] for name in ('suppress_only','fill_only','oracle')}
        conditions[method] = dict(components=scores, DER_percent=rates, improvement_pp=gains,
                                  interaction_pp=gains['oracle']-gains['suppress_only']-gains['fill_only'])
        if not pilot:
            conditions[method]['oracle_gain_minus_publication_pp'] = gains['oracle'] - (published[0] - published[1])
    return dict(kaldi_sha256=kaldi, audio_manifest_sha256=sha(manifest), recordings=results, aggregate=conditions,
                paper_full_split_DER=dict(regular=published[0], oracle=published[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    revision = read(base / 'locks/sources.json')['lseend']['commit']
    sources = {}
    for name in ('sad_post_process.py', 'metrics.py', 'datasets/feature.py'):
        raw = subprocess.check_output(['git', '-C', repo, 'show', f'{revision}:LS-EEND/{name}'])
        installed = (src / name).read_bytes()
        if name == 'sad_post_process.py':
            before = b'# label = label[::subsampling]'
            assert raw.count(before) == 1 and raw.replace(before, before[2:]) == installed
        else:
            assert raw == installed
        sources[name] = dict(released_sha256=hashlib.sha256(raw).hexdigest(), installed_sha256=sha(src / name))
    paper_sha256, targets = published_der()
    report = dict(source_commit=revision, source_sha256=sources, table_VII_pdf_sha256=paper_sha256,
                  sad_patch_sha256=sha(base / 'patches/lseend-oracle-sad-frames.patch'),
                  coincident_track_control=coincident_segments(),
                  scope='Paired interventions on saved raw-inference posteriors. '
                  'Removal and fill independently use the same official oracle mask. No author per-meeting results available.',
                  splits={})
    for split, published in targets.items():
        data = compare_split(split, args.pilot, published)
        report['splits'][split] = data
        print(split, len(data['recordings']), {k:v['improvement_pp'] for k,v in data['aggregate'].items()}, flush=True)
    destination = base / 'evidence/inputs' / ('lseend-oracle-effect' + ('-pilot' if args.pilot else '') + '.json')
    partial = destination.with_suffix('.pending')
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    partial.replace(destination)


if __name__ == '__main__':
    main()
