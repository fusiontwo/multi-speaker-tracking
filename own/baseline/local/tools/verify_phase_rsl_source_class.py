"""Score the published RSL logits with PhaseCoder's native no-source class, on both saved raw inference runs."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sqlite3
import subprocess
import tarfile
import zlib

import numpy as np
from scipy.io import wavfile

from verify_phase_rsl_test_conditions import base, masks, read, root, sha

inputs = base / 'evidence/inputs'
bins = np.arange(-180, 181, 10)


def source_evidence():
    repo = root / 'src/phasecoder'
    commit = read(base / 'locks/sources.json')['phasecoder']['commit']
    files = ['README.md', 'phasecoder_jax/model_hparams.py', 'colabs/localization_demo_colab.ipynb']
    hashes = {}
    for name in files:
        data = subprocess.check_output(['git', '-C', repo, 'show', commit + ':' + name])
        assert data == (repo / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
    assert 'np.argmax(azimuth, axis=-1)' in (repo / files[0]).read_text()
    assert 'num_output_azimuths: int = 38' in (repo / files[1]).read_text()
    assert 'np.linspace(0, 360, num_azimuth_bins, endpoint=False)' in (repo / files[2]).read_text()
    archive = root / 'docs/phasecoder-v2-source.tar.gz'
    with tarfile.open(archive) as paper:
        tex = paper.extractfile('example_paper.tex').read().decode()
    assert r'\operatorname{atan2}(y_s - c_y, x_s - c_x)' in tex and r'\frac{v_{\max} - v_{\min}}{M - 1}' in tex
    return dict(commit=commit, release_files=hashes, appendix_source_sha256=sha(archive))


def development(pilot):
    previous = read(inputs / 'phase-rsl-dev-independent.json')
    databases = [root / 'outputs' / ('phase-rsl-dev-fractional' + role) / 'probabilities.sqlite3'
                 for role in ('', '-independent')]
    assert not databases[0].samefile(databases[1])
    for role, db in zip(('primary', 'repeat'), databases, strict=True):
        assert sha(db) == previous[role]['database_sha256']
    query = 'SELECT member,raw_sha,azimuth,frames,probability_sha,probabilities,webrtc_center_masks FROM recordings ORDER BY member'
    if pilot:
        query += ' LIMIT 1'
    with sqlite3.connect(databases[0].as_uri() + '?mode=ro', uri=True) as a, sqlite3.connect(databases[1].as_uri() + '?mode=ro', uri=True) as b:
        for left, right in zip_longest(a.execute(query), b.execute(query)):
            assert left is not None and right is not None and left[:5] == right[:5] and left[6] == right[6]
            name, raw_sha, azimuth, n, checksum = left[:5]
            data = zlib.decompress(left[5])
            assert hashlib.sha256(data).hexdigest() == checksum and zlib.decompress(right[5]) == data
            scores = np.frombuffer(data, dtype='<f4').reshape(n, 38)
            external = np.unpackbits(np.frombuffer(left[6], dtype='uint8').reshape(4, -1), axis=1, count=n)
            yield name, raw_sha, azimuth, scores, external.astype(bool)


def test_set(pilot):
    previous = read(inputs / 'phase-rsl-independent.json')
    dirs = [root / 'outputs' / ('phase-rsl-fractional' + suffix) for suffix in ('', '-independent')]
    known = {(r['recording'], r['mode']):r['mask_sha256'] for r in
             read(inputs / 'phase-rsl-test-recording-conditions.json')['per_recording']}
    for row in (previous['rows'][:1] if pilot else previous['rows']):
        name = row['recording']
        wav = root / 'data/rsl2019-origin' / name
        assert sha(wav) == row['audio_sha256']
        files = [d / wav.with_suffix('.npz').name for d in dirs]
        assert not files[0].samefile(files[1])
        assert [sha(f) for f in files] == [row['primary_sha256'], row['independent_sha256']]
        with np.load(files[0]) as a, np.load(files[1]) as b:
            scores = a['azimuth']
            assert np.array_equal(scores, b['azimuth']) and scores.shape == (row['frames'], 38)
        rate, pcm = wavfile.read(wav, mmap=True)
        assert pcm.shape[1] == 6 and rate == 48000
        external = masks(pcm[:, 1:5], rate, row['frames'])
        assert all(hashlib.sha256(np.packbits(m).tobytes()).hexdigest() == known[name, i] for i, m in enumerate(external))
        yield name, row['audio_sha256'], int(wav.stem.split('_')[2]), scores, external


def error_at(reference, angles):
    return abs((angles - reference + 180) % 360 - 180)


def measure(iterator):
    counts = Counter()
    intersections = defaultdict(Counter)
    groups = defaultdict(Counter)
    trace = hashlib.sha256()
    notebook_sum = 0.0
    for name, raw_sha, angle, scores, external in iterator:
        assert np.isfinite(scores).all() and scores.shape == (external.shape[1], 38)
        selected = scores.argmax(axis=1)
        detected = selected != 37
        winners = selected[detected]
        errors = error_at(angle, bins[winners])
        obs = dict(recordings=1, frames=len(selected), detected=len(errors), within10=int((errors <= 10).sum()),
                   absolute_degrees=int(errors.sum()), files_with_detections=int(len(errors) > 0))
        if len(errors):
            obs.update(sum_file_MAE=float(errors.mean()), sum_file_Acc10_percent=100 * obs['within10'] / len(errors))
        counts.update(obs)
        group = Path(name).stem.split('_')[-1] if name.startswith('test_') else ('on_10deg_grid' if angle % 10 == 0 else 'between_10deg_bins')
        groups[group].update(obs)
        notebook_sum += error_at(angle, winners * (360.0 / 37)).sum()
        for mode, speech in enumerate(external):
            both = speech & detected
            other = ~speech & detected
            intersections[mode].update(external_only=int((speech & ~detected).sum()), both=int(both.sum()),
                                       model_only=int(other.sum()), neither=int((~speech & ~detected).sum()),
                                       both_degrees=int(errors[speech[detected]].sum()),
                                       model_only_degrees=int(errors[~speech[detected]].sum()))
        trace.update(name.encode() + raw_sha.encode() + selected.astype('uint8').tobytes())
    assert counts['detected'] > 0
    for table in intersections.values():
        assert table['both'] + table['model_only'] == counts['detected']
        assert table['external_only'] + table['neither'] + counts['detected'] == counts['frames']
        assert table['both_degrees'] + table['model_only_degrees'] == counts['absolute_degrees']
    def summarize(totals):
        recordings = totals['files_with_detections']
        return dict(recordings=totals['recordings'], frames=totals['frames'], detected=totals['detected'],
                    absolute_degrees=totals['absolute_degrees'], within10=totals['within10'],
                    no_source=totals['frames'] - totals['detected'], files_with_detections=recordings,
                    MAE_deg=totals['absolute_degrees'] / totals['detected'] if recordings else None,
                    Acc10_percent=100 * totals['within10'] / totals['detected'] if recordings else None,
                    equal_file_MAE_deg=totals['sum_file_MAE'] / recordings if recordings else None,
                    equal_file_Acc10_percent=totals['sum_file_Acc10_percent'] / recordings if recordings else None)
    return dict(**summarize(counts), groups={k:summarize(v) for k, v in groups.items()},
                notebook_grid_same_frames_MAE_deg=float(notebook_sum / counts['detected']),
                webrtc_intersections=intersections, ordered_output_classes_sha256=trace.hexdigest())


def compare(pilot):
    assert error_at(180, np.array([-180, -170, 170, 180])).tolist() == [0, 10, 10, 0]
    sources = source_evidence()
    result = {key:measure(fn(pilot)) for key, fn in [('development', development), ('test', test_set)]}
    if not pilot:
        dev = read(inputs / 'phase-rsl-dev-independent.json')
        assert (result['development']['recordings'], result['development']['frames']) == (dev['inferred'], dev['frames'])
        test = read(inputs / 'phase-rsl-independent.json')
        assert (result['test']['recordings'], result['test']['frames']) == (test['recordings'], test['frames'])
        for m in dev['primary']['modes']:
            boundary = result['development']['webrtc_intersections'][m['mode']]
            assert boundary['both'] == m['detected_speech_frames'] and boundary['both'] + boundary['external_only'] == m['speech_frames']
    dest = inputs / ('phase-rsl-source-class' + ('-pilot' if pilot else '') + '.json')
    pending = dest.with_suffix('.pending')
    pending.write_text(json.dumps(dict(pilot=pilot, official_sources=sources, paired_outputs=result,
        scope='Frames for which the native 38-class output selects a direction. Table 1 speech-selection rule is unverified. '
              'The two angular grids are compared on identical frames. No threshold or class rotation is fitted.'),
        indent=2, allow_nan=False) + '\n')
    pending.replace(dest)
    for key, r in result.items():
        print(key, r['detected'], r['frames'], r['MAE_deg'], r['Acc10_percent'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    compare(parser.parse_args().pilot)
