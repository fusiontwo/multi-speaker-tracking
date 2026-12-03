"""Check the pinned release feature code on CPU and rescore existing azimuth arrays."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE.parents[1] / '.artifacts'
OUT = ART / 'outputs/phasecoder-paperfaithful-20261202'
REV = '7db2e47c4653041d5a526236f6f61e44debf3efa'
SOURCE = ART / 'src/phasecoder-pristine-7db2e47c'


def release():
    repo = ART / 'src/phasecoder'
    blobs = {}
    for p in sorted((SOURCE / 'phasecoder_jax').glob('*.py')):
        rel = str(p.relative_to(SOURCE))
        expected = subprocess.check_output(['git','-C',repo,'show',REV+':'+rel])
        assert p.read_bytes() == expected
        blobs[rel] = hashlib.sha256(expected).hexdigest()
    sys.path.insert(0, str(SOURCE))
    from phasecoder_jax import model_hparams, utils
    import jax
    assert jax.default_backend() == 'cpu'
    hp = model_hparams.HParams()
    sizes = [16000 // 4, (hp.num_frames-1)*hp.hop_size + hp.window_size]
    return dict(commit=REV, source_sha256=blobs,
                feature_shapes={n: list(utils.get_mag_phase_features(np.zeros((1,n,4), np.float32)).shape)
                                for n in sizes})


def counters(post, truth, active, ids, nrec):
    valid = active.any(axis=1) & ((~active) | np.isfinite(truth)).all(axis=1)
    idx = post.argmax(axis=1)
    emits = valid & (idx != 37)
    def bin_count(mask, weights=None):
        return np.bincount(ids[mask], weights=weights, minlength=nrec)
    cols = [bin_count(valid), bin_count(emits)]
    for deg in (-180.0 + idx*10, idx*360.0/37):
        diff = np.abs((truth[emits] - deg[emits,None] + 180) % 360 - 180)
        err = np.min(np.where(active[emits], diff, np.inf), axis=1)
        cols.extend([bin_count(emits, err), bin_count(emits, (err <= 10).astype(float))])
    return np.stack(cols,axis=1)


def summary(rows):
    speech, emitted, errors, hits, demo_errors, demo_hits = rows.T
    def ratio(x,y):
        keep = y > 0
        return float(np.mean(x[keep]/y[keep]))
    return dict(recordings=len(rows), recordings_with_speech=int(sum(speech>0)),
                recordings_with_directions=int(sum(emitted>0)), speech_frames=int(speech.sum()),
                speech_frames_with_direction=int(emitted.sum()),
                signed=dict(mae=ratio(errors,emitted), acc10=100*ratio(hits,emitted)),
                demo=dict(mae=ratio(demo_errors,emitted), acc10=100*ratio(demo_hits,emitted)),
                recall=100*ratio(emitted,speech), all_speech_acc10=100*ratio(hits,speech))


def checked_arrays(file):
    with np.load(OUT/'A'/file) as za, np.load(OUT/'B'/file) as zb:
        assert set(za.files) == set(zb.files)
        arrays = {k:za[k] for k in za.files}
        for k, arr in arrays.items():
            other = zb[k]
            assert arr.dtype == other.dtype and arr.shape == other.shape and arr.tobytes() == other.tobytes()
        return arrays


def main():
    result = dict(release=release(), rsl={}, locata={})
    frames = 0
    for split in ('dev','test'):
        p = Path('rsl', f'rsl-{split}.npz')
        z = checked_arrays(p)
        meta = json.loads((OUT/'A'/p.with_suffix('.json')).read_bytes())['recordings']
        assert meta == json.loads((OUT/'B'/p.with_suffix('.json')).read_bytes())['recordings']
        truth, active = z['truth_deg'][:,None], z['webrtc_counts'][:,0:1] >= 17
        frames += len(truth)
        r = dict(input_channels=dict(Counter(m['channels'] for m in meta)),
                 five_degree_offset_recordings=sum(m['azimuth_deg']%10 == 5 for m in meta))
        for arm in ('raw','gain'):
            r[arm] = summary(counters(z['post__'+arm], truth, active, z['rec_index'], len(meta)))
        result['rsl'][split] = r
    result['rsl']['unusable'] = json.loads((OUT/'A/rsl/run.json').read_bytes())['unavailable']
    totals = {}
    for f in sorted((OUT/'A/locata').glob('*.npz')):
        z = checked_arrays(Path('locata')/f.name)
        split, task, rec = f.stem.split('-')
        frames += len(z['truth'])
        for arm in ('raw','gain'):
            row = counters(z['post__'+arm], z['truth'], z['vad_fraction'] >= 2/3 - 1e-12,
                           np.zeros(len(z['truth']), int), 1)[0]
            totals.setdefault(arm, {})[(split, task, rec)] = row
    for arm, records in totals.items():
        out = {}
        for tasks, key in [(('task1','task2'),'t12'), (('task3',),'t3')]:
            def by_split(omit=None):
                return {s: summary(np.stack([v for k,v in records.items() if k != omit and k[0]==s and k[1] in tasks]))
                        for s in ('dev','eval')}
            def means(splits):
                return {m: np.mean([s['signed'][m] for s in splits.values()]) for m in ('mae','acc10')}
            by = by_split()
            out[key] = dict(splits=by, mean_split=means(by),
                            recall=np.mean([s['recall'] for s in by.values()]),
                            all_speech_acc10=np.mean([s['all_speech_acc10'] for s in by.values()]))
            if key == 't12':
                cases = [means(by_split(k)) for k in records if k[1]=='task2']
                out[key]['omit_each_one_task2'] = {m: [min(c[m] for c in cases), max(c[m] for c in cases)]
                                                    for m in ('mae','acc10')}
                out[key]['task2_candidates'] = len(cases)
        result['locata'][arm] = out
    result['unique_frames_compared_across_installs_each_arm'] = frames
    return result


if __name__ == '__main__':
    print(json.dumps(main(),indent=1,allow_nan=False))
