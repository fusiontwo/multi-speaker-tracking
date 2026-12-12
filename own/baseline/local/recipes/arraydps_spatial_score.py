"""Score regenerated reference-channel images and aggregate five trials per MERL test mixture."""
import argparse
from importlib.metadata import version
from itertools import permutations
import hashlib
import json
from pathlib import Path
import time

from mir_eval.separation import bss_eval_sources
import numpy as np
from pesq import NoUtterancesError, pesq
from pystoi import stoi
import soundfile as sf

ROOT = (Path(__file__).resolve().parents[1] / '.artifacts').resolve()
METRICS = ('SDR_dB', 'SI_SDR_dB', 'PESQ', 'eSTOI')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audio(directory, spec):
    path = directory / spec['file']
    assert digest(path) == spec['sha256']
    data, rate = sf.read(path, dtype='float64', always_2d=True)
    assert rate == 8000 and data.shape == (spec['frames'], spec['channels'])
    return data[:, 0]


def compare(reference, estimates):
    centered = reference - reference.mean(axis=1, keepdims=True)
    guess = estimates - estimates.mean(axis=1, keepdims=True)
    pairwise = []
    for source in centered:
        projected = (guess @ source[:, None]) * source / (source @ source + 1e-8)
        pairwise.append(10 * np.log10(np.sum(projected**2, axis=1) / np.sum((guess-projected)**2, axis=1)))
    pairwise = np.asarray(pairwise)
    indices = np.arange(len(centered))
    perm = max(permutations(indices), key=lambda p: np.mean(pairwise[indices, p]))
    aligned = estimates[list(perm)]
    sdr, _, _, _ = bss_eval_sources(reference, aligned, compute_permutation=False)
    pesq_scores = []
    errors = []
    for source_index, (clean, estimate) in enumerate(zip(reference, aligned)):
        try:
            pesq_scores.append(float(pesq(8000, clean, estimate, 'nb')))
        except NoUtterancesError as error:
            pesq_scores.append(None)
            errors.append(dict(metric='PESQ', source=source_index + 1, exception=type(error).__name__, message=str(error)))
    per_source = dict(SDR_dB=sdr.tolist(), SI_SDR_dB=pairwise[indices, perm].tolist(), PESQ=pesq_scores,
                      eSTOI=[float(stoi(a, b, 8000, extended=True)) for a, b in zip(reference, aligned)])
    metrics = {k: None if None in v else float(np.mean(v)) for k, v in per_source.items()}
    assert all(np.isfinite(v) for values in per_source.values() for v in values if v is not None)
    result = dict(metrics=metrics, per_source=per_source, estimate_order=[int(v) for v in perm])
    if errors:
        result['metric_errors'] = errors
    return result


def write_json(path, payload):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--speakers', type=int, choices=(2,3), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--trials', type=Path, help='Directory containing estimates. Omit to measure the unprocessed mixture.')
    p.add_argument('--count', type=int, default=3000)
    p.add_argument('--wait', action='store_true')
    args = p.parse_args()
    assert 1 <= args.count <= 3000
    ds = ROOT / f'data/arraydps/merl-{args.speakers}mix-test'
    args.output.mkdir(parents=True, exist_ok=True)
    log = []
    for i in range(args.count):
        folder = ds / f'{i:04d}'
        receipt = folder / 'manifest.json'
        done = args.output / f'{i:04d}.json'
        predictions = [args.trials / f'{i:04d}' / f'trial{j}' for j in range(5)] if args.trials else []
        while not receipt.is_file() or any(not (f/'recordings.json').is_file() for f in predictions):
            if not args.wait:
                raise FileNotFoundError(f'Inputs or five trials for test index {i} unavailable')
            time.sleep(30)
        if done.is_file():
            row = json.loads(done.read_text())
            assert row['input_manifest_sha256'] == digest(receipt) and row['index'] == i
            assert len(row['trials']) == (5 if args.trials else 1)
            if args.trials:
                assert [digest(f/'recordings.json') for f in predictions] == [v['trial_receipt_sha256'] for v in row['trials']]
        else:
            specs = json.loads(receipt.read_text())
            assert specs['index'] == i and specs['speakers'] == args.speakers
            refs = np.stack([audio(folder, specs['files'][f's{s+1}']) for s in range(args.speakers)])
            trials = []
            if args.trials:
                for f in predictions:
                    prediction = json.loads((f/'recordings.json').read_text())
                    assert prediction['mixture_sha256'] == specs['files']['mix']['sha256'] and prediction['steps'] == 400
                    with np.load(f/'reference_channel.npz') as archive:
                        estimates = archive['estimates']
                    assert estimates.shape == refs.shape and hashlib.sha256(estimates.tobytes()).hexdigest() == prediction['estimates_sha256']
                    score = compare(refs, estimates.astype(np.float64))
                    trials.append(dict(**score, reconstruction_snr=prediction['reconstruction_snr'], trial_receipt_sha256=digest(f/'recordings.json')))
            else:
                mix = audio(folder, specs['files']['mix'])
                trials.append(compare(refs, np.repeat(mix[None, :], args.speakers, axis=0)))
            row = dict(index=i, id=specs['id'], input_manifest_sha256=digest(receipt), trials=trials)
            write_json(done, row)
        log.append(row)
        if (i+1) % 25 == 0:
            print('scored', i+1, flush=True)
    summary = dict(files=len(log), full=len(log)==3000, speakers=args.speakers, mode='five trials' if args.trials else 'unprocessed mixture',
                   scorer={k:version(k) for k in ('mir_eval','pystoi','pesq','numpy')},
                   permutation='maximum mean zero-mean SI-SDR, then fixed for all four metrics',
                   references='MERL reverberant source images at microphone 1')
    for metric in METRICS:
        missing = [dict(index=r['index'], trial=i, **error) for r in log for i, t in enumerate(r['trials'])
                   for error in t.get('metric_errors', []) if error['metric'] == metric]
        if missing:
            valid = [v for r in log for t in r['trials'] for v in t['per_source'][metric] if v is not None]
            metrics = dict(mean=None, missing=missing, scored_sources=len(valid),
                           observed_sources_mean=float(np.mean(valid)) if valid else None)
            if args.trials:
                metrics.update(mean_within_mixture_std=None, mean_within_mixture_sample_std=None,
                               oracle_max=None, maximum_likelihood=None)
            summary[metric] = metrics
            continue
        scores = np.array([[t['metrics'][metric] for t in r['trials']] for r in log])
        metrics = dict(mean=float(scores.mean()))
        if args.trials:
            best = [int(np.argmax([t['reconstruction_snr'] for t in row['trials']])) for row in log]
            metrics.update(mean_within_mixture_std=float(np.std(scores,axis=1).mean()),
                           mean_within_mixture_sample_std=float(np.std(scores,axis=1,ddof=1).mean()), oracle_max=float(scores.max(axis=1).mean()),
                           maximum_likelihood=float(scores[np.arange(len(scores)), best].mean()))
        summary[metric] = metrics
    summary['per_recording_index_sha256'] = hashlib.sha256(''.join(digest(args.output/f'{i:04d}.json') for i in range(len(log))).encode()).hexdigest()
    if args.trials:
        protocol = args.trials/'protocol.json'
        summary['inference_protocol_sha256'] = digest(protocol)
        summary['inference_protocol'] = json.loads(protocol.read_text())
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
