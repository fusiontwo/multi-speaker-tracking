"""Qualified long-session NSD adapter using released author components.

The standalone released NSD decoder supports four enrolled identities. Here its
800-frame/100-hop windows are combined with DCF's active-speaker/top-four rule
and identity-indexed overlap aggregation. This combination is NOT a released
RTM decoder. The checkpoint is the NSD branch of SC DCF-DS, not verified RTM.
Padding comes from the author's real training i-vector bank, never fake vectors.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from evaluation.io import digest, write_jsonl

BANK = 'vendor/nsd_ms2s/exp/nnet3_recipe_ivector/ivectors_chime7_train_array_Oracle/ivectors_spk.txt'


def window_starts(total, width=800, hop=100):
    """Literal standalone author window enumeration, including duplicate tail."""
    if total < width or not 0 < hop <= width:
        raise ValueError('Need at least one complete window and 0 < hop <= width')
    starts = []
    current = 0
    while current < total:
        if current + width <= total:
            starts.append(current)
            current += hop
        else:
            starts.append(total - width)
            current += width
    return starts


def select_speakers(activity, slots=4):
    """DCF process_spk_num and top-four selection, before overlap removal."""
    if activity.ndim != 2 or not np.isfinite(activity).all() or np.any((activity < 0) | (activity > 1)):
        raise ValueError('Need finite speaker-time probabilities')
    total = activity.sum(axis=1)
    active = np.flatnonzero(total)
    return np.argsort(total)[-slots:] if len(active) > slots else active


def identity_overlap_mean(probabilities, starts, identities, total, speakers):
    """DCF selected-identity denominator; retain coverage for structural zeros.

Negative slot IDs denote real training-bank padding and are discarded, as in
the author decoder. Unselected identities receive a structural zero, not a
measured neural silence probability. Both coverage arrays expose that limit.
"""
    p = np.asarray(probabilities)
    ids = np.asarray(identities)
    if p.ndim != 3 or ids.shape != p.shape[:2] or len(starts) != len(p):
        raise ValueError('Window/identity shapes disagree')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Need finite probabilities')
    if np.any(ids >= speakers) or np.any(ids < -1):
        raise ValueError('Invalid global identity')
    sums = np.zeros((speakers, total), np.float64)
    counts = np.zeros((speakers, total), np.int32)
    windows = np.zeros(total, np.int32)
    for values, start, local in zip(p, starts, ids):
        stop = start + p.shape[-1]
        if not isinstance(start, (int, np.integer)) or not 0 <= start < stop <= total:
            raise ValueError('Invalid interval')
        valid = local[local >= 0]
        if len(set(valid)) != len(valid):
            raise ValueError('Repeated identity within window')
        windows[start:stop] += 1
        for track, identity in zip(values, local):
            if identity >= 0:
                sums[identity, start:stop] += track
                counts[identity, start:stop] += 1
    if not windows.all():
        raise ValueError('Uncovered acoustic frames')
    mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return mean, counts, windows


def binary_segments(activity, speakers, boundaries):
    if activity.dtype != np.bool_ or activity.shape != (len(speakers), len(boundaries)-1):
        raise ValueError('Boolean activity / boundaries mismatch')
    if not np.all(np.diff(boundaries) > 0):
        raise ValueError('Non-increasing times')
    segments = []
    for speaker, track in zip(speakers, activity):
        edge = np.diff(np.pad(track.astype(np.int8), (1, 1)))
        for first, last in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
            segments.append(dict(speaker=str(speaker), start=float(boundaries[first]), end=float(boundaries[last])))
    return segments


def main():
    import kaldiio
    p = argparse.ArgumentParser()
    p.add_argument('--frontend', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--bank', default=BANK)
    p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args()
    begin = time.perf_counter()
    frontend = Path(a.frontend)
    meta = json.loads((frontend/'metadata.json').read_text())
    x = np.load(frontend/'features.npz')
    speakers = meta['speakers']
    if meta['fbank_provenance']['frame_shift_ms'] != 10 or meta['dataset'] != 'libricss':
        raise ValueError('This declared experiment uses LibriCSS/10ms only; review bank leakage before other datasets')
    with kaldiio.ReadHelper(f'ark:{a.bank}') as reader:
        bank_items = list(reader)
    bank_names = [key for key, _ in bank_items]
    bank = np.stack([value for _, value in bank_items])
    # This author text archive serializes each vector as a one-row matrix.
    if bank.ndim == 3 and bank.shape[1:] == (1, 100):
        bank = bank[:, 0, :]
    if bank.ndim != 2 or bank.shape[1] != 100 or not np.isfinite(bank).all():
        raise ValueError('Invalid real training i-vectors')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    N = len(x['fbank'])
    starts = window_starts(N)
    rng = np.random.RandomState(a.seed)
    inputs, embeddings, priors, identities, padding = [], [], [], [], []
    for start in starts:
        prior = x['initial_activity'][:, start:start+800].copy()
        selected = select_speakers(prior)
        chosen = rng.choice(len(bank), 4-len(selected), replace=False)
        embeddings.append(np.concatenate([x['ivectors'][selected], bank[chosen]]))
        prior[:, prior.sum(axis=0) >= 2] = 0
        priors.append(np.concatenate([prior[selected], np.zeros((len(chosen), 800), np.float32)]))
        inputs.append(x['fbank'][start:start+800].T)
        identities.append(list(selected) + [-1]*len(chosen))
        padding.append([bank_names[i] for i in chosen])
    ids = np.asarray(identities, dtype=np.int64)
    times = np.stack([x['decision_times_seconds'][i:i+800] for i in starts])
    np.savez_compressed(out/'windows.npz', fbank=np.stack(inputs), ivectors=np.stack(embeddings),
                        initial_activity=np.stack(priors))
    labels = [[speakers[i] if i >= 0 else f'padding_slot_{j}' for j, i in enumerate(row)] for row in ids]
    protocol = dict(window_length_frames=800, hop_frames=100, threshold=.5,
        selection='DCF active identities, top four by prior frame sum if >4; selection precedes overlap removal',
        tail='NSD window enumeration; selection uses actual last-window extent, correcting DCF cur_frame/start inconsistency',
        padding='Original CHiME7 training i-vectors; discarded before session aggregation',
        padding_bank_path=a.bank, padding_bank_sha256=digest(a.bank), padding_bank_identifiers=padding,
        prior_overlap_policy='remove', selection_coverage='Zero probability when identity is unselected is structural gating',
        status='qualified_combination_of_author_components_not_released_RTM_decoder',
        checkpoint_limit='NSD branch in SC DCF-DS checkpoint; standalone RTM training history unverified', seed=a.seed)
    wm = dict(meta, window_speaker_ids=labels, frame_times_seconds=times.tolist(),
              window_starts_frames=starts, global_slot_indices=ids.tolist(), protocol=protocol)
    (out/'windows.json').write_text(json.dumps(wm))
    command = ['.venv-gpu/bin/python', '-m', 'baselines.mca_dcf_ds.run', 'nsd', '--inputs', str(out/'windows.npz'),
               '--metadata', str(out/'windows.json'), '--output', str(out/'probabilities.npz'), '--seed', str(a.seed)]
    (out/'command.json').write_text(json.dumps(command, indent=2))
    with (out/'inference.log').open('w') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    info = json.loads((out/'probabilities.npz.json').read_text())
    probabilities, coverage, window_coverage = identity_overlap_mean(
        np.load(out/'probabilities.npz')['activity'], starts, ids, N, len(speakers))
    boundaries = np.arange(N+1)*.01
    np.savez_compressed(out/'stitched.npz', activity=probabilities, speaker_coverage=coverage,
                        window_coverage=window_coverage, boundaries_seconds=boundaries)
    elapsed = time.perf_counter()-begin
    pred = dict(dataset=meta['dataset'], session=meta['session'], recording=meta['recording'],
        baseline='SC_initialized_NSD_qualified_component', run_id=out.name, status='completed',
        conditioning=meta['conditioning'], checkpoint_sha256=info['checkpoint_sha256'],
        segments=binary_segments(probabilities > .5, speakers, boundaries),
        runtime_seconds=elapsed, model_seconds=info['runtime_seconds'],
        peak_gpu_allocated_bytes=info['peak_gpu_allocated_bytes'], protocol=protocol,
        experiment_profile='Estimated initialization; qualified NSD component, not independently trained RTM or full MCA',
        cost_scope='window assembly + model subprocess/load + inference + stitch; frontend separate; excludes scoring')
    write_jsonl(out/'predictions.jsonl', [pred])
    summary = dict(prediction=pred, speakers=speakers, windows=len(starts), frames=N,
        frontend_seconds=meta['wall_seconds'], frontend_metadata_sha256=digest(frontend/'metadata.json'),
        source_hashes={name:digest(name) for name in [__file__,
            'vendor/nsd_ms2s/local/decode_MULTI_SE_MA_MSE_S2S_CH_fusion.py',
            'vendor/dcf_ds/local_gb/decode_dcfds_taslp_os.py']})
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(status='completed_qualified_component', windows=len(starts), seconds=elapsed)), flush=True)


if __name__ == '__main__':
    main()
