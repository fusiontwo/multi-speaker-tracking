"""CPU audit of existing RTTMs, exported posteriors, allocation traces and the pinned card."""
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ART = BASE / '.artifacts'
EV = BASE / 'evidence/inputs'
FIELDS = ('DER_percent', 'SCA_percent', 'speaker_count_MAE')
TOL = (0.10, 0.10, 0.01)
SECTIONS = {'sdm': 'AMI Test SDM', 'ihm': 'AMI Test MHM', 'ali-far': 'AliMeeting Test Far',
            'ali-near': 'AliMeeting Test Near', 'nsf-sc': 'NOTSOFAR1 SC', 'nsf-mhm': 'NOTSOFAR1 MHM'}


def read(path):
    return json.loads(path.read_bytes())


def manifest(run):
    rows = [json.loads(line) for line in (run / 'audio.jsonl').read_text().splitlines()]
    result = {Path(row['audio_filepath']).stem: row for row in rows}
    assert len(result) == len(rows)
    return result


def segments(path, lo, hi):
    entries = []
    for line in path.read_text().splitlines():
        f = line.split()
        if f and f[0] == 'SPEAKER':
            start = float(f[3])
            left, right = max(lo, start), min(hi, start + float(f[4]))
            if left < right:
                entries.append((left, right, f[7]))
    return entries


def activity(events, edges):
    names = sorted({name for _, _, name in events})
    delta = np.zeros((len(edges), len(names)), dtype=int)
    if events:
        starts, ends, labels = zip(*events)
        cols = np.searchsorted(names, labels)
        np.add.at(delta, (np.searchsorted(edges, starts), cols), 1)
        np.add.at(delta, (np.searchsorted(edges, ends), cols), -1)
    return (delta.cumsum(axis=0)[:-1] > 0).astype(np.float64)


def meeting(row, hyp_path):
    lo, hi = row['offset'], row['offset'] + row['duration']
    ref = segments(Path(row['rttm_filepath']), lo, hi)
    hyp = segments(hyp_path, lo, hi)
    edges = np.unique([lo, hi, *(t for a, b, _ in ref + hyp for t in (a, b))])
    w = np.diff(edges)
    r, h = activity(ref, edges), activity(hyp, edges)
    common = (r.T * w) @ h
    matched = common[linear_sum_assignment(-common)].sum()
    reference = w @ r.sum(axis=1)
    errors = w @ np.maximum(r.sum(axis=1), h.sum(axis=1)) - matched
    return reference, errors, r.shape[1], h.shape[1]


def summarize_run(run, rows):
    per = {uid: meeting(row, run / 'rttm' / (uid + '.rttm')) for uid, row in rows.items()}
    ref, err, nr, nh = np.asarray(list(per.values())).T
    der = 100 * err.sum() / ref.sum()
    scores = (der, 100 * np.mean(nr == nh), np.mean(abs(nr - nh)))
    saved = read(run / 'score.json')
    np.testing.assert_allclose(scores, [saved[k] for k in FIELDS], atol=1e-8, rtol=0)
    return per, scores


def card(ch, latency):
    body = (ART / 'models/nemotron/README.md').read_text().split('#### ' + SECTIONS[ch] + '\n')[1].split('\n#')[0]
    line, = (l for l in body.splitlines() if '`Nemotron-3-Diarization`' in l and f' {latency} s ' in l)
    return tuple(map(float, re.findall(r'\*\*([\d.]+)\*\*', line)[-3:]))


def posterior_check(runs, rows, meetings):
    streams = []
    for run in runs:
        obj = torch.load(run / 'predictions.pt', weights_only=True, map_location='cpu', mmap=True)
        meta = obj['metadata']
        assert meta['output_subsampling_factor'] == 1
        ids = meta['recording_ids']
        assert len(ids) == len(set(ids)) == len(obj['predictions']) and set(ids) == rows.keys()
        streams.append(dict(zip(ids, obj['predictions'])))
    total = flips = outside = aligned_flips = 0
    time_frames = changed_activity_count = 0
    changed_counts = {}
    for uid, row in rows.items():
        x, y = (stream[uid][0].numpy() for stream in streams)
        assert x.shape == y.shape and row['offset'] == 0
        n = math.ceil(row['duration'] * 100)
        # The export may omit a partial last 10 ms frame. Exclude trailing batch padding.
        x, y = x[:n], y[:n]
        active_a, active_b = x > 0.5, y > 0.5
        cross = active_a != active_b
        overlap = active_a.T.astype(np.float64) @ active_b
        a_slots, b_slots = linear_sum_assignment(-overlap)
        aligned_flips += int(np.count_nonzero(active_a[:, a_slots] != active_b[:, b_slots]))
        time_frames += len(x)
        changed_activity_count += int(np.count_nonzero(active_a.sum(1) != active_b.sum(1)))
        # Adjacent bfloat16 values below and above 0.5 have different spacing.
        apart = ((x < 0.5 - 2**-9) | (x > 0.5 + 2**-8)) & ((y < 0.5 - 2**-9) | (y > 0.5 + 2**-8))
        total += cross.size
        flips += int(cross.sum())
        outside += int(np.count_nonzero(cross & apart))
        max_a, max_b = x.max(axis=0), y.max(axis=0)
        counts = tuple(int((m > 0.5).sum()) for m in (max_a, max_b))
        assert counts == tuple(p[uid][3] for p in meetings)
        if counts[0] != counts[1]:
            changed_counts[uid] = {'counts': counts, 'reference': meetings[0][uid][2],
                                   'maxima_on_flipped_tracks': [[float(a), float(b)] for a, b in zip(max_a, max_b)
                                                                 if (a > 0.5) != (b > 0.5)]}
    return dict(speaker_frames=total, flips=flips, pct_flips=100*flips/total,
                pct_flips_after_one_best_slot_permutation_per_meeting=100*aligned_flips/total,
                pct_time_frames_different_active_count=100*changed_activity_count/time_frames,
                pct_flips_both_beyond_adjacent_bf16=100*outside/flips, changed_counts=changed_counts)


def memory():
    out = {}
    for ch in ('sdm', 'ihm', 'ali-far', 'ali-near', 'nsf-sc'):
        trace = read(EV / f'nemotron-full-batch-features-nemo-official-cu13-{ch}-30.4-cu12.json')
        first = trace['managed']['result']['batches'][0]
        lengths = first['sample_lengths']
        b, longest = len(lengths), max(lengths)
        assert longest == first['padded_samples'] and lengths == sorted(lengths, reverse=True)
        cut = min(b, 36000*16000 // longest)
        assert [0, cut] == first['sub_batches_card'][0]
        frames = 1 + longest // 160
        parts = {'weights': 2*99_263_843, 'outer_audio': 4*b*longest, 'lengths': 8*b,
                 'mask': cut*longest, 'preemphasis': 4*cut*longest, 'padding': 4*cut*(longest+512),
                 'windowed': 4*cut*frames*512, 'complex': 8*cut*frames*257}
        hook_peak = sum(parts.values())/2**30
        # Four reference speakers in the first full AMI / AliMeeting batch.
        full = hook_peak + 4*4*b*frames/2**30 if ch != 'nsf-sc' else None
        out[ch] = dict(outer_rows=b, first_rows=cut, samples=longest, stft_frames=frames,
                       parts_gib={k: round(v/2**30,5) for k,v in parts.items()},
                       modeled_hook_gib=hook_peak, previous_hook_gib=first['card']['memory']['allocated_peak_gib'],
                       modeled_literal_gib=full)
    log = ART / 'logs/nemo-official-cu13-sdm-30.4-literal.log'
    out['literal_errors'] = [dict(line=i, message=s.split(' If reserved')[0]) for i,s in
                             enumerate(log.read_text().splitlines(), 1) if s.startswith('torch.OutOfMemoryError:')]
    return out


def paired_controls():
    root = ART / 'outputs/nemotron-equivalence-20261202'
    pairs = {}
    for official in sorted(root.glob('*-default')):
        name = official.name.removesuffix('-default')
        patch = root / (name + '-patch')
        a, b = (read(run / 'observer.json') for run in (official, patch))
        assert a['recording_ids'] == b['recording_ids']
        for x, y in zip(a['batches'], b['batches'], strict=True):
            assert x['rows'] == y['rows'] and x['feature_dtype'] == y['feature_dtype']
            assert not x['featurizer_forward_is_lean'] and y['featurizer_forward_is_lean']
        for uid in a['recording_ids']:
            rttm = Path('rttm') / (uid + '.rttm')
            assert (official / rttm).read_bytes() == (patch / rttm).read_bytes()
        assert read(official / 'score.json') == read(patch / 'score.json')
        cmp = read(root / f'compare-{name}-default-vs-patch.json')
        assert set(cmp['per_recording']) == set(a['recording_ids'])
        assert all(row['a']['sha256'] == row['b']['sha256'] and row['bitwise']
                   for row in cmp['per_recording'].values())
        pairs[name] = dict(recordings=len(a['recording_ids']), max_batch_dur=a['batches'][0]['max_batch_dur'])
    assert len(pairs) == 12
    return pairs


def main():
    result = dict(memory=memory(), checked_default_vs_patch_pairs=paired_controls(), conditions={}, dither={})
    conditions = read(EV / 'nemotron-paperfaithful-20261202.json')['conditions']
    counts = np.zeros((3, 3), dtype=int)
    strict = 0
    for c in conditions:
        ch, lat = c['channel'], c['latency']
        runs = [BASE / c[k]['run'] for k in ('A','B')]
        manifests = [manifest(r) for r in runs]
        rows, other = manifests
        assert rows.keys() == other.keys()
        for uid, row in rows.items():
            for key in ('duration','offset','rttm_filepath'):
                assert row[key] == other[uid][key]
            assert Path(row['audio_filepath']).resolve() == Path(other[uid]['audio_filepath']).resolve()
        per, scores = zip(*(summarize_run(r, m) for r, m in zip(runs, manifests)))
        target = card(ch, lat)
        np.testing.assert_equal(target, [c['paper'][k] for k in FIELDS])
        passed = np.abs(np.array(scores)-target) <= TOL
        both = passed.all(axis=0)
        for i, flag in enumerate([*passed, both]):
            counts[i] += [flag[0], flag[1], flag.all()]
        in_scope = ch in ('sdm','ali-far')
        strict += int(in_scope and both.all())
        out = dict(recordings=len(rows), card=target, A=scores[0], B=scores[1],
                   both_pass_DER_SCA_MAE=bool(both.all()))
        if in_scope:
            ref_s = sum(v[0] for v in per[0].values())
            contributions = {u: 100*(per[0][u][1]-per[1][u][1])/ref_s for u in rows}
            top = sorted(rows, key=lambda u: -abs(contributions[u]))[:2]
            out['largest_meeting_contributions_to_A_minus_B_pp'] = {u: contributions[u] for u in top}
            if lat != '30.4':
                out['posterior'] = posterior_check(runs, rows, per)
        result['conditions'][f'{ch}/{lat}'] = out
    assert len(result['conditions']) == 24
    result['pass_counts_DER_SCA_joint_including_MAE'] = dict(zip(('A','B','both'), counts.tolist()))
    result['strict_scope_joint_numerical_passes_out_of_8'] = strict
    for seed in range(3):
        run = ART / f'outputs/nemotron-lowlat-dither-20261202/seed-{seed}'
        _, scores = summarize_run(run, manifest(run))
        result['dither'][seed] = scores
    return result


if __name__ == '__main__':
    print(json.dumps(main(), indent=1, allow_nan=False))
