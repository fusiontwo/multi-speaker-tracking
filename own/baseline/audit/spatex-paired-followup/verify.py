"""Recompute endpoints and exposure counts from the saved CPU run. Uses only the standard library."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def verify():
    fallback = read('result.json')
    assert fallback['steps_per_arm'] == 0 and min(fallback['projected_total_seconds'].values()) > 1140
    result = read('mini_result.json')
    scenes = read('scenes.json')
    gradients = read('gradients.json')
    meta = result['meta']
    assert not result['cuda_initialized'] and result['elapsed_seconds'] < 1200
    for key, name in [('mini_script_sha256', 'mini.py'), ('addendum_sha256', 'TIMING_ADDENDUM.md')]:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == result[key]
    assert meta == gradients['meta'] == scenes['meta']
    assert meta['affinity'] == [0, 1, 2] and meta['device'] == 'cpu'
    for key, name in [('script_sha256', 'run.py'), ('registration_sha256', 'PREREG.md')]:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == meta[key]
    assert len(gradients['known']) == 4 and scenes['speaker_pool_overlap'] == 0
    samples = scenes['scenes']['known'] + scenes['scenes']['heldout']
    assert len({row['mixture_sha256'] for row in samples}) == 8
    for row in samples:
        assert row['target0_exact'] and row['original_cue_exact'] and row['max_component_sum_error'] <= 1e-5
    for row in gradients['known']:
        assert set(row['cue_gt']) == {'00', '01', '10', '11'}
        for v in row['cue_gt'].values():
            assert v['fixed_cue_wave_max_diff'] == 0 and math.isfinite(v['loss'])
            assert all(math.isfinite(x) and x > 0 for x in v['grad_l2'].values())
        assert all(-1 <= x <= 1 for pair in row['gradient_cosines'].values() for x in pair.values())
    steps = result['steps_per_arm']
    projected = result['timing_assessed_at'] + 1.3 * (96 * max(result['inference_seconds']) +
                24 * max(result['update_seconds'])) + 60
    assert math.isclose(projected, result['projected_total_seconds']) and steps == (12 if projected <= 1140 else 0)
    if not steps:
        assert not result['complete'] and not result['evaluation'] and all(not v for v in result['train_log'].values())
        print('Verified controls and timing fallback; no trained endpoint.')
        return
    assert result['complete']
    exposure = {}
    for arm, trace in result['train_log'].items():
        assert len(trace) == steps
        counts = Counter()
        for j, row in enumerate(trace):
            assert row['step'] == row['adam_step'] == j + 1 and row['scene'] == j % 4
            assert row['seed'] == 8000 + j and math.isfinite(row['loss'])
            assert row['targets'] == ([0, 0] if arm == 'standard' else ([1, 0] if j//4 % 2 else [0, 1]))
            counts.update(row['targets'])
        exposure[arm] = counts
    endpoints = {}
    for arm, splits in result['evaluation'].items():
        endpoints[arm] = {}
        for split, data in splits.items():
            s = data['summary']
            rows = data['rows']
            assert [r['index'] for r in rows] == list(range(4))
            normal, switched, margins = [], [], []
            gains = [[], [], []]
            for r in rows:
                raw = [r['cues'][str(c)]['si_snr'] for c in range(3)]
                normal.append(raw[0][0] > raw[0][1])
                switched.append(raw[1][1] > raw[1][0])
                margins.append((raw[0][0]-raw[0][1])+(raw[1][1]-raw[1][0]))
                for c in range(3):
                    gains[c].append(raw[c][c] - r['mix_si_snr'][c])
            h = sum(a and b for a, b in zip(normal, switched))
            assert (s['normal'], s['switched'], s['joint']) == (sum(normal), sum(switched), h)
            assert math.isclose(s['interaction'], mean(margins), abs_tol=1e-10)
            for c in range(3):
                assert math.isclose(s[f'si_snri_{c}'], mean(gains[c]), abs_tol=1e-10)
            endpoints[arm][split] = [mean(margins), h, sum(normal), mean(gains[1]), mean(gains[0])]
    for split in ('known', 'heldout'):
        delta = [p-s for p, s in zip(endpoints['paired'][split], endpoints['standard'][split])]
        checks = [delta[0] >= 3, delta[1] >= 1, endpoints['paired'][split][2] >= 3, delta[3] >= 1, delta[4] >= -3]
        actual = result['contrasts'][split]
        assert [actual['criteria'][k] for k in ('interaction', 'joint', 'normal', 'gain1', 'retained0')] == checks
        assert actual['supportive'] == all(checks)
    print(json.dumps(dict(verified=True, steps_per_arm=steps, microbatch_targets=exposure,
                          elapsed_seconds=result['elapsed_seconds'], contrasts=result['contrasts']), indent=2))


if __name__ == '__main__':
    verify()
