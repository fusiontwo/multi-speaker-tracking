"""Check both endpoints against the per-cue scores, then join on split and scene index."""
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parent / 'spatex-paired-followup'


def read(name):
    return json.loads((OUT/name).read_text())


def close(a, b):
    assert isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)


def main():
    result, limits = read('result.json'), read('resources.json')
    assert result['complete'] and result['steps_per_arm'] == 12 and not result['cuda_initialized']
    assert limits['child_exit'] == 0 and limits['guard_trigger'] is None and limits['elapsed_seconds'] < 3600
    assert limits['max_rss_kib'] <= 6*1024**2 and limits['affinity'] == [0, 1, 2]
    for name, sha in read('prior_hashes.json').items():
        assert hashlib.sha256((PRIOR/name).read_bytes()).hexdigest() == sha
    scenes = read('scenes.json')
    assert scenes == json.loads((PRIOR/'scenes.json').read_text())
    grads = read('gradients.json')['known']
    original = json.loads((PRIOR/'gradients.json').read_text())['known']
    assert len(grads) == len(original) == 4
    for observed, expected in zip(grads, original):
        for k in ('cue_gt', 'gradient_cosines'):
            assert observed[k] == expected[k]
    for arm in ('standard', 'paired'):
        log = result['train_log'][arm]
        assert len(log) == 12
        for i, r in enumerate(log):
            assert r['step'] == r['adam_step'] == i+1 and r['scene'] == i%4 and r['seed'] == 8000+i
            assert r['targets'] == ([0, 0] if arm == 'standard' else ([0, 1] if i//4%2 == 0 else [1, 0]))
            assert isfinite(r['loss'])
    joined = []
    for split, ids in scenes['scenes'].items():
        by_index = {r['index']: dict(split=split, index=r['index'], seed=r['sample_seed'], crop_start=r['crop_start'],
                                     crop_sha256=r['crop_sha256']) for r in ids}
        assert set(by_index) == set(range(4))
        for arm in ('initial', 'standard', 'paired'):
            data = result['evaluation'][arm][split]
            rows, summary = data['rows'], data['summary']
            assert [r['index'] for r in rows] == list(range(4))
            for r in rows:
                row = by_index[r['index']]
                cues, mix = r['cues'], r['mix_si_snr']
                assert set(cues) == {'0', '1', '2', 'zero'}
                if arm == 'initial':
                    row['mix_scores'] = mix
                assert row['mix_scores'] == mix
                for c, v in cues.items():
                    assert len(v['si_snr']) == 3 and len(v['si_snri']) == 3
                    for score, base, gain in zip(v['si_snr'], mix, v['si_snri']):
                        close(score - base, gain)
                    close(v['si_snr'][1] - v['si_snr'][0], v['pref1'])
                a, b = cues['0']['pref1'], cues['1']['pref1']
                close(r['interaction'], b-a)
                assert (r['normal'], r['switched'], r['joint']) == (a < 0, b > 0, a < 0 < b)
                for c in range(3):
                    s = cues[str(c)]['si_snr']
                    row[f'{arm}_best{c}'] = int(all(s[c] > s[j] for j in range(3) if j != c))
                    row[f'{arm}_gain{c}'] = cues[str(c)]['si_snri'][c]
                row[f'{arm}_D'] = b-a
                row[f'{arm}_normal'] = int(a < 0)
                row[f'{arm}_switched'] = int(b > 0)
                row[f'{arm}_joint'] = int(a < 0 < b)
            for c in range(3):
                close(mean(r[f'{arm}_gain{c}'] for r in by_index.values()), summary[f'si_snri_{c}'])
                assert sum(r[f'{arm}_best{c}'] for r in by_index.values()) == summary[f'best_of_three_{c}']
            close(mean(r[f'{arm}_D'] for r in by_index.values()), summary['interaction'])
            for k in ('normal', 'switched', 'joint'):
                assert sum(r[f'{arm}_{k}'] for r in by_index.values()) == summary[k]
            assert summary['zero_shared_joint'] == summary['zero_shared_interaction'] == 0

        for r in by_index.values():
            for k in ('D', 'joint', 'gain0', 'gain1'):
                r['delta_'+k] = r['paired_'+k] - r['standard_'+k]
        allrows = list(by_index.values())
        deltas = result['contrasts'][split]['paired_minus_standard']
        d = mean(r['delta_D'] for r in allrows)
        h = sum(r['delta_joint'] for r in allrows)
        n = sum(r['paired_normal'] for r in allrows)
        g0, g1 = (mean(r[f'delta_gain{c}'] for r in allrows) for c in (0, 1))
        close(d, deltas['interaction'])
        close(h, deltas['joint'])
        close(g0, deltas['si_snri_0'])
        close(g1, deltas['si_snri_1'])
        criteria = dict(interaction=d >= 3, joint=h >= 1, normal=n >= 3, gain1=g1 >= 1, retained0=g0 >= -3)
        assert criteria == result['contrasts'][split]['criteria']
        assert all(criteria.values()) == result['contrasts'][split]['supportive']
        for r in allrows:
            del r['mix_scores']
        joined.extend(allrows)
    with (OUT/'scene_join.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(joined[0]))
        writer.writeheader()
        writer.writerows(joined)
    print(json.dumps(result['contrasts'], indent=2))


if __name__ == '__main__':
    main()
