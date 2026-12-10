"""Summarise the SPATEX dITD diagnostic (CPU only; reads JSONL from ditd_diag.py, our GPU per-scene exports and the authors'
archived per-scene CSVs). Writes a JSON summary to --out.

Sections:
  metric_implementation: on fixed waveforms, pair lags of every implementation variant vs the official CPU float32 lag
  per_scene_three_way: per-scene dITD, CPU fp32 (pact.infer outputs) vs our GPU AMP export vs authors (where available)
  full_set_ours_vs_authors: all 500 scenes of the three subsets with authors' per-scene data: equal / differing, direction
  near_tie_population: fraction of scored pairs whose top-2 GCC-PHAT margin is below 1 % (output or target), per subset
  gpu_legs: if model-mode JSONL files exist (gpu-<precision>-b1-<subset>.jsonl), per-scene dITD vs the b8 AMP export
"""
import argparse
import csv
import glob
import io
import json
import os
import subprocess
from collections import Counter, defaultdict

import numpy as np

TREE = '/home/yereum/speech-official-XyMSS1/src/spatex'
EXPORT = '/home/yereum/speech-official-XyMSS1/outputs/spatex-official-20261202/eval-A/per_scene/seg_2s/%s/%s/per_sample.csv'
EXP = {'9ch_match': 'spatex_variable_budget9', '9ch_unmatch': 'spatex_variable_budget9',
       '10ch_match': 'spatex_variable_budget10', '10ch_unmatch': 'spatex_variable_budget10'}
AUTH = ('1_4ch_fixed', '3_var_match', '4_var_unmatch')
SUBSETS = ('1_4ch_fixed', '3_var_match', '4_var_unmatch', '9ch_match', '9ch_unmatch', '10ch_match', '10ch_unmatch')
VARIANTS = ('dev32', 'dev32_recomputed', 'np64', 'np32', 'sp64', 'abs64')


def authors(subset):
    txt = subprocess.run(['git', '-C', TREE, 'show', '9f9f2b5:results/per_scene/pact_full/%s.csv' % subset],
                         capture_output=True, text=True, check=True).stdout
    return {r['sample_id']: r for r in csv.DictReader(io.StringIO(txt))}


def export(subset):
    path = EXPORT % (subset, EXP.get(subset, 'spatex_variable'))
    return {r['sample_id']: r for r in csv.DictReader(open(path))}


def load(path):
    return [json.loads(x) for x in open(path)]


def lag_quantum(n_valid):
    p = n_valid * (n_valid - 1) // 2
    return 125.0 / p if p else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='/home/yereum/speech-official-XyMSS1/outputs/spatex-ditd-20261202')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res = {'metric_implementation': {}, 'per_scene_three_way': {}, 'full_set_ours_vs_authors': {},
           'near_tie_population': {}, 'gpu_legs': {}}
    # 1) metric implementation invariance + near-tie population on CPU fp32 outputs
    for s in SUBSETS:
        f = os.path.join(a.dir, 'cpu-fp32-pactinfer-%s.jsonl' % s)
        if not os.path.exists(f):
            continue
        rows = load(f)
        diff = Counter()
        n_pairs = 0
        ties = 0
        below = Counter()
        frac_scene = []
        for r in rows:
            nt = 0
            P = len(r['pairs'])
            for side in ('pred', 'tgt'):
                ref = r[side]['cpu32']
                n_pairs += len(ref) if side == 'pred' else 0
                for v in VARIANTS:
                    diff[(side, v)] += sum(int(x != y) for x, y in zip(ref, r[side][v]))
                ties += sum(r[side]['exact_ties_dev32'])
            for k in range(P):
                mp, mt = r['pred']['margin_np64'][k], r['tgt']['margin_np64'][k]
                for thr in (1e-4, 1e-3, 1e-2):
                    if min(mp, mt) < thr:
                        below[thr] += 1
                if min(mp, mt) < 1e-2:
                    nt += 1
            frac_scene.append(nt / P if P else 0.0)
        res['metric_implementation'][s] = {
            'scenes': len(rows), 'pairs': n_pairs,
            'lag_changes_vs_official_cpu32': {'%s/%s' % k: v for k, v in sorted(diff.items())},
            'exact_ties_at_max': ties}
        res['near_tie_population'][s] = {
            'source': 'CPU fp32 outputs (pact.infer, every 20th scene) and released targets',
            'scenes': len(rows), 'pairs': n_pairs,
            'pairs_min_margin_below': {str(k): v for k, v in sorted(below.items())},
            'mean_scene_fraction_below_1pct': float(np.mean(frac_scene)) if frac_scene else None,
            'flip_bound_us_1pct': 125.0 * float(np.mean(frac_scene)) if frac_scene else None}
        # three-way per scene
        ex = export(s)
        au = authors(s) if s in AUTH else None
        cnt = Counter()
        rows3 = []
        for r in rows:
            sid = r['sample_id']
            cpu = r['delta_ITD_gccphat_mean']
            gpu = float(ex[sid]['delta_ITD_gccphat_mean'])
            aut = float(au[sid]['delta_ITD_gccphat_mean']) if au else None
            q = lag_quantum(r['n_valid_mics'])
            cnt['cpu==gpu'] += int(abs(cpu - gpu) < 1e-3)
            if au:
                cnt['cpu==authors'] += int(abs(cpu - aut) < 1e-3)
                cnt['gpu==authors'] += int(abs(gpu - aut) < 1e-3)
            if abs(cpu - gpu) > 1e-3 or (au and (abs(cpu - aut) > 1e-3 or abs(gpu - aut) > 1e-3)):
                rows3.append({'sample_id': sid, 'n_valid_mics': r['n_valid_mics'], 'cpu_fp32': cpu, 'gpu_amp_b8': gpu,
                              'authors': aut, 'lag_quantum_us': q,
                              'min_pred_margin': min(r['pred']['margin_np64']) if r['pairs'] else None,
                              'min_tgt_margin': min(r['tgt']['margin_np64']) if r['pairs'] else None})
        res['per_scene_three_way'][s] = {'scenes': len(rows), 'counts_equal': dict(cnt), 'differing': rows3,
                                         'mean_cpu_fp32': float(np.mean([r['delta_ITD_gccphat_mean'] for r in rows])),
                                         'mean_gpu_amp_b8_same_scenes': float(np.mean(
                                             [float(ex[r['sample_id']]['delta_ITD_gccphat_mean']) for r in rows]))}
    # 2) full set ours (GPU AMP b8) vs authors
    for s in AUTH:
        ex, au = export(s), authors(s)
        d = []
        up = down = 0
        auth_zero_up = 0
        for sid in au:
            x, y = float(ex[sid]['delta_ITD_gccphat_mean']), float(au[sid]['delta_ITD_gccphat_mean'])
            q = lag_quantum(int(au[sid]['n_valid_mics']))
            if abs(x - y) > 1e-3:
                d.append({'sample_id': sid, 'n_valid_mics': int(au[sid]['n_valid_mics']), 'ours': x, 'authors': y,
                          'diff_in_lag_quanta': round((x - y) / q, 3)})
                up += int(x > y)
                down += int(x < y)
                auth_zero_up += int(x > y and y == 0.0)
        res['full_set_ours_vs_authors'][s] = {
            'scenes': len(au), 'equal': len(au) - len(d), 'differing': len(d), 'ours_higher': up, 'ours_lower': down,
            'ours_higher_where_authors_zero': auth_zero_up,
            'sum_diff_over_scenes_us': float(sum(r['ours'] - r['authors'] for r in d)),
            'mean_shift_us': float(sum(r['ours'] - r['authors'] for r in d) / len(au)),
            'all_differences_whole_lag_quanta': all(abs(r['diff_in_lag_quanta'] - round(r['diff_in_lag_quanta'])) < 1e-2
                                                    for r in d),
            'rows': d}
    # 3) GPU legs (model mode, batch 1)
    for f in sorted(glob.glob(os.path.join(a.dir, 'gpu-*-b1-*.jsonl'))):
        name = os.path.basename(f)[:-6]
        s = name.split('-b1-')[1]
        rows = load(f)
        ex = export(s)
        au = authors(s) if s in AUTH else None
        c = Counter()
        sums = defaultdict(float)
        impl = Counter()
        below = 0
        frac = []
        for r in rows:
            sid = r['sample_id']
            v = r['delta_ITD_gccphat_mean']
            e = float(ex[sid]['delta_ITD_gccphat_mean'])
            c['equal_b8_export'] += int(abs(v - e) < 1e-3)
            sums['b1'] += v
            sums['b8'] += e
            sums['si_absdiff_b8'] += abs(r['reference_scale_invariant_signal_noise_ratio_i'] -
                                         float(ex[sid]['reference_scale_invariant_signal_noise_ratio_i']))
            if au:
                c['equal_authors'] += int(abs(v - float(au[sid]['delta_ITD_gccphat_mean'])) < 1e-3)
                sums['authors'] += float(au[sid]['delta_ITD_gccphat_mean'])
                sums['si_absdiff_authors'] += abs(r['reference_scale_invariant_signal_noise_ratio_i'] - float(
                    au[sid]['reference_scale_invariant_signal_noise_ratio_i']))
            for side in ('pred', 'tgt'):
                for var in ('cpu32', 'np64', 'sp64', 'np32'):
                    if var in r[side]:
                        impl['%s/dev32_vs_%s' % (side, var)] += sum(int(x != y) for x, y in zip(r[side]['dev32'], r[side][var]))
                impl['%s/exact_ties' % side] += sum(r[side].get('exact_ties_dev32', []))
            P = len(r['pairs'])
            nt = sum(int(min(mp, mt) < 1e-2) for mp, mt in zip(r['pred']['margin_dev32'], r['tgt']['margin_dev32']))
            below += nt
            frac.append(nt / P if P else 0.0)
        n = len(rows)
        res['gpu_legs'][name] = {
            'scenes': n, 'counts': dict(c), 'mean_dITD_b1': sums['b1'] / n, 'mean_dITD_b8_export_same_scenes': sums['b8'] / n,
            'mean_dITD_authors_same_scenes': (sums['authors'] / n) if au else None,
            'mean_abs_ref_SI_SNRi_diff_vs_b8_export': sums['si_absdiff_b8'] / n,
            'mean_abs_ref_SI_SNRi_diff_vs_authors': (sums['si_absdiff_authors'] / n) if au else None,
            'lag_changes_cuda_vs_cpu_numpy_scipy': dict(impl),
            'pairs_min_margin_below_1pct': below, 'flip_bound_us_1pct': 125.0 * float(np.mean(frac))}
    json.dump(res, open(a.out, 'w'), indent=1)
    brief = {k: v for k, v in res.items() if k != 'per_scene_three_way'}
    for s in brief['full_set_ours_vs_authors'].values():
        s.pop('rows', None)
    print(json.dumps(brief, indent=1)[:6000])
    for s, v in res['per_scene_three_way'].items():
        print(s, v['counts_equal'], 'mean cpu %.4f gpu %.4f' % (v['mean_cpu_fp32'], v['mean_gpu_amp_b8_same_scenes']),
              'differing', [(r['sample_id'], r['cpu_fp32'], r['gpu_amp_b8'], r['authors']) for r in v['differing']])


if __name__ == '__main__':
    main()
