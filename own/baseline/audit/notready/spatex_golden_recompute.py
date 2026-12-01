#!/usr/bin/env python3
"""Auditor's re-computation of the SPATEX per-scene comparison, aligned by sample ID (not by row position).

Golden: git -C src/spatex show 9f9f2b5:results/per_scene/pact_full/<subset>.csv (read-only git show).
Ours:   outputs/spatex-recovered-seed/<table>/<subset>/500/per_scene/seg_2s/<subset>/spatex_variable/per_sample.csv
Also checks: identical ID sets and order, duplicate IDs, per-scene n_valid_mics, sample_key, and paper Table 1 means.
"""
import csv
import io
import json
import statistics
import subprocess
import sys
from pathlib import Path

root = Path('/home/yereum/speech-official-XyMSS1')
src = root / 'src/spatex'
METRICS = {'reference_scale_invariant_signal_noise_ratio_i': 'SI-SNRi', 'reference_signal_noise_ratio_i': 'SNRi', 'pesq_nb': 'PESQ',
           'stoi': 'STOI', 'delta_IPD_mean': 'dIPD', 'delta_ITD_gccphat_mean': 'dITD', 'delta_ILD_mean': 'dILD'}


def git_show(rev_path):
    return subprocess.check_output(['git', '-C', str(src), 'show', rev_path], text=True)


out = {}
for csv_path in sorted((root / 'outputs/spatex-recovered-seed').glob('table-*/*/500/per_scene/seg_2s/*/spatex_variable/per_sample.csv')):
    rel = csv_path.relative_to(root / 'outputs/spatex-recovered-seed')
    table, subset = rel.parts[0], rel.parts[1]
    golden = list(csv.DictReader(io.StringIO(git_show(f'9f9f2b5:results/per_scene/pact_full/{subset}.csv'))))
    ours = list(csv.DictReader(csv_path.open()))
    gid = [g['sample_id'] for g in golden]
    oid = [o['sample_id'] for o in ours]
    e = dict(file=str(csv_path), mtime=csv_path.stat().st_mtime, n_golden=len(golden), n_ours=len(ours),
             ids_equal_set=set(gid) == set(oid), ids_same_order=gid == oid, dup_golden=len(gid) - len(set(gid)),
             dup_ours=len(oid) - len(set(oid)), columns_ours=list(ours[0].keys()), columns_golden=list(golden[0].keys()))
    gmap = {g['sample_id']: g for g in golden}
    omap = {o['sample_id']: o for o in ours}
    common = [i for i in gid if i in omap]
    e['common'] = len(common)
    e['valid_mics_equal_by_id'] = sum(gmap[i]['n_valid_mics'] == omap[i]['n_valid_mics'] for i in common)
    if 'sample_key' in ours[0]:
        e['sample_key_equal_by_id'] = sum(gmap[i]['sample_key'] == omap[i]['sample_key'] for i in common)
    if 'scene_id' in ours[0]:
        e['scene_id_equal_by_id'] = sum(gmap[i]['scene_id'] == omap[i]['scene_id'] for i in common)
    e['metrics'] = {}
    for col, name in METRICS.items():
        if col not in ours[0] or col not in golden[0]:
            continue
        g = [float(gmap[i][col]) for i in common]
        o = [float(omap[i][col]) for i in common]
        d = [b - a for a, b in zip(g, o)]
        ad = sorted(abs(x) for x in d)
        # control: what a misalignment would look like (shift by one scene)
        shifted = [abs(o[(k + 1) % len(o)] - g[k]) for k in range(len(g))]
        e['metrics'][name] = dict(ours_mean=statistics.mean(o), golden_mean=statistics.mean(g), mean_diff=statistics.mean(d),
                                  median_abs=statistics.median(ad), max_abs=ad[-1], within_0_1=sum(x <= 0.1 for x in ad),
                                  within_0_01=sum(x <= 0.01 for x in ad),
                                  exact_text=sum(gmap[i][col] == omap[i][col] for i in common),
                                  exact_float=sum(a == b for a, b in zip(g, o)),
                                  shifted_by_one_median_abs=statistics.median(shifted))
    out[f'{table}/{subset}'] = e
    print(f'{table}/{subset}: n={len(ours)} ids_set={e["ids_equal_set"]} same_order={e["ids_same_order"]} dups={e["dup_golden"]},{e["dup_ours"]} '
          f'mics_by_id={e["valid_mics_equal_by_id"]} key_by_id={e.get("sample_key_equal_by_id")} scene_by_id={e.get("scene_id_equal_by_id")}')
    for n, m in e['metrics'].items():
        print(f'   {n:7s} ours {m["ours_mean"]:.4f} gold {m["golden_mean"]:.4f} md {m["mean_diff"]:+.4f} med {m["median_abs"]:.4f} '
              f'max {m["max_abs"]:.3f} w0.1 {m["within_0_1"]} exact {m["exact_float"]} | shifted-by-one med {m["shifted_by_one_median_abs"]:.3f}')

# paper Table 1 as released in the same commit
t1 = git_show('9f9f2b5:results/table1.csv')
out['_table1_9f9f2b5'] = t1
print(t1)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
