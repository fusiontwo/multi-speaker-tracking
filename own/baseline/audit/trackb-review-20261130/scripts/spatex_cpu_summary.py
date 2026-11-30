"""Reviewer: summarise the CPU pinned-env numeric control: per-scene CSV means vs the evaluator's own table (aggregation)
and vs the registered GPU record (numeric effect of the GPU / torch 2.8 / AMP deviation)."""
import csv, json, sys
from pathlib import Path
AUD = Path('/home/yereum/proj/multi-speaker/own/baseline/audit/trackb-review-20261130/out')
rec = json.load(open('/home/yereum/proj/multi-speaker/own/baseline/evidence/inputs/spatex-trackb-20261130.json'))['metrics']
keys = ['reference_scale_invariant_signal_noise_ratio_i', 'reference_signal_noise_ratio_i', 'pesq_nb', 'stoi',
        'scale_invariant_signal_noise_ratio_i', 'signal_noise_ratio_i', 'delta_ILD_mean', 'delta_IPD_mean',
        'delta_ITD_gccphat_mean', 'n_valid_mics']
out = {}
for s in ('1_4ch_fixed', '3_var_match', '4_var_unmatch'):
    p = AUD / f'spatex-cpu-eval/exp-{s}/per_sample.csv'
    if not p.exists():
        out[s] = 'missing'; continue
    rows = list(csv.DictReader(open(p)))
    ids = sorted(int(r['sample_id']) for r in rows)
    t = [l.split() for l in (AUD / f'spatex-cpu-eval/metrics/{s}.txt').read_text().splitlines() if l and not l.startswith('#')]
    table = dict(zip(t[0][1:], map(float, t[1][1:])))
    res = dict(rows=len(rows), sample_ids_0_to_499=ids == list(range(500)))
    for k in keys:
        m = sum(float(r[k]) for r in rows) / len(rows)
        res[k] = dict(cpu_per_scene_mean=round(m, 6), cpu_evaluator_table=table.get(k),
                      aggregation_abs_dev=round(abs(m - table[k]), 7) if k in table else None,
                      registered_gpu=rec[s][k], cpu_minus_gpu=round(m - rec[s][k], 6))
    out[s] = res
print(json.dumps(out, indent=1)); (AUD / 'spatex-cpu-summary.json').write_text(json.dumps(out, indent=1))
