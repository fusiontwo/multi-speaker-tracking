"""Independent recomputation of PASS verdicts from a SNAPSHOT of master_evaluation.csv.

Reads only the snapshot copy given on the command line. Uses exact decimal arithmetic on the
CSV strings, and the tolerances registered in PROTOCOL.md line 3 (0.10 for %-point and dB/degree
metrics, 0.01 for unit-interval metrics) plus README's "0.01 for MAE" (speaker-count MAE).
Writes nothing except its own JSON/CSV outputs under audit/machinery/.
"""
import csv
import json
import sys
from collections import defaultdict, Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

snap = Path(sys.argv[1])
out = Path(sys.argv[2])
rows = list(csv.DictReader(snap.open(newline='')))

def dec(s):
    if s in ('', None, 'None'):
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        raise SystemExit(f'non-numeric value {s!r}')

PCT = {'tcpWER_percent', 'cpWER_percent', 'CER_percent', 'cpCER_percent', 'delta_cp_pp', 'SCA_percent',
       'Acc10_percent', 'content_accuracy', 'emotion_accuracy', 'gender_accuracy', 'ROUGE-L', 'Pres_at_5_percent'}
DB = {'reference_scale_invariant_signal_noise_ratio_i', 'reference_signal_noise_ratio_i', 'Figure2_reference_SI_SNRi_dB',
      'SDR_dB', 'SI_SDR_dB', 'SDR_dB_within_mix_std', 'SI_SDR_dB_within_mix_std'}
DEG = {'MAE_deg', 'DOA_drift_deg'}
UNIT = {'stoi', 'eSTOI', 'eSTOI_within_mix_std'}

def my_tolerance(model, metric):
    if metric.startswith('DER_') or metric in PCT or metric in DB or metric in DEG:
        return Decimal('0.10')
    if metric in UNIT or metric == 'speaker_count_MAE':
        return Decimal('0.01')
    if model == 'arraydps' and metric.startswith('PESQ'):
        return Decimal('0.01')
    return None  # not registered in PROTOCOL.md (e.g. delta_IPD/ITD/ILD, pesq_nb)

units = defaultdict(list)
dups = Counter()
for r in rows:
    units[r['condition_id']].append(r)
    dups[(r['condition_id'], r['metric'])] += 1
report = dict(snapshot=str(snap), metric_rows=len(rows), units=len(units),
              duplicate_metric_rows=[list(k) for k, v in dups.items() if v > 1],
              tolerance_disagreements=[], pass_but_numeric_fail=[], numeric_pass_but_not_pass=[],
              boundary_cases=[], a_equals_b_in_pass=[], status_inconsistent_within_unit=[],
              stored_flag_disagreements=[], stored_absdiff_disagreements=[])
recomputed = {}
for cid, group in units.items():
    statuses = {r['status'] for r in group}
    if len(statuses) != 1:
        report['status_inconsistent_within_unit'].append([cid, sorted(statuses)])
    status = group[0]['status']
    ok_all = True
    reasons = []
    for r in group:
        tol = my_tolerance(r['model'], r['metric'])
        stored = dec(r['allowed_tolerance'])
        if (tol is None) != (stored is None) or (tol is not None and tol != stored):
            report['tolerance_disagreements'].append([cid, r['model'], r['dataset'], r['evaluation_condition'], r['metric'],
                                                     str(stored), str(tol)])
        pub, a, b = dec(r['published_score']), dec(r['environment_a_score']), dec(r['environment_b_score'])
        for side, val, flag, absd in (('A', a, r['within_tolerance_a'], r['absolute_difference_a']),
                                      ('B', b, r['within_tolerance_b'], r['absolute_difference_b'])):
            if val is None or pub is None:
                within = None
            else:
                d = abs(val - pub)
                within = None if tol is None else d <= tol
                if tol is not None and abs(d - tol) < Decimal('1e-6'):
                    report['boundary_cases'].append([cid, r['metric'], side, str(val), str(pub)])
                if absd not in ('', None) and Decimal(absd) != d:
                    report['stored_absdiff_disagreements'].append([cid, r['metric'], side, absd, str(d)])
                # the stored flag is computed with float arithmetic in tools/results.py add()
                fl = abs(float(val) - float(pub)) <= float(tol) if tol is not None else None
                if fl != within:
                    report['boundary_cases'].append([cid, r['metric'], side, 'float/decimal differ', str(val), str(pub)])
            stored_flag = None if flag in ('', None) else flag == 'True'
            if stored_flag != within:
                report['stored_flag_disagreements'].append([cid, r['model'], r['dataset'], r['evaluation_condition'],
                                                           r['metric'], side, flag, str(within)])
            if within is not True:
                ok_all = False
                reasons.append(f"{r['metric']} {side}: pub={pub} val={val} tol={tol}")
    recomputed[cid] = ok_all
    key = [cid, group[0]['model'], group[0]['checkpoint_key'][:12], group[0]['dataset'], group[0]['evaluation_condition'], status]
    if status == 'PASS' and not ok_all:
        report['pass_but_numeric_fail'].append(key + [reasons])
    if status != 'PASS' and ok_all:
        report['numeric_pass_but_not_pass'].append(key + [[(r['metric'], r['published_score'], r['environment_a_score'],
                                                            r['environment_b_score']) for r in group]])
    if status == 'PASS':
        for r in group:
            if r['environment_a_score'] == r['environment_b_score']:
                report['a_equals_b_in_pass'].append(key + [r['metric'], r['environment_a_score']])
per_model = defaultdict(Counter)
for cid, group in units.items():
    per_model[group[0]['model']][group[0]['status']] += 1
report['units_per_model_status'] = {m: dict(c) for m, c in sorted(per_model.items())}
report['recomputed_numeric_pass_per_model'] = dict(Counter(units[c][0]['model'] for c, ok in recomputed.items() if ok))
report['stored_pass_per_model'] = dict(Counter(g[0]['model'] for g in units.values() if g[0]['status'] == 'PASS'))
out.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str) + '\n')
for k, v in report.items():
    if isinstance(v, list):
        print(f'{k}: {len(v)}')
        for item in v[:60]:
            print('   ', item)
    else:
        print(k, v)
