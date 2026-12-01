"""Re-audit SPATEX Strict 2026-12-01, step 4 (CPU): run_testsets tables of A and B.

run_testsets was run with the README command (no --detailed), so no per-scene file exists for the table metrics; this step
checks the evaluator's own tables, the final 'Test:' line of each log, the record, A vs B, and inside/outside against the
master-table published values with tools/results.py registered_tolerance (imported, not re-typed).
Usage: python3 a04_tables.py OUT_JSON
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
O = Path('/home/yereum/speech-official-XyMSS1/outputs/spatex-strict-20261201')
sys.path.insert(0, str(BASE / 'tools'))


def registered_tolerance(model, metric):
    # Executed from the source text of tools/results.py (that module runs its whole pipeline on import).
    src = (BASE / 'tools/results.py').read_text()
    start = src.index('def registered_tolerance(')
    end = src.index('\ndef ', start + 10)
    ns = {}
    exec(src[start:end], ns)
    return ns['registered_tolerance'](model, metric)


def table(path):
    lines = [l for l in path.read_text().splitlines() if l and not l.startswith('#')]
    head, row = lines[0].split(), lines[1].split()
    assert head[0] == 'model' and row[0] == 'spatex_variable'
    return {k: float(v) for k, v in zip(head[1:], row[1:])}


def log_final(path):
    out = []
    for line in path.read_text().splitlines():
        if line.startswith('Test: signal_noise_ratio='):
            out.append({k: float(v) for k, v in re.findall(r'(\w+)=([-\d.]+)', line)})
    return out


def main():
    rec = json.loads((BASE / 'evidence/inputs/spatex-strict-20261201.json').read_text())
    master = [r for r in csv.DictReader((BASE / 'master_evaluation.csv').open()) if r['model'] == 'spatex']
    res = dict(tables={}, A_equals_B={}, gate={})
    for inst in ('A', 'B'):
        logs = log_final(O / ('eval-' + inst) / 'run_testsets.log')
        logtext = (O / ('eval-' + inst) / 'run_testsets.log').read_text()
        res['tables'][inst] = dict(
            loaded=re.findall(r'Loaded pretrain weights from (\S+)', logtext),
            testsets=re.findall(r'SavedTSETestset: (\d+) samples from (\S+)', logtext),
            traceback='Traceback' in logtext)
        for i, subset in enumerate(('1_4ch_fixed', '3_var_match')):
            p = O / ('eval-' + inst) / 'run_testsets' / (subset + '.txt')
            t = table(p)
            recv = rec['evaluation'][inst]['run_testsets']['tables'][subset]['values']
            lf = logs[i]
            res['tables'][inst][subset] = dict(
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(), values=t,
                record_equal=all(abs(recv[k] - t[k]) < 1e-12 for k in t),
                log_final_line_consistent=all(abs(lf[k] - t[k]) <= 5.1e-5 for k in lf if k in t))
    for subset in ('1_4ch_fixed', '3_var_match'):
        a = (O / 'eval-A/run_testsets' / (subset + '.txt')).read_text().splitlines()
        b = (O / 'eval-B/run_testsets' / (subset + '.txt')).read_text().splitlines()
        res['A_equals_B'][subset] = dict(value_lines_equal=[l for l in a if not l.startswith('#')] == [l for l in b if not l.startswith('#')],
                                         header_lines_differ=[(x, y) for x, y in zip(a, b) if x != y])
    cond_subset = {'4ch fixed': '1_4ch_fixed', '2–8 matched': '3_var_match'}
    for r in master:
        if r['evaluation_condition'] not in cond_subset or r['metric'] not in res['tables']['A'][cond_subset[r['evaluation_condition']]]['values']:
            continue
        sub = cond_subset[r['evaluation_condition']]
        pub = float(r['published_score'])
        tol = registered_tolerance('spatex', r['metric'])
        vals = {i: res['tables'][i][sub]['values'][r['metric']] for i in ('A', 'B')}
        res['gate']['%s | %s' % (r['evaluation_condition'], r['metric'])] = dict(
            condition_id=r['condition_id'], published=pub, tolerance=tol, A=vals['A'], B=vals['B'],
            diff_A=vals['A'] - pub, diff_B=vals['B'] - pub,
            inside_A=None if tol is None else abs(vals['A'] - pub) <= tol, inside_B=None if tol is None else abs(vals['B'] - pub) <= tol,
            master_allowed_tolerance_column=r['allowed_tolerance'])
    # the DOA / Figure-2 metrics of the same master rows, for the tolerance column
    res['tolerances_all_spatex_scope_metrics'] = {
        '%s | %s' % (r['evaluation_condition'], r['metric']): registered_tolerance('spatex', r['metric'])
        for r in master if r['condition_id'] in ('spatex-17bb419231e73579', 'spatex-6d9b1c1a7c521169', 'spatex-18c7b341d8772d86',
                                                 'spatex-48b93757a3b2f5aa', 'spatex-1ae8bb6c607b5a19')}
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(dict(tables={i: {k: v for k, v in res['tables'][i].items() if k in ('loaded', 'testsets', 'traceback')} | {
        s: dict(record_equal=res['tables'][i][s]['record_equal'], log=res['tables'][i][s]['log_final_line_consistent'])
        for s in ('1_4ch_fixed', '3_var_match')} for i in ('A', 'B')}, A_equals_B=res['A_equals_B'], gate=res['gate'],
        tol=res['tolerances_all_spatex_scope_metrics']), indent=1))


if __name__ == '__main__':
    main()
