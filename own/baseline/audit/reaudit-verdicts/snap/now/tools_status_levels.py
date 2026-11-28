"""Four-level status of the 149 registered conditions, derived from master_evaluation.csv without changing it.

* functional: the official code and released weights produced every registered metric on the full split in the first environment;
* numerical: every registered metric is inside the registered tolerance (first environment, and the independent one when it exists);
* strict: the existing strict criterion (status PASS: official data, protocol, both environments);
* the model column `baseline_ready` is computed (independent audit remediation 2026-11-28; it was a hand-written table that
  contradicted the cards): a model is ready only if research_baseline/approved_scope.json gives it a non-empty scope, every
  condition in that scope is PASS in master_evaluation.csv, and audit/REAUDIT.json records a passed independent re-audit for it.

    python tools/status_levels.py
"""
import csv
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

base = Path(__file__).resolve().parents[1]
import json

SCOPE = json.loads((base/'research_baseline/approved_scope.json').read_text())['models']
REAUDIT_PATH = base/'audit/REAUDIT.json'
REAUDIT = json.loads(REAUDIT_PATH.read_text())['models'] if REAUDIT_PATH.is_file() else {}


def in_scope(model, dataset, condition):
    entry = SCOPE.get(model)
    if not entry or not dataset.startswith(tuple(entry['datasets'] or ('\0',))):
        return False
    return not any(dataset.startswith(tuple(w['datasets'])) and w.get('condition', '') in condition for w in entry['withdrawn'])


def readiness(model, conditions):
    """(ready, basis) from the approved scope, the master statuses and the re-audit record."""
    scoped = [part for part in conditions.values() if part[0]['model'] == model and in_scope(model, part[0]['dataset'], part[0]['evaluation_condition'])]
    statuses = Counter('+'.join(sorted({r['status'] for r in part})) for part in scoped)
    reaudit = REAUDIT.get(model, {})
    ready = bool(scoped) and set(statuses) == {'PASS'} and reaudit.get('verdict') == 'VERIFIED'
    basis = (f"approved scope {len(scoped)} conditions: " + (', '.join(f'{n} {s}' for s, n in sorted(statuses.items())) or 'none')
             + f"; independent re-audit: {reaudit.get('verdict', 'pending')}")
    return ready, basis


def main():
    rows = list(csv.DictReader((base/'master_evaluation.csv').open()))
    conditions = OrderedDict()
    for row in rows:
        conditions.setdefault(row['condition_id'], []).append(row)
    table, detail = defaultdict(Counter), []
    for cid, part in conditions.items():
        model = part[0]['model']
        has = lambda key: all(r[key] not in ('', None) for r in part)
        first, second = has('environment_a_score'), has('environment_b_score')
        inside_a = first and all(r['within_tolerance_a'] == 'True' for r in part)
        inside_b = second and all(r['within_tolerance_b'] == 'True' for r in part)
        strict = {r['status'] for r in part} == {'PASS'}
        numerical = inside_a and (inside_b or not second)
        level = 'STRICT' if strict else 'NUMERICAL' if numerical else 'FUNCTIONAL' if first else 'NOT_MEASURED'
        table[model].update(total=1, functional=first, numerical=numerical, strict=strict, both_environments=first and second)
        detail.append(dict(condition_id=cid, model=model, dataset=part[0]['dataset'], condition=part[0]['evaluation_condition'], level=level,
                           strict_status='+'.join(sorted({r['status'] for r in part})), first_environment_measured=first,
                           independent_environment_measured=second, inside_tolerance_first=inside_a, inside_tolerance_independent=inside_b))
    out = base/'evidence/status-levels.csv'
    with out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    summary = base/'evidence/status-levels-by-model.csv'
    ready_models = 0
    with summary.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'conditions', 'functional', 'numerical', 'strict', 'strict_percent', 'baseline_ready', 'basis'])
        for model, c in table.items():
            ready = readiness(model, conditions)
            ready_models += ready[0]
            writer.writerow([model, c['total'], c['functional'], c['numerical'], c['strict'], f"{100*c['strict']/c['total']:.1f}", *ready])
            print(f"{model:11s} {c['total']:3d} functional {c['functional']:3d} numerical {c['numerical']:3d} strict {c['strict']:3d} ({100*c['strict']/c['total']:.1f}%) ready={ready[0]} | {ready[1]}")
    total = sum(c['strict'] for c in table.values())
    print('strict', total, '/', len(conditions), '| ready models', ready_models)


if __name__ == '__main__':
    main()
