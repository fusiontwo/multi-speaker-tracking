"""Four-level status of the 149 registered conditions, derived from master_evaluation.csv without changing it.

* functional: the official code and released weights produced every registered metric on the full split in the first environment;
* numerical: every registered metric is inside the registered tolerance (first environment, and the independent one when it exists);
* strict: the existing strict criterion (status PASS: official data, protocol, both environments);
* the model column `baseline_ready` is computed, never written by hand (readiness() below; independent audit remediation
  2026-11-28, repaired after the verifier re-audit of 23:18).

    python tools/status_levels.py
    python tools/status_levels.py --fingerprint MODEL   # the binding an independent re-auditor records in audit/REAUDIT.json

audit/REAUDIT.json format (written only by an independent re-auditor, never by the implementing session):
    {"models": {"<model>": {"verdict": "VERIFIED", "auditor": "...", "date": "YYYY-MM-DD HH:MM", "report": "audit/...",
                            "scope_rows_sha256": "...", "scope_entry_sha256": "...", "verdict_code_sha256": {"tools/...": "..."}}}}
The three bindings are what --fingerprint prints at audit time: the SHA-256 of every master_evaluation.csv row of the model (the
fields in ROW_FIELDS, in and out of scope), of the model's entry in research_baseline/approved_scope.json, and of each file of
the verdict code (VERDICT_CODE). A VERIFIED entry counts only while all three still equal the current values, so any later change
of a result, of the scope or of the code that computes verdicts invalidates it and needs a new re-audit.
"""
import csv
from collections import Counter, OrderedDict, defaultdict
import hashlib
import json
from pathlib import Path
import sys

base = Path(__file__).resolve().parents[1]

SCOPE = json.loads((base/'research_baseline/approved_scope.json').read_text())['models']
REAUDIT_PATH = base/'audit/REAUDIT.json'
REAUDIT = json.loads(REAUDIT_PATH.read_text())['models'] if REAUDIT_PATH.is_file() else {}


ROW_FIELDS = ('condition_id', 'dataset', 'evaluation_condition', 'metric', 'published_score', 'environment_a_score', 'environment_b_score',
              'status', 'audit_verdict', 'evidence_path')
VERDICT_CODE = ('tools/results.py', 'tools/master_evaluation.py', 'tools/status_levels.py', 'tools/acceptance_test.py',
                'tools/publish_protocol_audit.py')


def in_scope(model, dataset, condition):
    """True when the condition belongs to MODEL's approved scope: its dataset starts with one of the scope's dataset prefixes and no
    withdrawn entry matches it. A withdrawn entry matches a condition when its dataset starts with one of the entry's prefixes and
    the entry's 'condition' (if given) is a substring of the condition; readiness() checks that every withdrawal is valid."""
    entry = SCOPE.get(model)
    if not entry or not dataset.startswith(tuple(entry.get('datasets') or ('\0',))):
        return False
    return not any(dataset.startswith(tuple(w.get('datasets') or ('\0',))) and w.get('condition', '') in condition
                   for w in entry.get('withdrawn', []))


def readiness(model, conditions, fingerprint_only=False):
    """(ready, basis). READY needs every one of:
    - a scope with at least one dataset prefix, each prefix matching at least one condition of MODEL (a typo matches nothing);
    - every withdrawn entry matching at least one condition, with a final verdict (not PASS, not PROVISIONAL: a condition awaiting
      evidence cannot be taken out of the scope) that every condition it matches carries as master status or audit_verdict;
    - at least one condition in scope and every one PASS on every metric row;
    - an audit/REAUDIT.json entry with verdict VERIFIED whose three bindings equal the current ones (module docstring).
    With fingerprint_only=True it returns the current bindings instead (for the re-auditor)."""
    entry = SCOPE.get(model) or {}
    mine = [part for part in conditions.values() if part[0]['model'] == model]
    def fingerprint():
        rows = sorted(json.dumps({k: r.get(k) for k in ROW_FIELDS}, sort_keys=True) for part in mine for r in part)
        digest = lambda data: hashlib.sha256(data).hexdigest()
        return dict(scope_rows_sha256=digest('\n'.join(rows).encode()), scope_entry_sha256=digest(json.dumps(entry, sort_keys=True).encode()),
                    verdict_code_sha256={f: digest((base/f).read_bytes()) for f in VERDICT_CODE})
    if fingerprint_only:
        return fingerprint()
    problems = [] if entry.get('datasets') else ['no approved scope']
    for prefix in entry.get('datasets') or []:
        if not any(part[0]['dataset'].startswith(prefix) for part in mine):
            problems.append(f'scope prefix {prefix!r} matches no condition')
    for w in entry.get('withdrawn', []):
        hit = [part for part in mine if part[0]['dataset'].startswith(tuple(w.get('datasets') or ('\0',)))
               and w.get('condition', '') in part[0]['evaluation_condition']]
        label = f"withdrawn {w.get('datasets')} {w.get('condition', '(whole dataset)')!r} ({w.get('verdict')})"
        if not hit:
            problems.append(f'{label} matches no condition')
        if w.get('verdict') in (None, '', 'PASS', 'PROVISIONAL'):
            problems.append(f'{label}: only a final non-PASS verdict may leave the scope')
        wrong = [part[0]['condition_id'] for part in hit if w.get('verdict') not in {r['status'] for r in part} | {r.get('audit_verdict') for r in part}]
        if wrong:
            problems.append(f'{label}: verdict not carried by {len(wrong)} matched condition(s) in the master table, e.g. {wrong[0]}')
    scoped = [part for part in mine if in_scope(model, part[0]['dataset'], part[0]['evaluation_condition'])]
    statuses = Counter('+'.join(sorted({r['status'] for r in part})) for part in scoped)
    reaudit = REAUDIT.get(model, {})
    keys = ('scope_rows_sha256', 'scope_entry_sha256', 'verdict_code_sha256')
    audited = reaudit.get('verdict') == 'VERIFIED' and all(reaudit.get(k) for k in keys)
    if reaudit.get('verdict') == 'VERIFIED' and not audited:
        verdict = 'VERIFIED but not bound to what was audited (no fingerprint): void'
    elif audited and any(reaudit[k] != v for k, v in fingerprint().items()):
        audited, verdict = False, 'VERIFIED but stale: results, scope or verdict code changed since the re-audit'
    else:
        verdict = reaudit.get('verdict', 'pending')
    ready = not problems and bool(scoped) and set(statuses) == {'PASS'} and audited
    basis = (f"approved scope {len(scoped)} conditions: " + (', '.join(f'{n} {s}' for s, n in sorted(statuses.items())) or 'none')
             + f"; independent re-audit: {verdict}" + (f"; scope problems: {'; '.join(problems)}" if problems else ''))
    return ready, basis


def main():
    rows = list(csv.DictReader((base/'master_evaluation.csv').open()))
    conditions = OrderedDict()
    for row in rows:
        conditions.setdefault(row['condition_id'], []).append(row)
    if '--fingerprint' in sys.argv:
        model = sys.argv[sys.argv.index('--fingerprint')+1]
        print(json.dumps(readiness(model, conditions, fingerprint_only=True), indent=1, sort_keys=True))
        return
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
