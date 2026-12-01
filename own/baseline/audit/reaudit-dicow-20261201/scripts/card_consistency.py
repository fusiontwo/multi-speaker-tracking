"""Re-audit 2026-12-01: run acceptance_test.rule_consistency (extracted by ast, no module side effects) on the current cards, with
readiness computed as status_levels.readiness does, (1) as the bindings stand now and (2) with DiCoW's scope_rows_sha256 re-bound
in memory only. Read-only; prints the problems."""
import ast, csv, json, re, sys
from pathlib import Path
base = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(base/'tools'))
src = (base/'tools/acceptance_test.py').read_text()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'rule_consistency')
ns = {'re': re}
exec(compile(ast.Module([fn], []), 'rule_consistency', 'exec'), ns)
import status_levels
frozen = json.loads((base/'research_baseline/BASELINES_FROZEN.json').read_bytes())
cond = {}
for row in csv.DictReader((base/'master_evaluation.csv').open()):
    cond.setdefault(row['condition_id'], []).append(row)
master_status = {c: '+'.join(sorted({x['status'] for x in part})) for c, part in cond.items()}
models = sorted({p[0]['model'] for p in cond.values()})
scope_ids = {m: [c for c, p in cond.items() if p[0]['model'] == m and status_levels.in_scope(m, p[0]['dataset'], p[0]['evaluation_condition'])] for m in status_levels.SCOPE}
cards = (base/'research_baseline/BASELINE_CARDS.md').read_text()
def run(label):
    ready = [m for m in models if status_levels.readiness(m, cond)[0]]
    ok, problems = ns['rule_consistency'](cards, ready, [m for m, b in frozen['baselines'].items() if b.get('ready') is True],
                                          {m: b['strict_pass'] for m, b in frozen['baselines'].items()}, master_status, scope_ids)
    print(label, 'ready', ready, 'consistency ok', ok, problems)
    print('  dicow readiness', status_levels.readiness('dicow', cond))
run('now:')
fp = status_levels.readiness('dicow', cond, fingerprint_only=True)
status_levels.REAUDIT['dicow'] = dict(status_levels.REAUDIT['dicow'], scope_rows_sha256=fp['scope_rows_sha256'])  # in memory only
run('re-bound (in memory):')
print('dicow PASS in master:', sum(1 for c, s in master_status.items() if c.startswith('dicow-') and s == 'PASS'), 'scope', len(scope_ids['dicow']),
      'scope PASS', sum(master_status[c] == 'PASS' for c in scope_ids['dicow']))
