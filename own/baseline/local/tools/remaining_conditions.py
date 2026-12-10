"""Write research_baseline/REMAINING_CONDITIONS.md: every condition of the zero-cost scope (evidence/free-scope-20261128.csv,
81 conditions) that is not Strict PASS in master_evaluation.csv, with its measured values, cause and resume command.

    python3 tools/remaining_conditions.py
"""
import csv
from collections import OrderedDict
from pathlib import Path
import time

base = Path(__file__).resolve().parents[1]
conditions = OrderedDict()
for row in csv.DictReader((base/'master_evaluation.csv').open()):
    conditions.setdefault(row['condition_id'], []).append(row)
free = {r['condition_id']: r for r in csv.DictReader((base/'evidence/free-scope-20261128.csv').open())}
audit = {r['condition_id']: r for r in csv.DictReader((base/'evidence/audit-classification-20261128.csv').open())}


def status(rows):
    found = {r['status'] for r in rows}
    return 'PASS' if found == {'PASS'} else 'MISMATCH' if 'MISMATCH' in found else sorted(found)[0]


def measured(rows):
    parts = []
    for r in rows:
        outside = [n for n, k in (('A', 'within_tolerance_a'), ('B', 'within_tolerance_b')) if r[k] == 'False']
        parts.append(f"{r['metric'].replace('_percent', '').replace('_', ' ')[:12]} {r['environment_a_score'][:7] or '-'}/"
                     f"{r['environment_b_score'][:7] or '-'} (paper {r['published_score']}{'; outside in '+'+'.join(outside) if outside else ''})")
    return '; '.join(parts)


RESUME = {'dicow': 'running (night-dicow-w1/w2, kept alive by recipes/dicow_watchdog.sh); after any stop: `python3 tools/reproduce.py dicow`',
          'nemotron': '`python3 tools/reproduce.py nemotron` re-runs both pinned stacks', 'community': '`python3 tools/reproduce.py community`',
          'lseend': '`python3 tools/reproduce.py lseend`', 'diarizen': '`python3 tools/reproduce.py diarizen`',
          'dixtral': '`python3 tools/reproduce.py dixtral`', 'phasecoder': 'none: needs the evaluated recording lists and the speech-frame rule'}
import sys
sys.path.insert(0, str(base/'tools'))
from dicow_official_checks import check_result


def official_check(row):
    """The direct official-implementation check on record for this DiCoW condition."""
    result = check_result(row['dataset'], row['evaluation_condition'])
    if result['evidence'] is None:
        return 'direct official-implementation check not run yet (queued after decoding)'
    return f"direct official-implementation check {'byte-identical' if result['identical'] else 'DIFFERS'} ({result['files'][0]}/{result['files'][1]} files, {Path(result['evidence']).name})"


groups = dict(failed=[], decoding=[], blocked=[])
scope = [k for k in conditions if free.get(k, {}).get('scope') == 'IN']
passing = sum(status(conditions[k]) == 'PASS' for k in scope)
for k in scope:
    rows, s = conditions[k], status(conditions[k])
    if s == 'PASS':
        continue
    model, label = rows[0]['model'], f"{rows[0]['dataset'][:28]} / {rows[0]['evaluation_condition'][:26]}"
    if s == 'MISMATCH':
        why = audit.get(k, {}).get('statement', '')
        groups['failed'].append(f"| `{k}` | {model} | {label} | {measured(rows)}{(' — '+why[:150]) if why else ''} | {RESUME[model]} |")
    elif model == 'dicow':
        groups['decoding'].append(f"| `{k}` | {model} | {label} | {s}: decoding, no blocker; {official_check(rows[0])}; "
                                  f"{measured(rows)} | {RESUME[model]} |")
    elif k == 'community-884baeb5e0ca68ce':
        groups['blocked'].append(f"| `{k}` | {model} | {label} | Ego4D licence requested by the user on 2026-11-28 (AWS keys by e-mail) | the user runs "
                                 "`! aws configure`; then download the 50 v1 validation clips and `av_val.json` with `.artifacts/env/ego4d-cli`; an Ego4D "
                                 "protocol for `recipes/community_benchmark.py` is not written yet |")
    else:
        groups['blocked'].append(f"| `{k}` | {model} | {label} | {s}: {free[k]['reason'][:150]} | {RESUME.get(model, 'none until the missing protocol is published')} |")
head = '| condition | model | dataset / condition | measured A/B and cause | resume |\n|---|---|---|---|---|'
text = (f"# Remaining conditions of the zero-cost scope (81), {time.strftime('%Y-%m-%d %H:%M')} KST\n\n"
        f"Strict PASS {passing} of 81; not passing {81 - passing}. Ceiling under the fixed criteria: 57 (58 with Ego4D).\n"
        "Counted from `master_evaluation.csv` by `tools/remaining_conditions.py`. Values are `first/independent installation`; "
        "tolerance 0.10 for percentages, 0.01 for MAE.\n\n"
        f"## Confirmed failures ({len(groups['failed'])}): no fix with an official basis\n{head}\n" + '\n'.join(groups['failed']) +
        f"\n\n## Still being decoded ({len(groups['decoding'])}): every DiCoW condition that is not yet Strict PASS\n{head}\n" + '\n'.join(groups['decoding']) +
        f"\n\n## Blocked by unpublished protocol, assets or access ({len(groups['blocked'])})\n{head}\n" + '\n'.join(groups['blocked']) + '\n')
(base/'research_baseline/REMAINING_CONDITIONS.md').write_text(text)
print(f'PASS {passing}/81', {k: len(v) for k, v in groups.items()})
