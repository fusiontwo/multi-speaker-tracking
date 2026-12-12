"""Regenerate the numbers of OVERNIGHT_REPORT.md from the files of record (no judgement here, only counting and copying).

    python3 tools/morning_report.py

Sources: master_evaluation.csv (status per condition), evidence/free-scope-20261128.csv (the fixed 81-condition zero-cost scope),
evidence/status-levels-by-model.csv (computed readiness, tools/status_levels.py), audit/REAUDIT.json, research_baseline/
BASELINES_FROZEN.json, and the GPU queue logs (step start/end lines). Writes the section between the two markers in
OVERNIGHT_REPORT.md; the hand-written sections stay as they are.
"""
import csv
import datetime as dt
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
rows = list(csv.DictReader((base/'master_evaluation.csv').open()))
free = {r['condition_id']: r['scope'] for r in csv.DictReader((base/'evidence/free-scope-20261128.csv').open())}
ready = {r['model']: (r['baseline_ready'] == 'True', r['basis']) for r in csv.DictReader((base/'evidence/status-levels-by-model.csv').open())}
reaudit = json.loads((base/'audit/REAUDIT.json').read_text())['models'] if (base/'audit/REAUDIT.json').is_file() else {}
frozen = json.loads((base/'research_baseline/BASELINES_FROZEN.json').read_text())
MODELS = ['community', 'dixtral', 'diarizen', 'dicow', 'nemotron', 'lseend', 'spatex', 'phasecoder']
NAMES = dict(community='pyannote Community-1', dixtral='Dixtral', diarizen='DiariZen s80-md / v2', dicow='DiCoW v3.3', nemotron='Nemotron 3',
             lseend='LS-EEND', spatex='SPATEX', phasecoder='PhaseCoder')

status = {}
first = {}
for r in rows:
    status.setdefault(r['condition_id'], set()).add(r['status'])
    first.setdefault(r['condition_id'], r)
cond_status = {c: ('PASS' if s == {'PASS'} else sorted(s - {'PASS'})[0]) for c, s in status.items()}
strict = sum(s == 'PASS' for s in cond_status.values())
strict_free = sum(s == 'PASS' and free.get(c) == 'IN' for c, s in cond_status.items())
by_model = defaultdict(Counter)
for c, s in cond_status.items():
    by_model[first[c]['model']][s] += 1

out = [f"_Generated {dt.datetime.now():%Y-%m-%d %H:%M} KST by `python3 tools/morning_report.py` from master_evaluation.csv, "
       "evidence/free-scope-20261128.csv, evidence/status-levels-by-model.csv, audit/REAUDIT.json, research_baseline/BASELINES_FROZEN.json "
       "and the GPU queue logs._", '',
       f"**Strict PASS: {strict} / 149 conditions; {strict_free} / 81 in the zero-cost official scope.** "
       f"**BASELINE READY: {sum(v[0] for m, v in ready.items() if m in MODELS)} model(s)**: "
       + (', '.join(NAMES[m] for m in MODELS if ready.get(m, (False,))[0]) or 'none') + '.', '',
       '| model | READY | approval basis (computed) | re-audit | frozen | PASS | PROVISIONAL | MISMATCH | other non-pass |',
       '|---|---|---|---|---|---:|---:|---:|---|']
for m in MODELS:
    c = by_model[m]
    other = ', '.join(f'{k} {v}' for k, v in sorted(c.items()) if k not in ('PASS', 'PROVISIONAL', 'MISMATCH'))
    out.append(f"| {NAMES[m]} | {'**yes**' if ready.get(m, (False,))[0] else 'no'} | {ready.get(m, (False, ''))[1]} | "
               f"{reaudit.get(m, {}).get('verdict', '–')} {reaudit.get(m, {}).get('date', '')} | "
               f"{'ready' if frozen['baselines'].get(m, {}).get('ready') else '–'} | {c['PASS']} | {c['PROVISIONAL']} | {c['MISMATCH']} | {other} |")
out += ['', '### Every condition of the zero-cost scope (81) and the independent-reproduction set (6): paper / A / B / verdict', '',
        '| model | dataset | condition | metric | paper | A | B | A−paper | B−paper | status |', '|---|---|---|---|---:|---:|---:|---:|---:|---|']
f = lambda x: f'{float(x):.3f}' if x not in ('', None) else '–'
for r in rows:
    if free.get(r['condition_id']) not in ('IN', 'IN-INDEPENDENT') or r['model'] not in MODELS:
        continue
    out.append(f"| {r['model']} | {r['dataset'][:28]} | {r['evaluation_condition'][:30]} | {r['metric'][:16]} | {r['published_score']} | "
               f"{f(r['environment_a_score'])} | {f(r['environment_b_score'])} | {f(r['signed_difference_a'])} | {f(r['signed_difference_b'])} | {r['status']} |")
# GPU time from the queue logs: every step with a start and an end line
steps = []
for log in sorted((root/'logs').glob('remediation-gpu-*.log')):
    starts = {}
    for line in log.read_text(errors='replace').splitlines():
        m = re.match(r'== (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (start|end): (.*?)( exit (\S+).*)?$', line)
        if not m:
            continue
        t = dt.datetime.strptime(m[1], '%Y-%m-%d %H:%M:%S')
        if m[2] == 'start':
            if m[3] in starts:  # started again before an end line: the earlier run was interrupted (reboot or restart)
                steps.append((log.name, m[3], starts.pop(m[3]), t, 'interrupted'))
            starts[m[3]] = t
        elif m[3] in starts:
            steps.append((log.name, m[3], starts.pop(m[3]), t, m[5]))
    active = subprocess.run(['pgrep', '-f', log.name.removesuffix('.log').replace('remediation-gpu-', 'remediation_gpu_')], capture_output=True).returncode == 0
    for name, t in starts.items():
        steps.append((log.name, name, t, None, 'running' if active else 'no end line (queue not running)'))
out += ['', '### GPU queue steps since 2026-11-28 23:28 (from the queue logs; wall time, steps share the GPU by leases)', '',
        '| queue log | step | start | end | wall h | exit |', '|---|---|---|---|---:|---|']
for log, name, s, e, code in sorted(steps, key=lambda x: x[2]):
    hours = ((e or dt.datetime.now()) - s).total_seconds()/3600
    out.append(f"| {log} | {name} | {s:%m-%d %H:%M} | {e:%m-%d %H:%M} | {hours:.2f} | {code} |" if e else
               f"| {log} | {name} | {s:%m-%d %H:%M} | running | {hours:.2f} | – |")
path = base/'OVERNIGHT_REPORT.md'
text = path.read_text()
a, b = '<!-- generated:start -->', '<!-- generated:end -->'
head, rest = text.split(a, 1)
_, tail = rest.split(b, 1)
path.write_text(head + a + '\n' + '\n'.join(out) + '\n' + b + tail)
print('wrote', path, f'strict {strict}/149, free {strict_free}/81')
