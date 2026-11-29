"""DiCoW approved conditions, verified one by one from their own records (user message "DiCoW Completion & Verdict-Code Conflict
Resolution" §2: a PASS that the combined tables cannot show yet is kept here, separately). Read-only; writes
evidence/dicow-official-condition-status.md (and .json) from the records, never from the tables:
- A and B: evidence/inputs/dicow-official-full[-b]-RUN.json (passed, whole condition, tcpWER) with the SHA-256 of each record;
- launcher: evidence/inputs/dicow-launcher-batch[-b]-RUN.json (PROTOCOL.md 00:08 / 17:18): even count, identical last batch, or
  the 8-process value from a successful re-score;
- paper value and tolerance: evidence/results.csv (published, absolute_tolerance).
A condition is "verified individually" when A and B passed with both values inside the tolerance and both launcher checks passed
with every reported value (single- and 8-process) inside it.

    python3 tools/dicow_condition_status.py
"""
import csv
import hashlib
import json
from pathlib import Path
import time

base = Path(__file__).resolve().parents[1]
inputs = base/'evidence/inputs'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
load = lambda p: json.loads(p.read_bytes()) if p.is_file() else None
RUNS = [('LibriSpeechMix 1 speaker', 'oracle', 'dicow-lsmix-1-oracle-ctc-native'), ('LibriSpeechMix 1 speaker', 'DiariZen', 'dicow-lsmix-1-diar-direct-ctc-native'),
        ('LibriSpeechMix 2 speakers', 'oracle', 'dicow-lsmix-2-oracle-ctc-native'), ('LibriSpeechMix 2 speakers', 'DiariZen', 'dicow-lsmix-2-diar-direct-ctc-native'),
        ('AMI SDM', 'oracle', 'dicow-ami-sdm-oracle-ctc-native'), ('AMI SDM', 'DiariZen', 'dicow-ami-sdm-diar-direct-ctc-native'),
        ('AMI IHM-mix', 'oracle', 'dicow-ami-ihm-oracle-ctc-native'), ('AMI IHM-mix', 'DiariZen', 'dicow-ami-ihm-diar-direct-ctc-native')]
paper = {(r['dataset'], r['condition'].split()[0]): (float(r['published']), float(r['absolute_tolerance']))
         for r in csv.DictReader((base/'evidence/results.csv').open()) if r['model'] == 'dicow'}
out, lines = [], []
for dataset, kind, run in RUNS:
    t, tol = paper[(dataset, kind)]
    entry = dict(dataset=dataset, condition=kind, run=run, paper=t, tolerance=tol)
    for side, prefix in (('a', 'dicow-official-full'), ('b', 'dicow-official-full-b')):
        path = inputs/f'{prefix}-{run}.json'
        r = load(path)
        ok = bool(r and r.get('passed') is True and r.get('whole_condition') is True)
        entry[side] = dict(record=str(path.relative_to(base)) if r else None, sha256=sha(path) if r else None, passed=ok,
                           tcpWER=r.get('tcpWER_percent') if ok else None, finished=r.get('finished') if r else None)
    for side, prefix in (('a', 'dicow-launcher-batch'), ('b', 'dicow-launcher-batch-b')):
        path = inputs/f'{prefix}-{run}.json'
        r = load(path)
        values = [] if not r else [v for v in (r.get('tcpWER_percent_single_process'), r.get('tcpWER_percent_eight_process')) if v is not None]
        entry['launcher_'+side] = dict(record=str(path.relative_to(base)) if r else None, sha256=sha(path) if r else None,
                                       passed=bool(r and r.get('passed') is True), items=r.get('items') if r else None,
                                       needed=r.get('needed') if r else None, identical=r.get('identical_to_single_process') if r else None,
                                       eight_process=r.get('tcpWER_percent_eight_process') if r else None, values=values)
    inside = lambda v: v is not None and abs(v - t) <= tol + 1e-12
    ab = entry['a']['passed'] and entry['b']['passed'] and inside(entry['a']['tcpWER']) and inside(entry['b']['tcpWER'])
    launch = all(entry[k]['passed'] and all(inside(v) for v in entry[k]['values']) for k in ('launcher_a', 'launcher_b'))
    entry['verified_individually'] = bool(ab and launch)
    entry['state'] = ('verified individually' if entry['verified_individually'] else 'A/B inside, launcher check open' if ab
                      else 'A/B done, outside tolerance' if entry['a']['passed'] and entry['b']['passed'] else
                      'A done, B open' if entry['a']['passed'] else 'not measured yet')
    out.append(entry)
    f = lambda v: f'{v:.4f}' if isinstance(v, float) else '–'
    lv = lambda e: ('even' if e['needed'] is False else 'identical' if e['identical'] else f(e['eight_process'])) if e['record'] else '–'
    lines.append(f"| {dataset} | {kind} | {t} | {f(entry['a']['tcpWER'])} | {f(entry['b']['tcpWER'])} | "
                 f"{lv(entry['launcher_a'])} / {lv(entry['launcher_b'])} | {entry['state']} |")
stamp = time.strftime('%Y-%m-%d %H:%M:%S')
md = [f'# DiCoW approved conditions, from their own records ({stamp}, `python3 tools/dicow_condition_status.py`)', '',
      'Generated from the official whole-condition records and the launcher records, not from the combined tables (which cannot',
      'show an AMI PASS until the verdict-code fix of evidence/verdict-code-fix-20261129 is applied). Launcher column: even count,',
      'identical last batch, or the 8-process tcpWER (a / b). SHA-256 of every record in the .json file.', '',
      '| dataset | condition | paper | A | B | launcher a / b | state |', '|---|---|---:|---:|---:|---|---|', *lines, '',
      f"Verified individually: {sum(e['verified_individually'] for e in out)} of {len(out)}."]
(base/'evidence/dicow-official-condition-status.md').write_text('\n'.join(md) + '\n')
(base/'evidence/dicow-official-condition-status.json').write_text(json.dumps(dict(generated=stamp, conditions=out), indent=1) + '\n')
print('\n'.join(md[6:]))
