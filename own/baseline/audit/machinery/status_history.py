"""Timeline of unit statuses across the committed history of own/baseline/evidence/master-evaluation.csv (read-only git show)."""
import csv
import io
import json
import subprocess
import sys

REPO = '/home/yereum/proj/multi-speaker'
PATH = 'own/baseline/evidence/master-evaluation.csv'
out = sys.argv[1]
commits = subprocess.check_output(['git', '-C', REPO, 'log', '--reverse', '--format=%h %ad', '--date=iso', '--', PATH], text=True).splitlines()
history = {}
timeline = []
for line in commits:
    h, date = line.split(' ', 1)
    text = subprocess.check_output(['git', '-C', REPO, 'show', f'{h}:{PATH}'], text=True)
    rows = list(csv.DictReader(io.StringIO(text)))
    snap = {}
    for r in rows:
        key = (r['model'], r['checkpoint'][:8], r['dataset'], r['condition'])
        snap[key] = r['status']
    for key, st in snap.items():
        prev = history.get(key)
        if prev is None or prev[-1][2] != st:
            history.setdefault(key, []).append((h, date[:16], st))
    timeline.append((h, date[:16], sum(v == 'PASS' for v in snap.values()), len(snap)))
became_pass = []
for key, events in history.items():
    for i, (h, d, st) in enumerate(events):
        if st == 'PASS':
            before = events[i-1][2] if i else None
            became_pass.append(dict(unit=' | '.join(key), commit=h, date=d, previous=before,
                                    path=[f'{e[1]} {e[2]}' for e in events]))
revoked = [dict(unit=' | '.join(k), path=[f'{e[1]} {e[2]}' for e in ev]) for k, ev in history.items()
           if any(e[2] == 'PASS' for e in ev) and ev[-1][2] != 'PASS']
json.dump(dict(timeline=timeline, became_pass=became_pass, revoked_or_lost=revoked), open(out, 'w'), indent=1)
for t in timeline:
    print(*t)
print('--- transitions to PASS (previous status)')
for b in sorted(became_pass, key=lambda x: x['date']):
    print(b['date'], b['commit'], b['previous'], '->PASS', b['unit'][:110])
print('--- units that were PASS at some commit and are not PASS in the last commit')
for r in revoked:
    print(r['unit'][:110], r['path'])
