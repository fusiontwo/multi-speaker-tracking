"""Re-audit 2026-12-01: run the existing verdict-code checks (tools/publish_protocol_audit.dicow_official_evidence and
dicow_official_pair) read-only for the 8 DiCoW conditions that became PASS in 7b6cc9e20. Writes only to argv[1].

    PYTHONDONTWRITEBYTECODE=1 nice -n 10 python3 audit/reaudit-dicow-20261201/scripts/official_evidence.py OUT.json
"""
import csv
import json
from pathlib import Path
import sys

base = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(base/'tools'))
import publish_protocol_audit as p  # noqa: E402

RUNS = ['dicow-lsmix-3-oracle-ctc-native', 'dicow-lsmix-3-diar-direct-ctc-native',
        'dicow-libri2-both-oracle-ctc-native', 'dicow-libri2-both-diar-direct-ctc-native',
        'dicow-libri2-clean-oracle-ctc-native', 'dicow-libri2-clean-diar-direct-ctc-native',
        'dicow-libri3-clean-oracle-ctc-native', 'dicow-libri3-clean-diar-direct-ctc-native']

commit = json.loads((base/'locks/sources.json').read_bytes())['ts-asr']['commit']
hub = json.loads((base/'locks/hub.json').read_bytes())
rows = {r['evidence']: r for r in csv.DictReader((base/'evidence/results.csv').open()) if r['model'] == 'dicow'}
out = {'commit': commit, 'checkpoint': hub['dicow']['revision'], 'installations': p.DICOW_INSTALLATIONS, 'runs': {}}
for run in RUNS:
    ev = p.dicow_official_evidence(run, commit)
    row = rows[run]
    try:
        p.dicow_official_pair(row, row['checkpoint'], hub, commit)
        pair = 'ok'
    except AssertionError as error:
        pair = f'AssertionError: {error}'
    out['runs'][run] = dict(problems=ev['problems'], a=ev.get('a'), b=ev.get('b'), eight_a=ev.get('eight_a'), eight_b=ev.get('eight_b'),
                            attempts=ev['attempts'], commands=ev['commands'], files=ev['files'], dicow_official_pair=pair,
                            row_observed=row['observed'], row_independent_observed=row['independent_observed'], row_status=row['status'])
    print(run, 'problems', len(ev['problems']), 'pair', pair, 'a', ev.get('a'), 'b', ev.get('b'), '8a', ev.get('eight_a'), '8b', ev.get('eight_b'), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
