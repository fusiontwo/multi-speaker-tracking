"""Re-audit phase 2b part 2: allowlist scan of every DiCoW PASS row of the real tables. Any evidence/inputs/ or outputs/ path that
names DiCoW and is not an official record (dicow-official-*, dicow-launcher-batch*, dicow-published-targets, dicow-launcher-rule-basis,
dicow-emma-publication-history = EMMA Space provenance) is reported, wherever it appears (manifest entry, master rows, results rows).
Modified-tree names inside notes labelled 'history only' are listed separately. Read-only.
    python3 audit/reaudit-dicow/scripts/p2b2_scan_allowlist.py PACKAGE_ROOT OUT_JSON"""
import csv, json, re, sys
from pathlib import Path
P, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ok = re.compile(r'dicow-(official-|launcher-batch|published-targets|launcher-rule-basis|emma-publication-history)')
path = re.compile(r'(?:evidence/inputs/|outputs/)[A-Za-z0-9_.\-/]*')
res = {'manifest': {}, 'tables': {}}
d = json.loads((P/'official_protocol_manifest.json').read_bytes())
for k, u in d['conditions'].items():
    if u.get('model') == 'dicow' and u.get('status') == 'PASS':
        notes = json.dumps(u.get('protocol_notes', []))
        body = json.dumps({x: y for x, y in u.items() if x != 'protocol_notes'})
        res['manifest'][f"{u['dataset']} | {u['condition']}"] = dict(
            non_official=sorted({p for p in path.findall(body) if 'dicow' in p and not ok.search(p)}),
            implementation=u.get('protocol_settings', {}).get('implementation'),
            notes_modified_tree_mentions_labelled_history=('history only' in notes) if re.search(r'dicow-independent-|ctc-native\)|dicow-paper', notes) else None)
for name in ('master_evaluation.csv', 'evidence/master-evaluation.csv', 'evidence/results.csv'):
    for r in csv.DictReader((P/name).open()):
        if r['model'] == 'dicow' and r['status'] in ('PASS', 'FULLY_REPRODUCED'):
            body = json.dumps({x: y for x, y in r.items() if 'note' not in x})
            res['tables'][f"{name} | {r['dataset']} | {r.get('condition') or r.get('condition_id')}"] = sorted(
                {p for p in path.findall(body) if 'dicow' in p and not ok.search(p)})
res['violations'] = {k: v['non_official'] for k, v in res['manifest'].items() if v['non_official']}
res['violations'].update({k: v for k, v in res['tables'].items() if v})
OUT.write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps(res['violations'], indent=1))
