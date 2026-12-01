"""Re-audit phase 2a: scan the tables and manifest a (sandbox) table build produced for any modified-tree reference in DiCoW PASS
rows (evidence paths, run_evidence, command files, dataset evidence/receipts, notes).  Read-only.
    python3 p2a_patches_scan_tables.py SANDBOX_PACKAGE_ROOT OUT_JSON"""
import csv, json, re, sys
from pathlib import Path
P = Path(sys.argv[1]); OUT = Path(sys.argv[2])
FORBIDDEN = [re.compile(x) for x in (r'outputs/dicow-(?!official-)[a-z0-9-]*ctc-native', r'dicow-independent-', r'dicow-paper', r'ts-asr-cuda-ctc',
                                     r'ts-asr-compact-ctc', r'src/ts-asr/', r'src/ts-asr"', r'-native-paired\.json', r'-emma-score\.json', r'-emma-meeteval',
                                     r'-word-errors\.json', r'conditioning-full', r'night_dicow_worker', r'dicow-ami-sdm-conditioning')]
hits = {}
def scan(where, text):
    for rx in FORBIDDEN:
        for m in rx.finditer(text):
            hits.setdefault(where, set()).add(m.group(0))
pass_runs = set()
for r in csv.DictReader((P/'evidence/results.csv').open()):
    if r['model'] == 'dicow' and r['status'] == 'FULLY_REPRODUCED':
        pass_runs.add(r['evidence'])
        scan(f"results.csv {r['dataset']} | {r['condition']} (evidence/independent)", r['evidence_path'] if 'evidence_path' in r else '')
        scan(f"results.csv {r['dataset']} | {r['condition']} independent", r['independent'])
        # notes: history is allowed only if labelled as history
        notes = r['notes']
        if re.search(r'dicow-independent-|outputs/dicow-', notes) and 'history only' not in notes:
            hits.setdefault(f"results.csv notes {r['dataset']} {r['condition']}", set()).add('unlabelled modified-tree reference')
for name in ('master_evaluation.csv', 'evidence/master-evaluation.csv'):
    for r in csv.DictReader((P/name).open()):
        if r['model'] == 'dicow' and r['status'] == 'PASS':
            for k, v in r.items():
                if k not in ('notes',):
                    scan(f"{name} {r.get('dataset')} {r.get('condition', '')[:20]} [{k}]", v or '')
man = json.loads((P/'official_protocol_manifest.json').read_text())
def walk(o, path):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, path + [str(k)])
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, path + [str(i)])
    else:
        yield path, o
# find DiCoW PASS units in the manifest: any dict with model dicow and status PASS
def units(o):
    if isinstance(o, dict):
        if o.get('model') == 'dicow' and o.get('status') == 'PASS':
            yield o
        for v in o.values():
            yield from units(v)
    elif isinstance(o, list):
        for v in o:
            yield from units(v)
n_units = 0
for u in units(man):
    n_units += 1
    label = f"manifest {u.get('dataset')} {u.get('condition', u.get('setting', ''))}"
    for path, v in walk(u, []):
        if isinstance(v, str):
            scan(label + ' [' + '/'.join(path[:3]) + ']', v)
res = dict(pass_runs=sorted(pass_runs), manifest_pass_units=n_units, hits={k: sorted(v) for k, v in hits.items()})
OUT.write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps(res, indent=1)[:4000])
