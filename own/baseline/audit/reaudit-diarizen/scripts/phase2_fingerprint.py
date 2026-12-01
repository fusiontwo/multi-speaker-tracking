"""Independent re-computation of the REAUDIT binding (tools/status_levels.py --fingerprint diarizen) from master_evaluation.csv,
research_baseline/approved_scope.json and the verdict code. Usage: python3 -I phase2_fingerprint.py <baseline> <tool output json> <out.json>"""
import csv, hashlib, json, sys
from pathlib import Path
base, tool_out, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
FIELDS = ('condition_id', 'dataset', 'evaluation_condition', 'metric', 'published_score', 'environment_a_score', 'environment_b_score',
          'status', 'audit_verdict', 'evidence_path')
CODE = ('tools/results.py', 'tools/master_evaluation.py', 'tools/status_levels.py', 'tools/acceptance_test.py', 'tools/publish_protocol_audit.py')
d = lambda b: hashlib.sha256(b).hexdigest()
rows = sorted(json.dumps({k: r.get(k) for k in FIELDS}, sort_keys=True) for r in csv.DictReader((base / 'master_evaluation.csv').open()) if r['model'] == 'diarizen')
entry = json.loads((base / 'research_baseline/approved_scope.json').read_text())['models']['diarizen']
mine = dict(scope_rows_sha256=d('\n'.join(rows).encode()), scope_entry_sha256=d(json.dumps(entry, sort_keys=True).encode()),
            verdict_code_sha256={f: d((base / f).read_bytes()) for f in CODE})
tool = json.loads(tool_out.read_text())
res = dict(rows=len(rows), mine=mine, tool=tool, equal=mine == tool, master_sha256=d((base / 'master_evaluation.csv').read_bytes()))
print(json.dumps(res, indent=1))
out.write_text(json.dumps(res, indent=1))
