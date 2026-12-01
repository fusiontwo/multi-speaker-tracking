"""Phase 2: do the approved scope, the master table, the official protocol manifest and (if present) the frozen baseline entry
agree on DiariZen's 10 conditions and their batch-32 evidence? Usage: python3 -I phase2_scope_manifest.py <baseline> <artifacts> <out.json>"""
import csv, hashlib, json, sys
from pathlib import Path

base, root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
EXPECTED = {'diarizen-8878afb709642b6b': ('diarizen', 'sdm'), 'diarizen-50eaf369e536ddcf': ('diarizen-v2', 'sdm'),
            'diarizen-c974c47d6fab8530': ('diarizen', 'alimeeting'), 'diarizen-0f150b3490dce9dd': ('diarizen-v2', 'alimeeting'),
            'diarizen-78a4ce8d8481d42e': ('diarizen', 'nsf'), 'diarizen-f882feabec301b59': ('diarizen-v2', 'nsf'),
            'diarizen-da4e60704457a230': ('diarizen', 'msdwild'), 'diarizen-0e9bcda28c7eaad8': ('diarizen-v2', 'msdwild'),
            'diarizen-bdc93d8fbbed3b9c': ('diarizen', 'voxconverse'), 'diarizen-f739a234ab8de457': ('diarizen-v2', 'voxconverse')}
scope = json.loads((base / 'research_baseline/approved_scope.json').read_text())['models']['diarizen']
rows = [r for r in csv.DictReader((base / 'master_evaluation.csv').open()) if r['model'] == 'diarizen']


def in_scope(dataset, condition):  # same rule as tools/status_levels.py in_scope(), re-implemented
    if not dataset.startswith(tuple(scope.get('datasets') or ('\0',))):
        return False
    return not any(dataset.startswith(tuple(w.get('datasets') or ('\0',))) and w.get('condition', '') in condition for w in scope.get('withdrawn', []))


scoped = {r['condition_id'] for r in rows if in_scope(r['dataset'], r['evaluation_condition'])}
P = []
res = dict(scope_entry=scope, master_rows=len(rows), in_scope=sorted(scoped), in_scope_equals_expected=scoped == set(EXPECTED))
if scoped != set(EXPECTED): P.append(f'scope selects {sorted(scoped)}')
res['master'] = {}
for r in rows:
    if r['condition_id'] in EXPECTED:
        model, corpus = EXPECTED[r['condition_id']]
        ev = json.loads(r['evidence_path'])
        ok = (r['status'] == 'PASS' and ev[:2] == [f'.artifacts/outputs/{model}-b32-{corpus}', f'.artifacts/outputs/{model}-independent-b32-{corpus}'])
        res['master'][r['condition_id']] = dict(status=r['status'], audit_verdict=r['audit_verdict'], A=r['environment_a_score'], B=r['environment_b_score'],
                                                evidence=ev[:2], ok=ok)
        if not ok: P.append(f"master {r['condition_id']} {r['status']} {ev[:2]}")
res['out_of_scope'] = {r['condition_id']: dict(dataset=r['dataset'], condition=r['evaluation_condition'], status=r['status'], audit_verdict=r['audit_verdict'])
                       for r in rows if r['condition_id'] not in EXPECTED}
manifest = json.loads((base / 'official_protocol_manifest.json').read_text())
mc = manifest['conditions']
items = mc.items() if isinstance(mc, dict) else [(c.get('condition_id'), c) for c in mc]
dz = {k: v for k, v in items if v.get('model') == 'diarizen'}
res['manifest'] = {}
for cid, (model, corpus) in EXPECTED.items():
    # manifest keys are unit keys; match by dataset + checkpoint + run evidence
    want = [f'.artifacts/outputs/{model}-b32-{corpus}', f'.artifacts/outputs/{model}-independent-b32-{corpus}']
    hit = [(k, v) for k, v in dz.items() if v.get('run_evidence', [])[:2] == want]
    if len(hit) != 1:
        P.append(f'manifest: {cid} matched {len(hit)} entries'); res['manifest'][cid] = None; continue
    k, v = hit[0]
    launch = v['protocol_settings']['observed_launch_settings']
    cmd_ok = all(sha(base / f) == s['sha256'] and not any('diarizen-batch' in a for a in s['settings']) for f, s in launch.items())
    res['manifest'][cid] = dict(key=k, status=v['status'], run_evidence=v['run_evidence'][:2], command_files=v.get('command_files'),
                                command_sha256_current=cmd_ok, protocol_verification=v.get('protocol_verification'),
                                dataset_verification=v.get('dataset_verification'))
    if v['status'] != 'PASS' or not cmd_ok: P.append(f'manifest {cid}: {v["status"]} commands ok {cmd_ok}')
res['manifest_diarizen_entries'] = len(dz)
frozen = json.loads((base / 'research_baseline/BASELINES_FROZEN.json').read_text())
fz = frozen['baselines'].get('diarizen')
res['frozen'] = dict(frozen_at=frozen.get('frozen_at'), git_head=frozen.get('git_head'), has_diarizen=fz is not None)
if fz:
    res['frozen'].update(strict_pass=sorted(fz.get('strict_pass', [])), conditions=sorted(fz.get('conditions', {})), ready=fz.get('ready'),
                         readiness_basis=fz.get('readiness_basis'), not_passing=sorted(fz.get('not_passing', [])))
    if set(fz.get('strict_pass', [])) != set(EXPECTED): P.append('frozen strict_pass differs from the 10 conditions')
res['withdrawn_listing_note'] = ('DIHARD3 (BLOCKED_ACCESS) is outside the scope because no dataset prefix matches it; approved_scope.json does not list '
                                 'it under withdrawn (phase 1 CF5).')
res['problems'] = P
res['agree'] = not P
print(json.dumps(res, indent=1)[:3000])
out.write_text(json.dumps(res, indent=1))
