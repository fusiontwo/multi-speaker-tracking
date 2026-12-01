"""Post-audit update (coordinator request 02:26): re-check against the regenerated master and record the binding in VERDICT.json.
Keeps every original finding. Marks the stale-master finding resolved, adds the fingerprint and refreshes checked_files hashes."""
import hashlib
import json
import time
from pathlib import Path

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
here = base/'audit/reaudit-dixtral'
v = json.loads((here/'VERDICT.json').read_text())
fp_tool = json.loads((here/'out/fingerprint_tool.json').read_text())
fp_mine = json.loads((here/'out/fingerprint_recomputed.json').read_text())
assert fp_tool == fp_mine
digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for c in v['conditions']:
    for f in c['findings']:
        if f['text'].startswith('master_evaluation.csv (written 01:36:55)'):
            f['severity'] = 'Resolved'
            f['text'] += (' UPDATE 02:27: master_evaluation.csv was regenerated at 02:23:46. All three LibriSpeechMix rows are now status '
                          'PASS with empty audit_verdict and unchanged A/B values.')
for f in v['package_findings']:
    if f['text'].startswith('master_evaluation.csv is stale for LSMix-3'):
        f['severity'] = 'Resolved'
        f['text'] += ' UPDATE 02:27: resolved by the 02:23:46 regeneration (3 PASS).'
v['package_findings'].append(dict(severity='Minor', text=(
    'Disclosure: after the regeneration, the three LibriSpeechMix rows no longer mention the single-process launcher deviation in '
    'metric_notes or root_cause. Their evidence_path does not cite the launcher-control or torchrun-data-path records that resolve it '
    '(they are read by tools/results.py audit_resolved). Adding them would make the rows self-describing. There is no effect on any value.'),
    evidence=['master_evaluation.csv', 'tools/results.py']))
v['post_audit_update'] = dict(
    at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    master_evaluation_csv_sha256=digest(base/'master_evaluation.csv'),
    changed_since_audit=['master_evaluation.csv (regenerated 02:23:46): Dixtral rows changed only in dataset_verified, protocol_verified, '
                         'independent_inference_verified, LSMix-3 status/audit_verdict/root_cause/metric_notes; no score changed. '
                         'All other 104 checked files are unchanged.'],
    verdict_stands=True,
    fingerprint=fp_tool,
    fingerprint_recomputed_independently_equal=True)
v['checked_files']['master_evaluation.csv'] = digest(base/'master_evaluation.csv')
for name in ('fingerprint_tool.json', 'fingerprint_recomputed.json'):
    v['checked_files']['audit/reaudit-dixtral/out/'+name] = digest(here/'out'/name)
v['checked_files']['audit/reaudit-dixtral/scripts/update_verdict_binding.py'] = digest(Path(__file__))
(here/'VERDICT.json').write_text(json.dumps(v, indent=1, ensure_ascii=False)+'\n')
print('updated')
