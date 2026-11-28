"""Dixtral: bind the real 8-process data-path evidence to a scored run, in the record format tools/results.audit_resolved reads.

    python3 tools/dixtral_torchrun_record.py lsmix-1 [lsmix-2 lsmix-3]

Reads evidence/inputs/dixtral-torchrun-datapath-<split>.json (tools/dixtral_torchrun_datapath/check.py: a real
`torchrun --nproc-per-node=8` of the official main.py on CPU with only generate stubbed) and writes
evidence/inputs/dixtral-torchrun-data-path-<scored run>.json. passed only if:
- the data-path record passed, was written by the current check.py, and compared against the current launcher control tool;
- its manifest SHA-256 and cut count equal the scored run's score.json;
- every real batch composition is decoded by the control exactly once, and no aggregated session file differs.
The data-path record is bound by SHA-256 (evidence_sha256), so any later change to it invalidates this record.
"""
import hashlib
import json
from pathlib import Path
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
code = 0
for split in sys.argv[1:]:
    source = base/'evidence/inputs'/f'dixtral-torchrun-datapath-{split}.json'
    run = f'dixtral-asr-torch210-{split}-primary'
    data = json.loads(source.read_bytes())
    scored = json.loads((root/'outputs'/run/'score.json').read_bytes())
    checks = dict(
        datapath_passed=data.get('passed') is True,
        datapath_tool_current=data['tool']['check_py_sha256'] == digest(base/'tools/dixtral_torchrun_datapath/check.py'),
        control_tool_current=data['tool']['control_tool_sha256'] == digest(base/'tools/dixtral_launcher_control.py'),
        real_launcher=data.get('world_size') == 8 and data.get('per_device_eval_batch_size') == 2,
        same_manifest=data.get('manifest_sha256') == scored['manifest_sha256'] and data.get('cuts') == scored['cuts'],
        every_batch_once=data['a_batch_composition'].get('every_real_batch_composition_in_control_exactly_once') is True,
        no_session_differs=data['c_aggregation'].get('n_sessions_with_differing_files') == 0
        and data['c_aggregation'].get('sessions_real') == scored['cuts'],
    )
    passed = all(checks.values())
    record = dict(run=run, installation='a', recordings=data.get('cuts'), condition_recordings=scored['cuts'],
                  whole_condition=checks['same_manifest'] and checks['no_session_differs'], passed=passed, n_differing=0 if passed else None,
                  checks=checks, evidence_sha256={str(source.relative_to(base)): digest(source)},
                  tool_sha256=digest(Path(__file__)))
    (base/'evidence/inputs'/f'dixtral-torchrun-data-path-{run}.json').write_text(json.dumps(record, indent=1)+'\n')
    print(split, 'passed' if passed else 'NOT passed', {k: v for k, v in checks.items() if not v})
    code |= not passed
sys.exit(code)
