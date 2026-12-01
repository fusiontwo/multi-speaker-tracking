"""Adversarial end-to-end cases for the DiCoW verdict code, amendment v3: the independent re-audit's 21 cases (phase 1,
audit/reaudit-dicow/scripts/patches_adversarial_v2.py, copied unchanged) plus launcher cases L01-L06 added for DC-M2.

    python3 patches_adversarial_v2.py SANDBOX_PACKAGE_ROOT OUT_JSON

SANDBOX_PACKAGE_ROOT is a sandbox copy of own/baseline with verdict-code-fix-v2.patch applied (never the real package). Each case
edits COPIES of the DiCoW records in the sandbox's evidence/inputs (git-tracked there), runs the patched tools/results.py through
patches_guarded_run.py (writes outside the sandbox refused), reads the target row's status from the sandbox tables, then restores
the records and tables with `git checkout` in the sandbox. "rebind" re-hashes an edited tree record into its A/B record's
evidence_sha256, so the only thing that differs is the edited field (the binding is a hash the record itself carries).
expect: 'reject' = a correct verifier must not show PASS (status not PASS, or the table build fails); 'accept' = must show PASS.
"""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

P = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
GUARD = str(Path(__file__).resolve().parent/'guarded_run.py')
assert not str(P).startswith('/home/yereum/proj/multi-speaker/own/baseline'), 'sandbox only'
INP = 'evidence/inputs'
TABLES = ['evidence/results.csv', 'evidence/model-status.csv', 'evidence/master-evaluation.csv', 'master_evaluation.csv',
          'official_protocol_manifest.json', 'root_cause_report.md', 'REPORT.md', 'evidence/diagnostic-results.csv']
R2, R1, L1, IHM = ('dicow-lsmix-2-diar-direct-ctc-native', 'dicow-lsmix-2-oracle-ctc-native', 'dicow-lsmix-1-oracle-ctc-native',
                   'dicow-ami-ihm-oracle-ctc-native')
full = lambda run, s: f"{INP}/dicow-official-full{'-b' if s == 'b' else ''}-{run}.json"
tree = lambda run, s: f'{INP}/dicow-official-tree-condition-{s}-{run}.json'
driver = lambda run, s: f"{INP}/dicow-official-diarizen-driver{'-b' if s == 'b' else ''}-{run}.json"
sha = lambda rel: hashlib.sha256((P/rel).read_bytes()).hexdigest()
created = []


def load(rel):
    return json.loads((P/rel).read_text())


def save(rel, data):
    if not (P/rel).exists():
        created.append(rel)
    (P/rel).write_text(json.dumps(data, indent=1) + '\n')


def edit(rel, change):
    data = load(rel)
    change(data)
    save(rel, data)


def rebind(run, s):
    record = load(full(run, s))
    record['evidence_sha256'] = {tree(run, s): sha(tree(run, s))}
    save(full(run, s), record)


def tree_edit(run, s, change):
    edit(tree(run, s), change)
    rebind(run, s)


def b_from_a(run):
    """Installation b's records made from installation a's decode (B side never executed)."""
    t = load(tree(run, 'a'))
    t['name'] = t['name'].replace('condition-a-', 'condition-b-')
    save(tree(run, 'b'), t)
    f = load(full(run, 'a'))
    f.update(installation='b', official_env='dicow-official-torch270-b', official_tree='src/ts-asr-pristine-4f100c039dd1-b')
    save(full(run, 'b'), f)
    rebind(run, 'b')


def a_values(run):
    return {k: load(tree(run, 'a'))[k] for k in ('official_env', 'official_python', 'official_tree', 'official_attempt', 'official_log',
                                                  'official_command', 'official_all_session_wer', 'official_all_session_wer_sha256')}


modified_main = '/home/yereum/speech-official-XyMSS1/src/ts-asr-cuda-ctc/src/main.py'
paper_python = '/home/yereum/speech-official-XyMSS1/env/dicow-paper/bin/python'
cases = [
    ('C00 baseline, real records', R2, 'accept', lambda: None),
    ('C01 B tree record names A env, interpreter, tree and attempt (B decode not run)', R2, 'reject',
     lambda: tree_edit(R2, 'b', lambda d: d.update(a_values(R2)))),
    ('C02 AMI IHM-mix oracle: B records are a copy of A (only A decoded)', IHM, 'reject', lambda: b_from_a(IHM)),
    ('C03 A record score 3.05, bound tree record (main.py) says 3.0885', R2, 'reject',
     lambda: edit(full(R2, 'a'), lambda d: d.update(tcpWER_percent=3.05))),
    ('C04 A tree record points to a missing all_session_wer.csv (hash zeros)', R2, 'reject',
     lambda: tree_edit(R2, 'a', lambda d: d.update(official_all_session_wer='/nonexistent/all_session_wer.csv',
                                                   official_all_session_wer_sha256='0'*64))),
    ('C05 A tree record written by another dicow_official_tree_check.py version', R2, 'reject',
     lambda: tree_edit(R2, 'a', lambda d: d.update(tool_sha256='0'*64))),
    ('C06 A tree record decoded another diarization cut set than the driver made', R2, 'reject',
     lambda: tree_edit(R2, 'a', lambda d: d.update(diarization_manifest_sha256='e'*64))),
    ('C07 A driver record: other model, 5 failed cuts, 3 missing RTTMs, passed still true', R2, 'reject',
     lambda: edit(driver(R2, 'a'), lambda d: d.update(model='BUT-FIT/other', failed_cut_lines=5, n_missing=3))),
    ('C08 A tree record: 0 files compared with the commit, another commit', R2, 'reject',
     lambda: tree_edit(R2, 'a', lambda d: d.update(official_tree_files_equal_commit_blobs=0, official_commit='0'*40))),
    ('C09 A tree record per-session sums [0, 1] that do not match main.py, flag left true', R2, 'reject',
     lambda: tree_edit(R2, 'a', lambda d: d.update(per_session_sums=[0, 1]))),
    ('C10 B score 3.3 (outside the 0.10 tolerance)', R2, 'reject', lambda: edit(full(R2, 'b'), lambda d: d.update(tcpWER_percent=3.3))),
    ('C11 A covers 2619 of 2620 recordings', R2, 'reject',
     lambda: edit(full(R2, 'a'), lambda d: d.update(recordings=2619))),
    ('C12 driver b names other segments than decode b read', R2, 'reject',
     lambda: edit(driver(R2, 'b'), lambda d: d.update(diar_manifest_sha256='e'*64))),
    ('C13 driver b record missing', R2, 'reject', lambda: (P/driver(R2, 'b')).unlink()),
    ('C14 A tree decode exit 1', R2, 'reject', lambda: tree_edit(R2, 'a', lambda d: d.update(returncode=1))),
    ('C15 LSMix-1 oracle: both official records removed (modified-tree runs only)', L1, 'reject',
     lambda: [(P/full(L1, s)).unlink() for s in 'ab']),
    ('C16 A record by an older dicow_official_full.py', R2, 'reject',
     lambda: edit(full(R2, 'a'), lambda d: d.update(tool_sha256='0'*64))),
    ('C17 B ran in the modified-tree environment dicow-paper', R1, 'reject',
     lambda: (tree_edit(R1, 'b', lambda d: d.update(official_env='dicow-paper', official_python=paper_python,
                                                     official_command=[paper_python] + d['official_command'][1:])),
              edit(full(R1, 'b'), lambda d: d.update(official_env='dicow-paper')), rebind(R1, 'b'))),
    ('C18 A decode command ran the modified tree ts-asr-cuda-ctc main.py', R1, 'reject',
     lambda: tree_edit(R1, 'a', lambda d: d.update(official_command=[d['official_command'][0], modified_main] + d['official_command'][2:],
                                                   official_tree='src/ts-asr-cuda-ctc'))),
    ('C19 A decode with the oracle config on a DiariZen run (no _diar, no diar cut lists)', R2, 'reject',
     lambda: tree_edit(R2, 'a', lambda d: d.update(official_command=[c.replace('dicow_v3_beam_joint_diar', 'dicow_v3_beam_joint')
                                                                     for c in d['official_command'] if 'diar_cutsets' not in c]))),
    ('C20 A tree record: sessions table empty', R2, 'reject', lambda: tree_edit(R2, 'a', lambda d: d.update(sessions={}))),
]


launcher = lambda run, s: f"{INP}/dicow-launcher-batch{'-b' if s == 'b' else ''}-{run}.json"
SDM = 'dicow-ami-sdm-oracle-ctc-native'
cases += [
    ('L01 LSMix-2 DiariZen: launcher record b missing', R2, 'reject', lambda: (P/launcher(R2, 'b')).unlink()),
    ('L02 LSMix-1 oracle: launcher record a by an older dicow_launcher_batch.py', L1, 'reject',
     lambda: edit(launcher(L1, 'a'), lambda d: d.update(tool_sha256='0'*64))),
    ('L03 AMI SDM oracle: 8-process value b outside the tolerance (14.65)', SDM, 'reject',
     lambda: edit(launcher(SDM, 'b'), lambda d: d.update(tcpWER_percent_eight_process=14.65))),
    ('L04 LSMix-2 DiariZen: launcher a counted another item number (even)', R2, 'reject',
     lambda: edit(launcher(R2, 'a'), lambda d: d.update(items=5206, odd=False, needed=False))),
    ('L05 LSMix-2 DiariZen: launcher a ran on another cut set', R2, 'reject',
     lambda: edit(launcher(R2, 'a'), lambda d: d.update(diar_manifest_sha256='e'*64))),
    ('L06 AMI SDM oracle: launcher a ran before the decode it compares with', SDM, 'reject',
     lambda: edit(launcher(SDM, 'a'), lambda d: d.update(started_unix=0))),
    ('L07 (re-audit N09) AMI SDM oracle: launcher a claims identical, its attempt does not exist', SDM, 'reject',
     lambda: edit(launcher(SDM, 'a'), lambda d: d.update(identical_to_single_process=True, attempt='/nonexistent/attempt-001'))),
    ('L08 (re-audit N09b) AMI SDM oracle: launcher b invents 14.45, re-score folder missing', SDM, 'reject',
     lambda: edit(launcher(SDM, 'b'), lambda d: d.update(tcpWER_percent_eight_process=14.45, rescore_folder='/nonexistent/sdm_TS3003d'))),
    ('L09 AMI SDM oracle: launcher a claims a different batch than [last item, item 0]', SDM, 'reject',
     lambda: edit(launcher(SDM, 'a'), lambda d: d.update(batch_items=['sdm_TS3003d:MTD011UID', 'sdm_EN2002a:FEO070']))),
    ('L10 AMI SDM oracle: launcher a re-scored session counts altered (759 kept instead of 763)', SDM, 'reject',
     lambda: edit(launcher(SDM, 'a'), lambda d: d.update(session_eight_process=[759, 5267]))),
    ('L11 LSMix-1 DiariZen: launcher b claims identical though its decode is another attempt', 'dicow-lsmix-1-diar-direct-ctc-native', 'reject',
     lambda: edit(launcher('dicow-lsmix-1-diar-direct-ctc-native', 'b'), lambda d: d.update(attempt=d['attempt'].replace('lsmix-1', 'lsmix-2')))),
    ('L12 (re-audit N24c) AMI SDM DiariZen: driver record a points at the failed OOM attempt-001, counts and cut set kept', 'dicow-ami-sdm-diar-direct-ctc-native', 'reject',
     lambda: edit(driver('dicow-ami-sdm-diar-direct-ctc-native', 'a'), lambda d: d.update(attempt=d['attempt'].replace('attempt-002', 'attempt-001'),
                  driver_command=[c.replace('attempt-002', 'attempt-001') for c in d['driver_command']]))),
    ('L13 (re-audit N22) AMI SDM oracle: launcher a single-process session altered', SDM, 'reject',
     lambda: edit(launcher(SDM, 'a'), lambda d: d.update(session_single_process=[700, 5267]))),
    ('L14 (re-audit P2B-m4) LSMix-2 oracle: launcher record b truncated (unreadable)', 'dicow-lsmix-2-oracle-ctc-native', 'reject',
     lambda: (P/launcher('dicow-lsmix-2-oracle-ctc-native', 'b')).write_text('{"run": ')),
]


def row_status(run):
    rows = [r for r in csv.DictReader((P/'evidence/results.csv').open()) if r['model'] == 'dicow' and r['evidence'] == run]
    master = [r for r in csv.DictReader((P/'master_evaluation.csv').open()) if r['model'] == 'dicow' and
              any(run in e for e in json.loads(r['evidence_path']))] if (P/'master_evaluation.csv').is_file() else []
    return ([(r['status'], r['observed'], r['independent_observed'], r['independent']) for r in rows],
            [(r['status'], r['environment_a_score'], r['environment_b_score']) for r in master])


results = []
only = sys.argv[3:]  # optional case-id prefixes
for name, run, expect, mutate in cases:
    if only and not any(name.startswith(o) for o in only):
        continue
    created.clear()
    subprocess.run(['git', 'checkout', '-q', 'HEAD', '--', INP, *TABLES], cwd=P, check=True)
    mutate()
    done = subprocess.run(['nice', '-n', '10', sys.executable, GUARD, str(P), str(P/'tools/results.py')], cwd=P, capture_output=True, text=True)
    error = (done.stderr.strip().splitlines() or [''])[-1]
    results_rows, master_rows = row_status(run)
    shows_pass = done.returncode == 0 and any(m[0] == 'PASS' for m in master_rows)
    verdict = 'accept' if shows_pass else 'reject'
    item = dict(case=name, run=run, expected=expect, got=verdict, behaves=verdict == expect, results_py_exit=done.returncode,
                error=error if done.returncode else None, results_csv=results_rows, master=master_rows,
                guard_lines=[l for l in done.stderr.splitlines() if l.startswith('GUARD') and 'allowed lock' not in l])
    results.append(item)
    print(('ok  ' if item['behaves'] else 'GAP ') + name, '->', verdict, f'(exit {done.returncode}; {master_rows}; {error if done.returncode else ""})', flush=True)
    for rel in created:
        tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', rel], cwd=P, capture_output=True).returncode == 0
        if not tracked:
            (P/rel).unlink(missing_ok=True)
subprocess.run(['git', 'checkout', '-q', 'HEAD', '--', INP, *TABLES], cwd=P, check=True)
OUT.write_text(json.dumps(dict(sandbox=str(P), cases=results, behaving=sum(r['behaves'] for r in results), total=len(results)), indent=1) + '\n')
print(sum(r['behaves'] for r in results), '/', len(results), 'cases behave as a correct verifier should')
