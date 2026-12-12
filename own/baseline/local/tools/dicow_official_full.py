"""DiCoW: the UNTOUCHED official tree in an official torch 2.7.0 installation decodes one whole scored condition in ONE src/main.py
process, and that decode is the condition's measurement (user directive 2026-11-28 §9 DiCoW: the official tree is adopted
directly as the baseline path; identity with the modified production trees is a diagnostic, never a gate).

    python3 tools/dicow_official_full.py RUN [--installation a|b]

RUN is the scored first-installation folder (e.g. dicow-ami-sdm-oracle-ctc-native); it supplies only the condition's cut list.
The decode is `tools/dicow_official_tree_check.py NAME RUN --condition` (both GPU leases; see its docstring for the checks).
Installation a: env/dicow-official-torch270 + src/ts-asr-pristine-4f100c039dd1; b: env/dicow-official-torch270-b +
src/ts-asr-pristine-4f100c039dd1-b (built separately, copied files). Writes evidence/inputs/dicow-official-full[-b]-RUN.json and
exits 0 only if it passed. The record's fields are described in the comment at the end of this file. The scored run's own
outputs are never used as a measurement here: environment A and B values of the condition come from the official records of
installations a and b (tools/results.py).
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
INSTALLATIONS = dict(a=('dicow-official-torch270', root/'src/ts-asr-pristine-4f100c039dd1'),
                     b=('dicow-official-torch270-b', root/'src/ts-asr-pristine-4f100c039dd1-b'))
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('run')
parser.add_argument('--installation', choices=INSTALLATIONS, default='a')
args = parser.parse_args()
env_name, tree = INSTALLATIONS[args.installation]
assert (root/'env'/env_name/'bin/python').is_file(), f'missing environment {env_name}'
assert tree.is_dir(), f'missing official tree {tree}'
run = root/'outputs'/args.run
started = time.time()
# The scored run's groups (completed or not, each with the size of its own cut list): the condition's roster, group by group.
groups = sorted(p.parent.parent.name for p in run.glob('group-*/attempt-*/completed.json'))
expected = {}
for folder in sorted(run.glob('group-*')):
    rosters = sorted(folder.glob('attempt-*/reference.jsonl.gz'))
    with gzip.open(rosters[-1], 'rt') as stream:
        expected[folder.name] = sum(1 for _ in stream)
# ONE official process over the whole condition manifest (resumable only as a whole: a finished, passed decode of this
name = f'condition-{args.installation}-{args.run}'  # installation by the current tool versions is reused, nothing else)
evidence = base/'evidence/inputs'/f'dicow-official-tree-{name}.json'
tools = {t: sha(base/t) for t in ('tools/dicow_official_full.py', 'tools/dicow_official_tree_check.py', 'tools/dicow_runs.py')}
done = json.loads(evidence.read_bytes()) if evidence.is_file() else None
# DiariZen-segment conditions (user overnight directive: segments from the official segment driver): the decode reads the cut set
# tools/dicow_official_diar.py made with utils/diarizen_diar.py in THIS installation; without a passed driver record nothing runs.
extra, driver_sha = [], None
if '-diar' in args.run:
    label = 'dicow-official-diarizen-driver' + ('-b' if args.installation == 'b' else '')
    driver_path = base/'evidence/inputs'/f'{label}-{args.run}.json'
    driver = json.loads(driver_path.read_bytes()) if driver_path.is_file() else {}
    ok = (driver.get('passed') is True and driver.get('installation') == args.installation and driver.get('diar_manifest')
          and Path(driver['diar_manifest']).is_file() and sha(driver['diar_manifest']) == driver.get('diar_manifest_sha256'))
    if not ok:
        print(args.run, args.installation, 'no passed official segment-driver record', driver_path, flush=True)
        groups = []  # nothing is decoded; every group counts as failed below
    else:
        extra, driver_sha = ['--diar-manifest', driver['diar_manifest']], driver['diar_manifest_sha256']
if not (done and done.get('tool_sha256') == tools['tools/dicow_official_tree_check.py'] and done.get('returncode') == 0
        and done.get('official_env') == env_name and done.get('per_session_sums_agree_with_main_py') is True
        and done.get('diarization_manifest_sha256') == driver_sha) and groups and set(groups) == set(expected):
    print(time.strftime('%H:%M:%S'), 'decoding', args.run, 'in one official process with', env_name, flush=True)
    code = subprocess.run([sys.executable, str(base/'tools/dicow_official_tree_check.py'), name, args.run, '--condition', *extra], cwd=base,
                          env=dict(os.environ, DICOW_OFFICIAL_ENV=env_name, DICOW_PRISTINE_TREE=str(tree))).returncode
    done = json.loads(evidence.read_bytes()) if evidence.is_file() else None
    done = done if done and done.get('started_unix', 0) >= started and code == 0 else None
sessions = (done or {}).get('sessions', {})  # session id -> [tcp_errors, tcp_length] of main.py's all_session_wer.csv
# Coverage, group by group: every recording of every scored group must be among the official sessions. A scored run whose
# groups are not all complete has no whole cut list, so nothing is decoded and every group counts as failed; the official
# whole-condition decode itself is a single process, so these groups are bookkeeping, not decode units.
# (Each group's ids follow tools/dicow_runs.py: a MixedCut's own id, otherwise its recording id.)
records = []
for g in sorted(expected):
    with gzip.open(sorted((run/g).glob('attempt-*/reference.jsonl.gz'))[-1], 'rt') as stream:
        ids = [c['id'] if c['type'] == 'MixedCut' else c['recording']['id'] for c in map(json.loads, stream)]
    found = sum(i in sessions for i in ids)
    records.append(dict(group=g, recordings=found, expected_recordings=expected[g], whole_group=found == len(ids) == len(set(ids)),
                        completed_in_scored_run=g in groups, failed=done is None))
decoded = sum(r.get('recordings', 0) for r in records if not r.get('failed'))
whole = bool(groups) and set(groups) == set(expected) and all(not r.get('failed') and r['whole_group'] and r['recordings'] == r['expected_recordings']
                                                              for r in records) and decoded == sum(expected.values())
official = done or {}
whole = whole and decoded == len(sessions) == official.get('condition_recordings')
log_text = Path(official['official_log']).read_text(errors='replace') if official.get('official_log') and Path(official['official_log']).is_file() else ''
ran = official.get('returncode') == 0 and official.get('official_python', '\0') in log_text and any(
    l.strip() and not l.startswith('COMMAND ') for l in log_text.splitlines())
result = dict(run=args.run, installation=args.installation, official_env=env_name, official_tree=str(tree.relative_to(root)),
              official_commit='4f100c039dd14e4a329afb9e5159eba70bd634aa', single_process=True, groups=records, recordings=decoded,
              condition_recordings=sum(expected.values()), whole_condition=whole, official_process_ran=ran,
              passed=bool(whole and ran and official.get('per_session_sums_agree_with_main_py') is True),
              tcp_errors=official.get('tcp_errors'), tcp_length=official.get('tcp_length'), tcpWER_percent=official.get('tcpWER_percent'),
              manifest_sha256=official.get('manifest_sha256'), diarization_manifest_sha256=official.get('diarization_manifest_sha256'),
              identical_to_modified_tree=official.get('identical_to_modified_tree'),
              evidence_sha256={str(evidence.relative_to(base)): sha(evidence)} if evidence.is_file() else {},
              started_unix=started, finished=time.strftime('%Y-%m-%d %H:%M:%S'), tool_sha256=tools['tools/dicow_official_full.py'], tools_sha256=tools)
label = 'dicow-official-full' + ('-b' if args.installation == 'b' else '')
(base/'evidence/inputs'/f'{label}-{args.run}.json').write_text(json.dumps(result, indent=1)+'\n')
print(args.run, args.installation, 'recordings', decoded, '/', result['condition_recordings'], 'whole', whole, 'passed', result['passed'],
      'official tcpWER', result['tcpWER_percent'], flush=True)
sys.exit(0 if result['passed'] else 1)
# Record fields: passed = whole_condition and official_process_ran and main.py's totals agree with its per-session table;
# whole_condition = every group of the scored run complete and every one of its recordings in the official all_session_wer.csv
# (each once, checked by the tree check), as many sessions as the condition has; official_process_ran = exit 0 and a log that
# names the official interpreter and holds the process's own output; tcp_errors / tcp_length / tcpWER_percent = main.py's own
# Metrics line (the condition's official measurement); identical_to_modified_tree = per scored group [identical files, files]
# against the production (modified-tree) outputs, a diagnostic only; evidence_sha256 binds the tree check's record.
# The earlier group-by-group path (one process per 32 recordings) is history only: a group boundary after an odd number of
# speaker instances changes the official per_device_eval_batch_size 2 batches, so it is not the official procedure.
