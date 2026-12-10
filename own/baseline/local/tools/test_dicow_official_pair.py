"""Negative tests of tools/publish_protocol_audit.dicow_official_pair (2026-11-29, user message "DiCoW Completion & Verdict-Code
Conflict Resolution" §1): the official-tree A/B check behind a DiCoW PASS (every dataset) must accept the real records of a passed
condition and reject a wrong run, a missing A or B record, another checkpoint, an incomplete evaluation, a stale record, a
modified-tree (history) pair, a missing scored roster and a score other than the row's. Every case runs on copies in a temporary
folder; no real file is changed. A DiariZen-segment RUN is tested on its own real driver records. Amendment v3 (2026-11-30):
the check is dicow_official_evidence end to end (tree records, decode attempts, launcher records), so the workspace also holds the
launcher records and the four DiCoW tools, and the synthetic relabelled DiariZen copy of v2 is dropped (a relabelled oracle decode
is, correctly, not an official DiariZen-segment decode); the end-to-end cases are evidence/verdict-code-fix-20261129/v3/adversarial_v3.py.

    python3 tools/test_dicow_official_pair.py [RUN]        (default dicow-ami-sdm-oracle-ctc-native; exit 0 only if every case behaves)
"""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import publish_protocol_audit as p  # noqa: E402

real = p.base
run = sys.argv[1] if len(sys.argv) > 1 else 'dicow-ami-sdm-oracle-ctc-native'
hub = json.loads((real/'locks/hub.json').read_text())
commit = json.loads((real/'locks/sources.json').read_text())['ts-asr']['commit']
rows = {(r['evidence'], r['condition']): r for r in __import__('csv').DictReader((real/'evidence/results.csv').open()) if r['model'] == 'dicow'}
names = lambda r, s: [f'evidence/inputs/dicow-official-full{"-b" if s == "b" else ""}-{r}.json', f'evidence/inputs/dicow-official-tree-condition-{s}-{r}.json']
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
drivers = lambda r: [f"evidence/inputs/dicow-official-diarizen-driver{x}-{r}.json" for x in ('', '-b')]
score = lambda r: f'.artifacts/outputs/{r}/score.json'
launchers = lambda r: [f"evidence/inputs/dicow-launcher-batch{x}-{r}.json" for x in ('', '-b')]


def official_row(r):
    a, b = (json.loads((real/names(r, s)[0]).read_text()) for s in 'ab')
    return dict(model='dicow', evidence=r, independent='dicow-official-full-b-'+r, checkpoint=hub['dicow']['revision'],
                observed=a['tcpWER_percent'], independent_observed=b['tcpWER_percent'])


def check(folder, row, ck=None):
    p.base = folder
    p.file_hash.cache_clear()
    try:
        return p.dicow_official_pair(row, ck or row['checkpoint'], hub, commit), None
    except (AssertionError, FileNotFoundError, KeyError) as error:
        return None, f'{type(error).__name__}: {error}'
    finally:
        p.base = real
        p.file_hash.cache_clear()


def workspace(r):
    folder = Path(tempfile.mkdtemp(prefix='dicow-pair-test-'))
    (folder/'evidence/inputs').mkdir(parents=True)
    (folder/'tools').mkdir()
    for tool in p.DICOW_TOOLS:
        shutil.copy2(real/tool, folder/tool)
    for s in 'ab':
        for name in names(r, s):
            shutil.copy2(real/name, folder/name)
    for name in (drivers(r) if '-diar' in r else []) + launchers(r):
        shutil.copy2(real/name, folder/name)
    (folder/score(r)).parent.mkdir(parents=True)
    shutil.copy2(real/score(r), folder/score(r))  # the scored run's recording count (a real file, no link into .artifacts)
    return folder


def edit(folder, name, change, rebind=False):
    path = folder/name
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data, indent=1) + '\n')
    if rebind:  # keep the official record's binding of this file valid, so only the intended check can fail
        side = 'b' if '-condition-b-' in name else 'a'
        full = folder/names(data.get('production_run', run), side)[0]
        record = json.loads(full.read_text())
        record['evidence_sha256'][name] = sha(path)
        full.write_text(json.dumps(record, indent=1) + '\n')


base_row = official_row(run)
OTHER = 'dicow-lsmix-1-oracle-ctc-native' if run == 'dicow-ami-ihm-oracle-ctc-native' else 'dicow-ami-ihm-oracle-ctc-native'  # re-audit P2A-m4
A, TA = names(run, 'a')
B, TB = names(run, 'b')
cases = [
    ('real records of the passed condition', True, lambda f, r: None),
    ('row names another run (wrong run ID)', False, lambda f, r: r.update(evidence=OTHER)),
    ('row B is the modified-tree history run', False, lambda f, r: r.update(independent='dicow-independent-ami-sdm-oracle-native')),
    ('A record of another run', False, lambda f, r: edit(f, A, lambda d: d.update(run=OTHER))),
    ('A record missing', False, lambda f, r: (f/A).unlink()),
    ('B record missing', False, lambda f, r: (f/B).unlink()),
    ('installations swapped', False, lambda f, r: edit(f, B, lambda d: d.update(installation='a'))),
    ('row checkpoint is another revision', False, lambda f, r: r.update(checkpoint='0'*40)),
    ('decode used another model folder', False, lambda f, r: edit(f, TA, lambda d: d.update(official_command=[
        c.replace('/models/dicow', '/models/other') for c in d['official_command']]), rebind=True)),
    ('A not passed', False, lambda f, r: edit(f, A, lambda d: d.update(passed=False))),
    ('B not the whole condition', False, lambda f, r: edit(f, B, lambda d: d.update(whole_condition=False))),
    ('A covers one recording fewer than the condition', False, lambda f, r: edit(f, A, lambda d: d.update(recordings=d['recordings'] - 1))),
    ('A and B count other than the scored run', False, lambda f, r: [edit(f, x, lambda d: d.update(recordings=d['recordings'] + 1,
                                                                   condition_recordings=d['condition_recordings'] + 1)) for x in (A, B)]),
    # integrity gate 2026-11-30: the modified-tree scored folder is not evidence of an official PASS, so its absence must not matter
    ('modified-tree scored roster (score.json) missing: not evidence, still accepted', True, lambda f, r: (f/score(run)).unlink()),
    ('B tree decode exit 1', False, lambda f, r: edit(f, TB, lambda d: d.update(returncode=1), rebind=True)),
    ('A written by an older tool version', False, lambda f, r: edit(f, A, lambda d: d.update(tool_sha256='0'*64))),
    ('launcher record a missing', False, lambda f, r: (f/launchers(run)[0]).unlink()),
    ('launcher record b by an older tool version', False, lambda f, r: edit(f, launchers(run)[1], lambda d: d.update(tool_sha256='0'*64))),
    ('B bound tree record changed after the fact', False, lambda f, r: edit(f, TB, lambda d: d.update(tcpWER_percent=1.0))),
    ('A from another source commit', False, lambda f, r: edit(f, A, lambda d: d.update(official_commit='0'*40))),
    ('row score differs from the A record', False, lambda f, r: r.update(observed=float(r['observed']) + 0.01)),
    ('A and B from the same installation environment', False, lambda f, r: edit(f, B, lambda d: d.update(official_env='dicow-official-torch270'))),
]


def diar_workspace(r):
    """The same records re-labelled as a DiariZen-segment run, with the two driver records the branch requires (synthetic)."""
    folder, d = workspace(r), r.replace('-oracle-', '-diar-direct-')
    fake = 'f'*64
    for s in 'ab':
        old_full, old_tree = names(r, s)
        new_full, new_tree = names(d, s)
        tree = json.loads((folder/old_tree).read_text()); tree['production_run'] = d
        (folder/new_tree).write_text(json.dumps(tree, indent=1) + '\n')
        full = json.loads((folder/old_full).read_text())
        full.update(run=d, diarization_manifest_sha256=fake, evidence_sha256={new_tree: sha(folder/new_tree)})
        (folder/new_full).write_text(json.dumps(full, indent=1) + '\n')
        (folder/old_full).unlink(); (folder/old_tree).unlink()
        if s == 'a':
            (folder/score(d)).parent.mkdir(parents=True)
            shutil.copy2(folder/score(r), folder/score(d))
        driver = f"evidence/inputs/dicow-official-diarizen-driver{'-b' if s == 'b' else ''}-{d}.json"
        (folder/driver).write_text(json.dumps(dict(run=d, installation=s, passed=True, diar_manifest_sha256=fake)) + '\n')
    return folder, d


REAL_DIAR = '-diar' in run  # a real DiariZen-segment run: its own driver records; otherwise a synthetic relabelled copy
D = run if REAL_DIAR else run.replace('-oracle-', '-diar-direct-')
DA, DB = drivers(D)
diar_cases = [
    ('DiariZen run with both passed driver records', True, lambda f, r: None),
    ('DiariZen run, driver a missing', False, lambda f, r: (f/DA).unlink()),
    ('DiariZen run, driver b not passed', False, lambda f, r: edit(f, DB, lambda d: d.update(passed=False))),
    ('DiariZen run, decode read other segments', False, lambda f, r: edit(f, DA, lambda d: d.update(diar_manifest_sha256='e'*64))),
    ('DiariZen run, driver of the other installation', False, lambda f, r: edit(f, DB, lambda d: d.update(installation='a'))),
]
results, ok = [], True
for name, expect, mutate in cases + (diar_cases if REAL_DIAR else []):
    if (name, expect, mutate) in diar_cases and not REAL_DIAR:
        folder, label = diar_workspace(run)
        row = dict(copy.deepcopy(base_row), evidence=label, independent='dicow-official-full-b-'+label)
    else:
        folder, row = workspace(run), copy.deepcopy(base_row)
    mutate(folder, row)
    files, error = check(folder, row)
    accepted = files is not None
    good = accepted == expect
    ok &= good
    results.append(dict(case=name, expected='accept' if expect else 'reject', got='accept' if accepted else 'reject', ok=good,
                        detail=error or files))
    shutil.rmtree(folder)
    print(('ok  ' if good else 'FAIL'), name, '->', 'accept' if accepted else 'reject', '' if accepted else f'({error})', flush=True)
out = dict(run=run, tool_sha256=sha(Path(p.__file__)), cases=results, passed=ok)
target = real/'evidence/inputs'/f'dicow-official-pair-negative-tests-{run}.json'
target.write_text(json.dumps(out, indent=1, default=str) + '\n')
print(sum(r['ok'] for r in results), '/', len(results), 'cases behave;', 'PASSED' if ok else 'FAILED', target)
sys.exit(0 if ok else 1)
