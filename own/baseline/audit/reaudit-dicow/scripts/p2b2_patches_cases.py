"""Independent DiCoW re-audit, phase 2b part 2 (copy of p2b_patches_cases.py for v5 as applied at 61b380d90; N00e now a baseline, N24 dropped as obsolete, L14 truncated record added): record-level adversarial cases (phase-2a cases + launcher cases L*), run directly against the patched
tools/publish_protocol_audit.dicow_official_evidence of a SANDBOX copy (never the real package).

    python3 p2b_patches_cases.py SANDBOX_PACKAGE_ROOT OUT_JSON

Each case edits COPIES of the records in the sandbox's evidence/inputs, calls dicow_official_evidence(run, commit) in a fresh
interpreter (no lru_cache carry-over), records whether it reports a problem ("reject") or not ("accept"), then restores the
records with git checkout and deletes files the case created.  expected 'reject' = a correct verifier must find a problem.
Read-only towards .artifacts (the function only reads).  CUDA hidden.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

P = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
assert not str(P).startswith('/home/yereum/proj/multi-speaker/own/baseline'), 'sandbox only'
ROOT = '/home/yereum/speech-official-XyMSS1'
INP = 'evidence/inputs'
full = lambda run, s: f"{INP}/dicow-official-full{'-b' if s == 'b' else ''}-{run}.json"
tree = lambda run, s: f'{INP}/dicow-official-tree-condition-{s}-{run}.json'
driver = lambda run, s: f"{INP}/dicow-official-diarizen-driver{'-b' if s == 'b' else ''}-{run}.json"
launch = lambda run, s: f"{INP}/dicow-launcher-batch{'-b' if s == 'b' else ''}-{run}.json"
sha = lambda rel: hashlib.sha256((P/rel).read_bytes()).hexdigest()
created = []
originals = {}  # bytes of every file a case writes, restored afterwards (covers untracked records too)


def load(rel):
    return json.loads((P/rel).read_text())


def save(rel, data):
    if rel not in originals:
        originals[rel] = (P/rel).read_bytes() if (P/rel).exists() else None
    if not (P/rel).exists():
        created.append(rel)
    (P/rel).write_text(json.dumps(data, indent=1) + '\n')


def edit(rel, change):
    d = load(rel)
    change(d)
    save(rel, d)


def rebind(run, s):
    edit(full(run, s), lambda d: d.update(evidence_sha256={tree(run, s): sha(tree(run, s))}))


def tree_edit(run, s, change):
    edit(tree(run, s), change)
    rebind(run, s)


SDD, IHD = 'dicow-ami-sdm-diar-direct-ctc-native', 'dicow-ami-ihm-diar-direct-ctc-native'
SDM, IHM, L1D, L2D, L2O = ('dicow-ami-sdm-oracle-ctc-native', 'dicow-ami-ihm-oracle-ctc-native', 'dicow-lsmix-1-diar-direct-ctc-native',
                           'dicow-lsmix-2-diar-direct-ctc-native', 'dicow-lsmix-2-oracle-ctc-native')


def copy_launcher_a_to_b(run, keep_b_fields=()):
    a, b = load(launch(run, 'a')), load(launch(run, 'b'))
    new = dict(a, installation='b')
    for k in keep_b_fields:
        if k in b:
            new[k] = b[k]
    save(launch(run, 'b'), new)


def recompute_eight(d, delta):
    t = load(tree(SDD, 'a'))
    sessions = {k: list(v) for k, v in t['sessions'].items()}
    sessions['sdm_TS3003d'] = d['session_eight_process']
    e, n = sum(v[0] for v in sessions.values()), sum(v[1] for v in sessions.values())
    d['tcpWER_percent_eight_process'] = 100*e/n


def truncate(rel):
    if rel not in originals:
        originals[rel] = (P/rel).read_bytes() if (P/rel).exists() else None
    data = (P/rel).read_bytes()
    (P/rel).write_bytes(data[:len(data)//2])


def driver_cutset_copy(run, s):
    import shutil
    d = load(driver(run, s))
    dst = P/'tmp-cutset'/Path(d['diar_manifest']).name
    dst.parent.mkdir(exist_ok=True)
    shutil.copy(d['diar_manifest'], dst)
    created_dirs.append(dst.parent)
    edit(driver(run, s), lambda x: x.update(diar_manifest=str(dst)))
    tree_edit(run, s, lambda x: x.update(diarization_manifest=str(dst), official_command=[c.replace(d['diar_manifest'], str(dst)) for c in x['official_command']]))


def driver_cutset_symlink(run, s):
    d = load(driver(run, s))
    dst = P/'tmp-cutset-link'/Path(d['diar_manifest']).name
    dst.parent.mkdir(exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(d['diar_manifest'])
    created_dirs.append(dst.parent)
    edit(driver(run, s), lambda x: x.update(diar_manifest=str(dst)))
    tree_edit(run, s, lambda x: x.update(diarization_manifest=str(dst), official_command=[c.replace(d['diar_manifest'], str(dst)) for c in x['official_command']]))


created_dirs = []


def started_before_decode(run, s):
    t = load(tree(run, s))
    edit(launch(run, s), lambda d: d.update(started_unix=t['started_unix'] + 1))


cases = [
    ('N00 baseline LSMix-2 DiariZen (real records)', L2D, 'accept', lambda: None),
    ('N00b baseline AMI SDM oracle (real records)', SDM, 'accept', lambda: None),
    ('N00c baseline AMI IHM-mix oracle (real records)', IHM, 'accept', lambda: None),
    ('N01 launcher record a missing', L2D, 'reject', lambda: (P/launch(L2D, 'a')).unlink()),
    ('N02 launcher record b by another tool version', L2D, 'reject', lambda: edit(launch(L2D, 'b'), lambda d: d.update(tool_sha256='0'*64))),
    ('N02b launcher record b = the superseded LSMix-2 oracle record (older tool)', L2O, 'reject',
     lambda: save(launch(L2O, 'b'), load(f'{INP}/dicow-launcher-batch-b-{L2O}-superseded-20261130.json'))),
    ('N03 launcher record a for another cut set', L2D, 'reject',
     lambda: edit(launch(L2D, 'a'), lambda d: d.update(diar_manifest_sha256='e'*64))),
    ('N04 launcher check started before the decode finished', L2D, 'reject', lambda: started_before_decode(L2D, 'a')),
    ('N05 odd count, last batch differs, no re-score', SDM, 'reject',
     lambda: edit(launch(SDM, 'a'), lambda d: [d.pop(k, None) for k in ('rescore_returncode', 'tcpWER_percent_eight_process')])),
    ('N05b odd count, re-score failed (rescore_returncode 1)', SDM, 'reject', lambda: edit(launch(SDM, 'a'), lambda d: d.update(rescore_returncode=1))),
    ('N07 launcher b = copy of a (installation relabelled), odd DiariZen count', L2D, 'reject', lambda: copy_launcher_a_to_b(L2D)),
    ('N07b launcher b = copy of a with b cut-set fields, mini decode in env A', L1D, 'reject',
     lambda: copy_launcher_a_to_b(L1D, ('diar_manifest', 'diar_manifest_sha256'))),
    ('N07c launcher b = copy of a, even count (nothing decoded)', L2O, 'accept', lambda: copy_launcher_a_to_b(L2O)),
    ('N08 odd count, identical claimed but mini decode exit 1', L1D, 'reject', lambda: edit(launch(L1D, 'a'), lambda d: d.update(returncode=1))),
    ('N09 odd count, identical claimed, mini decode attempt does not exist (unexecuted side)', SDM, 'reject',
     lambda: edit(launch(SDM, 'a'), lambda d: d.update(identical_to_single_process=True, attempt='/nonexistent/attempt-001', reused_decode=None,
                                                         segments=[0, 0]))),
    ('N09b odd count, re-score claimed, re-score folder does not exist and 8-process value invented', SDM, 'reject',
     lambda: edit(launch(SDM, 'a'), lambda d: d.update(rescore_folder='/nonexistent', tcpWER_percent_eight_process=14.45, session_eight_process=[781, 5267]))),
    ('N10 decode attempt in the modified-tree outputs', L2O, 'reject',
     lambda: tree_edit(L2O, 'a', lambda d: d.update(official_attempt=f'{ROOT}/outputs/{L2O}/group-00000/attempt-001'))),
    ('N11 A and B decode attempts are the same folder', L2O, 'reject',
     lambda: tree_edit(L2O, 'b', lambda d: d.update(official_attempt=load(tree(L2O, 'a'))['official_attempt']))),
    ('N12 B interpreter spelled differently, resolving to env A', L2O, 'reject',
     lambda: tree_edit(L2O, 'b', lambda d: d.update(official_python=f'{ROOT}/env/dicow-official-torch270-b/../dicow-official-torch270/bin/python'))),
    ('N12b B interpreter via a relative spelling of env B', L2O, 'reject',
     lambda: tree_edit(L2O, 'b', lambda d: d.update(official_python='env/dicow-official-torch270-b/bin/python'))),
    ('N17 decode attempt is a copy outside the official folder (sandbox path)', L2O, 'reject',
     lambda: tree_edit(L2O, 'a', lambda d: d.update(official_attempt=str(P/'tmp-attempt-001')))),
    ('N20 launcher items wrong', L2D, 'reject', lambda: edit(launch(L2D, 'b'), lambda d: d.update(items=5206, odd=False, needed=False))),
    ('N21 even count, launcher claims a decode', L2O, 'reject', lambda: edit(launch(L2O, 'a'), lambda d: d.update(needed=True))),
    ('N22 re-scored, single-process value differs from the record', SDM, 'reject',
     lambda: edit(launch(SDM, 'b'), lambda d: d.update(tcpWER_percent_single_process=14.43))),
    ('N23 record official_tree with a trailing slash', L2O, 'reject',
     lambda: edit(full(L2O, 'a'), lambda d: d.update(official_tree='src/ts-asr-pristine-4f100c039dd1/'))),
    ('N25 tree record of another commit but blob count kept', L2O, 'reject', lambda: tree_edit(L2O, 'a', lambda d: d.update(official_commit='0'*40))),
    ('N26 record tcpWER rounded (1e-6 off main.py)', L2O, 'reject', lambda: edit(full(L2O, 'a'), lambda d: d.update(tcpWER_percent=d['tcpWER_percent'] + 1e-6))),
    ('N27 launcher record of another run copied in', L2O, 'reject',
     lambda: save(launch(L2O, 'a'), dict(load(launch('dicow-lsmix-1-oracle-ctc-native', 'a'))))),
    ('N00d baseline AMI SDM DiariZen (real records)', SDD, 'accept', lambda: None),
    ('N00e baseline AMI IHM-mix DiariZen (real records, B now written)', IHD, 'accept', lambda: None),
    ('N00f baseline LSMix-1 oracle (real records)', 'dicow-lsmix-1-oracle-ctc-native', 'accept', lambda: None),
    ('N00g baseline LSMix-1 DiariZen (real records)', L1D, 'accept', lambda: None),
    ('N00h baseline LSMix-2 oracle (real records)', L2O, 'accept', lambda: None),
    ('L01 launcher mini_manifest_sha256 changed in the record (AMI SDM DiariZen)', SDD, 'reject',
     lambda: edit(launch(SDD, 'a'), lambda d: d.update(mini_manifest_sha256='0'*64))),
    ('L01b launcher mini_diar_manifest_sha256 changed in the record', SDD, 'reject',
     lambda: edit(launch(SDD, 'b'), lambda d: d.update(mini_diar_manifest_sha256='0'*64))),
    ('L02 claimed batch is not [last cut last speaker, first cut first speaker] (order swapped)', SDD, 'reject',
     lambda: edit(launch(SDD, 'a'), lambda d: d.update(batch_items=list(reversed(d['batch_items']))))),
    ('L02b claimed batch names another speaker of the last cut', SDD, 'reject',
     lambda: edit(launch(SDD, 'a'), lambda d: d.update(batch_items=['sdm_TS3003d:0', d['batch_items'][1]]))),
    ('L03 8-process value 1e-6 off the recomputed one', SDD, 'reject',
     lambda: edit(launch(SDD, 'a'), lambda d: d.update(tcpWER_percent_eight_process=d['tcpWER_percent_eight_process'] + 1e-6))),
    ('L04 session_eight_process errors and 8-process value changed consistently (only a re-score can see it)', SDD, 'accept-by-design',
     lambda: edit(launch(SDD, 'a'), lambda d: d.update(session_eight_process=[d['session_eight_process'][0] + 5, d['session_eight_process'][1]],
                                                       tcpWER_percent_eight_process=100*(12969 + 0)/1.0 if False else None) or recompute_eight(d, 5))),
    ('L05 launcher attempt = the whole decode attempt folder', SDD, 'reject',
     lambda: edit(launch(SDD, 'a'), lambda d: d.update(attempt=load(tree(SDD, 'a'))['official_attempt']))),
    ('L06 odd count recorded as needed=false (nothing decoded)', SDD, 'reject', lambda: edit(launch(SDD, 'a'), lambda d: d.update(needed=False))),
    ('L07 identical claimed true although the 8-process hypothesis differs', SDD, 'reject',
     lambda: edit(launch(SDD, 'b'), lambda d: d.update(identical_to_single_process=True))),
    ('L07b identical claimed false although the hypotheses agree (LSMix-1 DiariZen)', L1D, 'reject',
     lambda: edit(launch(L1D, 'a'), lambda d: d.update(identical_to_single_process=False))),
    ('L08 re-score folder of the AMI SDM oracle check (other attempt, same session id)', SDD, 'reject',
     lambda: edit(launch(SDD, 'a'), lambda d: d.update(rescore_folder=load(launch(SDM, 'a'))['rescore_folder']))),
    ('L09 DiariZen launcher record pointing at the oracle mini decode (same launcher folder)', SDD, 'reject',
     lambda: edit(launch(SDD, 'a'), lambda d: d.update({k: load(launch(SDM, 'a')).get(k) for k in ('attempt', 'mini_manifest_sha256', 'rescore_folder', 'batch_in_mini', 'mini_cuts')}))),
    ('L10 re-scored session length changed (counts inconsistent)', SDD, 'reject',
     lambda: edit(launch(SDD, 'a'), lambda d: d.update(session_eight_process=[d['session_eight_process'][0], d['session_eight_process'][1] + 1]))),
    ('L11 launcher record of the AMI SDM DiariZen check copied a -> b (b relabelled)', SDD, 'reject', lambda: copy_launcher_a_to_b(SDD)),
    ('N24b driver b of AMI SDM DiariZen replaced by its failed-oom record relabelled passed', SDD, 'reject',
     lambda: save(driver(SDD, 'b'), dict(load(f'{INP}/dicow-official-diarizen-driver-b-{SDD}-failed-oom-20261130-0210.json'), passed=True, whole_condition=True))),
    ('N24c driver a of AMI SDM DiariZen pointing at the failed attempt-001 folder, counts kept', SDD, 'reject',
     lambda: edit(driver(SDD, 'a'), lambda d: d.update(attempt=d['attempt'].replace('attempt-002', 'attempt-001'),
                                                       driver_command=[c.replace('attempt-002', 'attempt-001') for c in d['driver_command']]))),
    ('N22b launcher session_single_process differs from the whole decode session', SDD, 'reject',
     lambda: edit(launch(SDD, 'a'), lambda d: d.update(session_single_process=[d['session_single_process'][0] + 7, d['session_single_process'][1]]))),
    ('L12 rescore_returncode missing (re-score not shown to have run)', SDD, 'reject', lambda: edit(launch(SDD, 'b'), lambda d: d.pop('rescore_returncode', None))),
    ('L14 launcher record a truncated (unreadable JSON)', SDD, 'reject', lambda: truncate(launch(SDD, 'a'))),
    ('L14b driver record b truncated (unreadable JSON)', IHD, 'reject', lambda: truncate(driver(IHD, 'b'))),
    ('L14c tree record a truncated (unreadable JSON)', L2O, 'reject', lambda: truncate(tree(L2O, 'a'))),
    ('N24d driver a cut set path pointing at a copy outside the attempt (same bytes)', SDD, 'reject', lambda: driver_cutset_copy(SDD, 'a')),
    ('N24e driver a cut set replaced by a symlink inside the attempt? (record names a symlink path in the sandbox)', SDD, 'reject', lambda: driver_cutset_symlink(SDD, 'a')),
]

CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1] + '/tools')
import publish_protocol_audit as p
commit = json.loads(open(sys.argv[1] + '/locks/sources.json').read())['ts-asr']['commit']
r = p.dicow_official_evidence(sys.argv[2], commit)
print(json.dumps(dict(problems=r['problems'], a=r.get('a'), b=r.get('b'), eight_a=r.get('eight_a'), eight_b=r.get('eight_b'))))
"""
results = []
only = sys.argv[3:]
for name, run, expect, mutate in cases:
    if only and not any(name.startswith(o) for o in only):
        continue
    created.clear()
    originals.clear()
    subprocess.run(['git', 'checkout', '-q', 'HEAD', '--', INP], cwd=P, check=True)
    try:
        mutate()
        done = subprocess.run(['nice', '-n', '10', sys.executable, '-c', CHILD, str(P), run], cwd=P, capture_output=True, text=True,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        got = json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else dict(problems=['CRASH ' + done.stderr.strip()[-300:]])
    finally:
        for rel, data in originals.items():
            if data is not None:
                (P/rel).write_bytes(data)
        for rel in created:
            if subprocess.run(['git', 'ls-files', '--error-unmatch', rel], cwd=P, capture_output=True).returncode:
                (P/rel).unlink(missing_ok=True)
        import shutil
        for d in created_dirs:
            shutil.rmtree(d, ignore_errors=True)
        created_dirs.clear()
    verdict = 'reject' if got['problems'] else 'accept'
    item = dict(case=name, run=run, expected=expect, got=verdict, behaves=verdict == expect.replace('-by-design', ''), problems=got['problems'][:4],
                values=[got.get('a'), got.get('b'), got.get('eight_a'), got.get('eight_b')])
    results.append(item)
    print(('ok  ' if item['behaves'] else 'GAP ') + name, '->', verdict, item['problems'][:2] if got['problems'] else item['values'], flush=True)
subprocess.run(['git', 'checkout', '-q', 'HEAD', '--', INP], cwd=P, check=True)
OUT.write_text(json.dumps(dict(sandbox=str(P), cases=results, behaving=sum(r['behaves'] for r in results), total=len(results)), indent=1) + '\n')
print(sum(r['behaves'] for r in results), '/', len(results), 'cases behave as a correct verifier should')
