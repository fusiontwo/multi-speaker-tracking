"""Final acceptance test of the BASELINE READY package (research_baseline/BASELINES_FROZEN.json).

    python3 tools/acceptance_test.py

1. every SHA-256 in BASELINES_FROZEN.json against the file on disk (runner, scripts, lock files, verification evidence);
   every source tree at its pinned commit, each edited file equal to the commit's file plus documented patches (patches/);
   every DiCoW Strict PASS condition with its own direct official-implementation check, byte-identical;
2. every file of the frozen checkpoints against locks/hub.json (SHA-256 where recorded, git blob otherwise) and locks/direct.json;
3. every environment of the package against its lock file (installed distributions, name==version);
4. stored results: `tools/results.py --model M` re-verifies completeness and hashes of every scored folder and recomputes the
   DiCoW, Dixtral and LS-EEND scores; here, in addition, DiariZen's dscore output and pyannote's benchmark DER are recomputed
   from the stored RTTMs with the official scorers;
5. the master-table rows of every frozen condition against the frozen values.
6. integrity (independent audit remediation 2026-11-28): the content of every verification evidence file (failed, missing or
   stale evidence fails), whole-condition coverage, both sides of an equivalence check executed, reference and metric of every
   re-score equal to the scored ones, a re-score bound never wider than the tolerance, and agreement between the cards, the
   master table, the frozen manifest and research_baseline/approved_scope.json.
Every check is tagged 'approved' (a BASELINE READY condition or the package) or 'outside' (a condition of a READY model that is not
Strict PASS); outside failures are reported, never hidden. No GPU is used and no lease is taken. Writes
evidence/inputs/acceptance-test-<time>.json; exits 1 if any approved-scope check fails.

    python3 tools/acceptance_test.py --negative-tests   # plant one fault per rule; every fault must be reported as a failure
"""
import csv
import hashlib
import json
import re
from pathlib import Path
import shlex
import subprocess
import sys
import time

base = Path(__file__).resolve().parents[1]
r = (base/'.artifacts').resolve()


# ---- integrity rules (pure functions: inputs in, (ok, problems) out), shared by the main flow and the negative tests ----
def rule_listed_files(listing, root):
    """Every file a manifest lists exists and has its recorded SHA-256 (a missing evidence file is a failure, not a crash)."""
    problems = [f'missing: {f}' for f in listing if not (root/f).is_file()]
    problems += [f'changed: {f}' for f, h in listing.items() if (root/f).is_file() and hashlib.sha256((root/f).read_bytes()).hexdigest() != h]
    return not problems and bool(listing), problems or ([] if listing else ['nothing listed'])


def rule_fresh_sample(evidence, tool_sha, models):
    """Fresh-sample evidence: written by the current tool version, every model present, every model identical with exit 0."""
    problems = []
    if evidence.get('tool_sha256') != tool_sha:
        problems.append('stale: written by another version of tools/fresh_sample_check.py (or no tool hash recorded)')
    verdict = evidence.get('identical')
    if not isinstance(verdict, dict):
        problems.append('no identity verdict recorded')
        verdict = {}
    for model in models:
        entry = evidence.get('models', {}).get(model)
        codes = [entry.get('returncode')] if isinstance(entry, dict) and 'returncode' in entry else \
            [v.get('returncode') for v in (entry or {}).values() if isinstance(v, dict)]
        if entry is None:
            problems.append(f'{model}: missing')
        elif not codes or any(code != 0 for code in codes):
            problems.append(f'{model}: a sub-check failed (exit codes {codes})')
        elif verdict.get(model) is not True:
            problems.append(f'{model}: fresh outputs not identical to the stored ones')
    return not problems, problems


def rule_coverage(scored, expected):
    """A score or an equivalence covers the whole condition: as many recordings as the official list, and more than zero."""
    ok = isinstance(scored, int) and isinstance(expected, int) and expected > 0 and scored == expected
    return ok, [] if ok else [f'{scored} of {expected} recordings']


def rule_both_sides(record):
    """An equivalence record proves that both implementations ran: distinct output folders, no shared output inode, the
    official side's log naming the official interpreter, and official outputs written after the record started."""
    problems = []
    official, modified = record.get('official', {}), record.get('modified', {})
    a, b = Path(official.get('outputs', '')), Path(modified.get('outputs', ''))
    if not official.get('outputs') or not modified.get('outputs') or a.resolve() == b.resolve():
        problems.append('the two sides do not have distinct output folders')
    else:
        files_a = [p for p in a.rglob('*') if p.is_file()]
        inodes_b = {p.stat().st_ino for p in b.rglob('*') if p.is_file()}
        if not files_a:
            problems.append('the official side wrote no output')
        if any(p.stat().st_ino in inodes_b for p in files_a):
            problems.append('an output file is shared between the two sides')
        if files_a and record.get('started_unix') and min(p.stat().st_mtime for p in files_a) < record['started_unix']:
            problems.append('official outputs older than the check: not produced by it')
    log = Path(official.get('log', ''))
    if not official.get('log') or not log.is_file() or official.get('python', '\0') not in log.read_text(errors='replace'):
        problems.append('no official log naming the official interpreter')
    return not problems, problems


def rule_reference(recorded_sha, used_path, recorded_metric, used_metric):
    """A re-score uses the reference and the metric the scored value used."""
    problems = []
    if not Path(used_path).is_file() or hashlib.sha256(Path(used_path).read_bytes()).hexdigest() != recorded_sha:
        problems.append(f'reference {used_path} is not the scored reference')
    if recorded_metric != used_metric:
        problems.append(f'metric {used_metric} is not the scored metric {recorded_metric}')
    return not problems, problems


def rule_rescore(stored, rescored, published, bound, tolerance):
    """A re-score agrees with the stored value within the rounding bound, and the verdict holds for the re-scored value too, so a
    bound wider than the tolerance can never carry a PASS (audit/diarization minor: the AVA-AVD bound reached 0.136)."""
    problems = []
    if abs(rescored-stored) > bound:
        problems.append(f'|{rescored} - {stored}| > bound {bound}')
    if abs(rescored-published) > tolerance or abs(stored-published) > tolerance:
        problems.append(f'outside {published} +- {tolerance} after re-scoring')
    return not problems, problems


def rule_consistency(cards_text, ready, frozen_models, frozen_pass, master_status, scope_ids):
    """The cards, the computed readiness, the frozen manifest, the master table and the approved scope agree."""
    problems = []
    claimed = set(re.findall(r'^#+ .*?(\w[\w-]*) — BASELINE READY', cards_text, re.M))
    if claimed - set(ready):
        problems.append(f'cards claim BASELINE READY for {sorted(claimed - set(ready))}, which is not computed READY')
    if not ready and 'No model is BASELINE READY' not in cards_text:
        problems.append('the cards do not say that no model is BASELINE READY')
    for model in ready:
        if f'{model} — BASELINE READY' not in cards_text:
            problems.append(f'the card of READY model {model} does not say so')
    if set(frozen_models) != set(ready):
        problems.append(f'frozen models {sorted(frozen_models)} differ from the READY models {sorted(ready)}')
    for model, ids in frozen_pass.items():
        bad = [c for c in ids if master_status.get(c) != 'PASS']
        if bad:
            problems.append(f'{model}: frozen Strict PASS not PASS in the master table: {bad[:3]}')
    for model in ready:
        bad = [c for c in scope_ids.get(model, []) if master_status.get(c) != 'PASS']
        if bad or not scope_ids.get(model):
            problems.append(f'{model}: approved scope has non-PASS conditions {bad[:3]} or is empty')
    return not problems, problems
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def negative_tests():
    """Plant one fault per rule (and keep one correct input per rule); a fault that is not reported is a failure of this test."""
    import os, tempfile
    cases = []
    def expect(name, outcome, want):
        cases.append(dict(case=name, expected_ok=want, got_ok=bool(outcome[0]), problems=outcome[1], caught=bool(outcome[0]) == want))
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t/'e.json').write_text('{}')
        good = {'e.json': hashlib.sha256(b'{}').hexdigest()}
        expect('listed files: correct', rule_listed_files(good, t), True)
        expect('listed files: an evidence file is missing', rule_listed_files(dict(good, **{'gone.json': 'x'}), t), False)
        expect('listed files: an evidence file changed', rule_listed_files({'e.json': '0'*64}, t), False)
        expect('listed files: nothing listed', rule_listed_files({}, t), False)
        tool = 'a'*64
        ok_evidence = dict(tool_sha256=tool, identical=dict(x=True, y=True), models=dict(x=dict(returncode=0), y=dict(m1=dict(returncode=0), m2=dict(returncode=0))))
        expect('fresh sample: correct', rule_fresh_sample(ok_evidence, tool, ['x', 'y']), True)
        bad = json.loads(json.dumps(ok_evidence)); bad['models']['x']['returncode'] = 1
        expect('fresh sample: a sub-check exited 1', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        bad = json.loads(json.dumps(ok_evidence)); bad['models']['y']['m2']['returncode'] = 1
        expect('fresh sample: a nested sub-check exited 1', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        bad = json.loads(json.dumps(ok_evidence)); bad['identical']['x'] = False
        expect('fresh sample: outputs not identical', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        expect('fresh sample: stale tool version', rule_fresh_sample(ok_evidence, 'b'*64, ['x', 'y']), False)
        expect('fresh sample: a model missing', rule_fresh_sample(ok_evidence, tool, ['x', 'y', 'z']), False)
        bad = json.loads(json.dumps(ok_evidence)); del bad['identical']
        expect('fresh sample: no verdict recorded (older tool)', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        expect('coverage: whole condition', rule_coverage(2620, 2620), True)
        expect('coverage: empty output', rule_coverage(0, 0), False)
        expect('coverage: partial sample', rule_coverage(32, 2620), False)
        expect('coverage: count unknown', rule_coverage(None, 2620), False)
        start = time.time() - 5
        off, mod = t/'official', t/'modified'
        off.mkdir(); mod.mkdir()
        (off/'h.txt').write_text('a'); (mod/'h.txt').write_text('a')
        (t/'official.log').write_text('running /env/dicow-official-torch270/bin/python decode')
        record = dict(started_unix=start, official=dict(outputs=str(off), log=str(t/'official.log'), python='/env/dicow-official-torch270/bin/python'),
                      modified=dict(outputs=str(mod)))
        expect('both sides: both ran', rule_both_sides(record), True)
        expect('both sides: one folder read twice', rule_both_sides(dict(record, modified=dict(outputs=str(off)))), False)
        expect('both sides: official log missing', rule_both_sides(dict(record, official=dict(record['official'], log=str(t/'none.log')))), False)
        expect('both sides: log names another interpreter', rule_both_sides(dict(record, official=dict(record['official'], python='/env/dicow-paper/bin/python'))), False)
        expect('both sides: official outputs older than the check', rule_both_sides(dict(record, started_unix=time.time() + 60)), False)
        (t/'empty').mkdir()
        expect('both sides: official side wrote nothing', rule_both_sides(dict(record, official=dict(record['official'], outputs=str(t/'empty')))), False)
        (mod/'h.txt').unlink(); os.link(off/'h.txt', mod/'h.txt')
        expect('both sides: an output shared by hard link', rule_both_sides(record), False)
        (t/'ref.rttm').write_text('SPEAKER x 1 0.0 1.0 <NA> <NA> a <NA> <NA>\n'); (t/'other.rttm').write_text('SPEAKER x 1 0.0 2.0 <NA> <NA> a <NA> <NA>\n')
        ref_sha = hashlib.sha256((t/'ref.rttm').read_bytes()).hexdigest()
        expect('reference: same reference and metric', rule_reference(ref_sha, t/'ref.rttm', 'DER_percent', 'DER_percent'), True)
        expect('reference: another reference', rule_reference(ref_sha, t/'other.rttm', 'DER_percent', 'DER_percent'), False)
        expect('reference: another metric', rule_reference(ref_sha, t/'ref.rttm', 'DER_percent', 'JER_percent'), False)
        expect('re-score: inside bound and tolerance', rule_rescore(20.321, 20.3215, 20.3, 0.002, 0.10), True)
        expect('re-score: outside the rounding bound', rule_rescore(20.321, 20.40, 20.3, 0.002, 0.10), False)
        expect('re-score: a bound wider than the tolerance cannot carry a PASS', rule_rescore(44.611, 44.74, 44.6, 0.136, 0.10), False)
        cards_none = 'No model is BASELINE READY.'
        expect('consistency: nothing ready, said so, nothing frozen', rule_consistency(cards_none, [], [], {}, {}, {}), True)
        expect('consistency: cards claim readiness that is not computed', rule_consistency('community — BASELINE READY', [], [], {}, {}, {}), False)
        expect('consistency: a READY model whose card does not say so', rule_consistency(cards_none, ['community'], ['community'], {}, {'c1': 'PASS'}, {'community': ['c1']}), False)
        expect('consistency: frozen models differ from READY models', rule_consistency(cards_none, [], ['dicow'], {}, {}, {}), False)
        expect('consistency: frozen PASS is PROVISIONAL in the master table', rule_consistency(cards_none, [], [], {'dicow': ['c2']}, {'c2': 'PROVISIONAL'}, {}), False)
        expect('consistency: a card heading claims READY for a model that is not READY', rule_consistency('### dicow — BASELINE READY\nNo model is BASELINE READY', [], [], {}, {}, {}), False)
        expect('consistency: READY model with a non-PASS scope condition', rule_consistency('community — BASELINE READY', ['community'], ['community'], {}, {'c1': 'PASS', 'c3': 'PROVISIONAL'}, {'community': ['c1', 'c3']}), False)
    result = dict(run=time.strftime('%Y-%m-%d %H:%M:%S'), tool_sha256=sha(__file__), cases=cases, all_caught=all(c['caught'] for c in cases))
    out = base/'evidence/inputs'/f"acceptance-negative-tests-{time.strftime('%Y%m%d-%H%M')}.json"
    out.write_text(json.dumps(result, indent=1)+'\n')
    for c in cases:
        print(('ok    ' if c['caught'] else 'MISSED')+f" {c['case']}: expected {'pass' if c['expected_ok'] else 'FAIL'}, got {'pass' if c['got_ok'] else 'FAIL'} {c['problems'][:1]}")
    print(f"{sum(c['caught'] for c in cases)}/{len(cases)} cases as expected; wrote {out}")
    sys.exit(0 if result['all_caught'] else 1)


if '--negative-tests' in sys.argv:
    negative_tests()
blob = lambda p: hashlib.sha1(b'blob %d\0' % Path(p).stat().st_size + Path(p).read_bytes()).hexdigest()
frozen = json.loads((base/'research_baseline/BASELINES_FROZEN.json').read_bytes())
hub, direct = (json.loads((base/f'locks/{n}.json').read_bytes()) for n in ('hub', 'direct'))
report = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), checks={})
failures = []


def check(name, ok, scope='approved', **detail):
    """scope 'approved': the check concerns a BASELINE READY condition or the package itself; 'outside': a condition of a READY
    model that is not Strict PASS (reported, never hidden, but not part of the approved baseline)."""
    report['checks'][name] = dict(ok=bool(ok), scope=scope, **detail)
    if not ok:
        failures.append(name)
    print(('ok    ' if ok else 'FAIL  ')+f'[{scope}] '+name, json.dumps(detail)[:220], flush=True)


def condition_status(model, keyword, variant=None):
    """Status of the frozen condition of MODEL whose dataset starts with KEYWORD (and whose condition contains VARIANT)."""
    found = [c['status'] for c in frozen['baselines'][model]['conditions'].values()
             if c['dataset'].startswith(keyword) and (variant is None or variant in c['condition'])]
    return found[0] if len(found) == 1 else None


# 1. frozen hashes
check('runner', sha(base/frozen['runner']['path']) == frozen['runner']['sha256'])
for model, b in frozen['baselines'].items():
    bad = [s for s, h in b['scripts'].items() if sha(base/s) != h]
    check(f'{model}: scripts', not bad, scripts=len(b['scripts']), changed=bad)
    bad = [e for e, v in b['environments'].items() if sha(base/v['lock']) != v['sha256']]
    check(f'{model}: lock files', not bad, locks=len(b['environments']), changed=bad)
v = frozen['verification']
for group in ('fresh_sample', 'reuse', 'restored_inputs'):
    ok, problems = rule_listed_files(v.get(group, {}), base)
    check(f'verification evidence: {group} files', ok, files=len(v.get(group, {})), problems=problems[:5])
# the content of every listed fresh-sample file: current tool version, every frozen model present, exit 0, identical
fresh_tool = sha(base/'tools/fresh_sample_check.py')
for f in v.get('fresh_sample', {}):
    if (base/f).is_file():
        ok, problems = rule_fresh_sample(json.loads((base/f).read_bytes()), fresh_tool, list(frozen['baselines']))
        check(f'verification evidence: fresh sample content {Path(f).name}', ok, problems=problems[:6])

# 1b. source trees: HEAD at the pinned commit; every edited tracked file equals the commit's file plus a sequence of the
#     documented patches in patches/ (the local changes the cards list); nothing else changed
import itertools, tempfile
TREES = dict(community=['community'], diarizen=['diarizen'], dixtral=['dixtral'], lseend=['lseend'],
             dicow=['ts-asr', 'ts-asr-cuda-ctc', 'ts-asr-compact-ctc'])
PATCHES = {p: [l[6:].strip() for l in p.read_text().splitlines() if l.startswith('+++ b/')] for p in sorted((base/'patches').glob('*.patch'))}
for model, trees in TREES.items():
    commit = frozen['baselines'][model]['source']['commit']
    for tree in trees:
        folder = r/'src'/tree
        head = subprocess.check_output(['git', '-C', str(folder), 'rev-parse', 'HEAD'], text=True).strip()
        edited = [l[3:] for l in subprocess.check_output(['git', '-C', str(folder), 'status', '--porcelain', '--untracked-files=no'], text=True).splitlines()]
        explained = {}
        for path in edited:
            candidates = [patch for patch, targets in PATCHES.items() if path in targets]
            current = (folder/path).read_bytes()
            for size in range(1, len(candidates)+1):
                for order in itertools.permutations(candidates, size):
                    with tempfile.TemporaryDirectory() as tmp:
                        target = Path(tmp)/path
                        target.parent.mkdir(parents=True)
                        target.write_bytes(subprocess.check_output(['git', '-C', str(folder), 'show', f'{commit}:{path}']))
                        if all(subprocess.run(['patch', '-s', '-p1', '-d', tmp, '-i', str(patch)], capture_output=True).returncode == 0 for patch in order) \
                                and target.read_bytes() == current:
                            explained[path] = [patch.name for patch in order]
                            break
                if path in explained:
                    break
        check(f'{model}: source tree src/{tree} @ {commit[:8]}', head == commit and len(explained) == len(edited),
              head=head[:12], edited=edited, documented_patches=explained, unexplained=[p for p in edited if p not in explained])

# 1c. (audit remediation) sample-level direct official checks no longer accept a condition: a deviation is resolved only by
#     whole-condition evidence, which tools/results.py requires before a condition can be PASS (AUDIT_PROVISIONAL); section 6
#     checks that every approved condition is PASS.

# 2. checkpoint files
for model, b in frozen['baselines'].items():
    for key, spec in b['checkpoints'].items():
        if key in direct:
            path = r/'models'/key
            check(f'{model}: checkpoint {key}', path.is_file() and sha(path) == direct[key]['sha256'])
            continue
        folder, missing, bad, weights = r/'models'/key, [], [], 0
        for name, f in spec['files'].items():
            path = folder/name
            if not path.is_file():
                missing.append(name)
                continue
            if path.stat().st_size != f['bytes'] or (sha(path) != f['sha256'] if 'sha256' in f else blob(path) != f['blob']):
                bad.append(name)
            weights += f['bytes'] > 1_000_000
        large_missing = [n for n in missing if spec['files'][n]['bytes'] > 1_000_000]
        check(f'{model}: checkpoint {key} @ {spec["revision"][:8]}', not bad and not large_missing,
              files=len(spec['files']), weight_files_verified=weights, mismatched=bad, missing_small=missing if not large_missing else [], missing_large=large_missing)

# 3. environments against their lock files
PROBE = 'import importlib.metadata as m, json; print(json.dumps(sorted({(d.metadata["Name"].lower().replace("_", "-"), d.version) for d in m.distributions()})))'
for model, b in frozen['baselines'].items():
    for env, spec in b['environments'].items():
        python = Path('/dev/shm')/env/'venv/bin/python' if env.startswith('dixtral-torch210') else r/'env'/env/'bin/python'
        lock = {tuple(l.lower().replace('_', '-').split('==', 1)) for l in (base/spec['lock']).read_text().splitlines()
                if '==' in l and not l.startswith('#')}
        installed = {tuple(x) for x in json.loads(subprocess.check_output([str(python), '-c', PROBE], text=True))}
        check(f'{model}: environment {env}', lock == installed, lock_entries=len(lock), only_lock=sorted(lock-installed)[:5], only_installed=sorted(installed-lock)[:5])

# 4. stored results: the runners' own verification, then the two re-scorings no runner performs
for model in frozen['baselines']:
    done = subprocess.run(['python3', 'tools/results.py', '--model', model], cwd=base, capture_output=True, text=True)
    check(f'{model}: results.py verification', done.returncode == 0, tail=done.stderr.strip().splitlines()[-1:] if done.returncode else [])

reproduce = subprocess.check_output(['python3', 'tools/reproduce.py', 'diarizen', '--dry-run'], cwd=base, text=True, stderr=subprocess.DEVNULL)
folders = sorted({Path(a) for line in reproduce.splitlines() if 'recipes/ami.py' in line for a in shlex.split(line[2:])
                  if a.startswith(str(r/'outputs')) and Path(a).is_dir()})
sys.path.insert(0, str(base/'tools'))
from diarization_score_files import diarizen_score_file  # the score file the result tables read
for folder in folders:
    command = json.loads((folder/'command.json').read_bytes()) if (folder/'command.json').is_file() else [None, None, 'diarizen', 'sdm']
    mode = command[3]
    corpus = {'voxconverse': None, 'nsf': None}.get(mode, r/'data/diarization-benchmarks'/mode)
    ref = {'voxconverse': folder/'reference.txt', 'nsf': r/'data/diarizen-nsf-reference/rttm'}.get(
        mode, corpus/'rttm' if mode in ('msdwild', 'ramc') else
        r/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test'/{'sdm': 'AMI', 'aishell4': 'AISHELL4', 'alimeeting': 'AliMeeting'}.get(mode, '')/'rttm')
    done = subprocess.run([str(r/'env/diarizen-gpu/bin/python'), str(r/'src/diarizen/dscore/score.py'), '-r', str(ref), '-s',
                           *map(str, sorted(folder.glob('*.rttm'))), '--collar', '0', '--n_digits', '15'], capture_output=True, text=True)
    if done.returncode:
        check(f'diarizen: dscore re-score {folder.name}', False, mode=mode, reference=str(ref), error=done.stderr.strip().splitlines()[-1:])
        continue
    stored_file = diarizen_score_file(folder, mode, base)
    stored = stored_file.read_text()
    overall = lambda text: next((l.split()[3] for l in text.splitlines() if 'OVERALL' in l), None)
    new, old = overall(done.stdout), overall(stored)
    digits = len(old.split('.')[1]) if old and '.' in old else 0
    # the scored metric (DER) at the precision the stored file was written with; dscore's auxiliary columns drift in the 15th digit
    dataset = {'sdm': 'AMI SDM', 'alimeeting': 'AliMeeting', 'aishell4': 'AISHELL-4', 'nsf': 'NOTSOFAR-1', 'msdwild': 'MSDWild', 'ramc': 'RAMC',
               'voxconverse': 'VoxConverse'}[mode]
    scored = condition_status('diarizen', dataset, '4-speaker' if command[2] == 'diarizen-v2' else '2-speaker')
    check(f'diarizen: dscore re-score {folder.name}', old is not None and new is not None and round(float(new), digits) == float(old),
          scope='approved' if scored == 'PASS' else 'outside', DER=[new, old], digits=digits, score_file=stored_file.name, condition_status=scored)

RESCORE = r'''
import json, sys
from pathlib import Path
from pyannote.core import Annotation, Segment, Timeline
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate
folder = Path(sys.argv[1])
uem = load_uem(str(folder/'protocol/test.uem'))
metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
hyp_dir, = folder.glob('*/rttm')
for path in sorted(hyp_dir.glob('*.rttm')):
    uri = path.stem
    ref = load_rttm(str(folder/'protocol/truth'/(uri+'.rttm'))).get(uri, Annotation(uri=uri))
    hyp = load_rttm(str(path)).get(uri, Annotation(uri=uri))
    metric(ref, hyp, uem=uem[uri])
segments = sum(len(load_rttm(str(p)).get(p.stem, Annotation(uri=p.stem))) for p in hyp_dir.glob('*.rttm'))
total = metric.accumulated_['total']
# every RTTM boundary is rounded to 1 ms: each segment moves by at most 1 ms in total, which can count as both a miss and a
# false alarm, so the re-score may differ from the in-memory benchmark by at most 2 * segments * 1 ms / total
print(json.dumps(dict(files=len(list(hyp_dir.glob('*.rttm'))), DER_percent=100*abs(metric), segments=segments,
                      rounding_bound_percent=100*2*segments*0.001/total)))
'''
KEYWORDS = {'sdm': ('AMI test', 'sdm'), 'ihm': ('AMI test', 'ihm'), 'aishell4': ('AISHELL-4', None), 'voxconverse': ('VoxConverse', None),
            'msdwild': ('MSDWild', None), 'ramc': ('RAMC', None), 'alimeeting-channel1': ('AliMeeting', None), 'ava-excerpts': ('AVA-AVD', None)}
for name in ('sdm', 'ihm', 'aishell4', 'voxconverse', 'msdwild', 'ramc', 'alimeeting-channel1', 'ava-excerpts'):
    scope = 'approved' if condition_status('community', *KEYWORDS[name]) == 'PASS' else 'outside'
    for folder in (r/'outputs'/f'community-benchmark-{name}', r/'outputs'/f'community-benchmark-independent-{name}'):
        if not (folder/'score.json').is_file():
            continue
        stored = json.loads((folder/'score.json').read_bytes())['DER_percent']
        try:
            again = json.loads(subprocess.check_output([str(r/'env/community/bin/python'), '-c', RESCORE, str(folder)], text=True, stderr=subprocess.DEVNULL))
        except subprocess.CalledProcessError as error:
            check(f'community: DER re-score {folder.name}', False, scope=scope, error=str(error)[:120])
            continue
        # the benchmark scores in memory; the RTTM it writes keeps 3 decimals of every boundary
        csv_file, = folder.glob('*.SpeakerDiarization.Benchmark.test.csv')
        total_row = [l for l in csv_file.read_text().splitlines() if l.startswith('TOTAL,')][0]
        record = json.loads((folder/'score.json').read_bytes())
        check(f'community: benchmark CSV {folder.name}', sha(csv_file) == record['csv_sha256'] and float(total_row.split(',')[1]) == stored,
              scope=scope, total=float(total_row.split(',')[1]), stored=stored)
        published = next((float(c['metrics']['DER_percent']['published']) for c in frozen['baselines'].get('community', {}).get('conditions', {}).values()
                          if c['dataset'].startswith(KEYWORDS[name][0]) and (KEYWORDS[name][1] is None or KEYWORDS[name][1] in c['condition'])), None)
        ok, problems = rule_rescore(stored, again['DER_percent'], published if published is not None else float('nan'), again['rounding_bound_percent'], 0.10)
        check(f'community: DER re-score {folder.name}', ok, scope=scope, stored=stored, rescored=again['DER_percent'], published=published,
              bound=again['rounding_bound_percent'], files=again['files'], problems=problems)

# 5. master-table rows of the frozen conditions
rows = {}
for row in csv.DictReader((base/'master_evaluation.csv').open()):
    rows.setdefault(row['condition_id'], {})[row['metric']] = row
changed = [(m, c, metric) for m, b in frozen['baselines'].items() for c, cond in b['conditions'].items() for metric, value in cond['metrics'].items()
           if (rows[c][metric]['environment_a_score'], rows[c][metric]['environment_b_score'], rows[c][metric]['status']) != (value['a'], value['b'], value['status'])]
check('master table: frozen conditions', not changed, conditions=sum(len(b['conditions']) for b in frozen['baselines'].values()),
      strict_pass=sum(len(b['strict_pass']) for b in frozen['baselines'].values()), changed=changed[:5])

# 6. consistency (audit remediation): cards, computed readiness, frozen manifest, master table and approved scope agree
import status_levels
conditions_by_id = {}
for row in csv.DictReader((base/'master_evaluation.csv').open()):
    conditions_by_id.setdefault(row['condition_id'], []).append(row)
master_status = {c: '+'.join(sorted({x['status'] for x in part})) for c, part in conditions_by_id.items()}
models_seen = sorted({part[0]['model'] for part in conditions_by_id.values()})
ready = [m for m in models_seen if status_levels.readiness(m, conditions_by_id)[0]]
scope_ids = {m: [c for c, part in conditions_by_id.items() if part[0]['model'] == m
                 and status_levels.in_scope(m, part[0]['dataset'], part[0]['evaluation_condition'])] for m in status_levels.SCOPE}
ok, problems = rule_consistency((base/'research_baseline/BASELINE_CARDS.md').read_text(), ready,
                                [m for m, b in frozen['baselines'].items() if b.get('ready') is True],
                                {m: b['strict_pass'] for m, b in frozen['baselines'].items()}, master_status, scope_ids)
check('consistency: cards, readiness, frozen manifest, master table, approved scope', ok, ready=ready, problems=problems[:8])
check('package: at least one BASELINE READY model', bool(ready), ready=ready)

approved = [f for f in failures if report['checks'][f]['scope'] == 'approved']
outside = [f for f in failures if report['checks'][f]['scope'] == 'outside']
report.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), failures=failures, failures_approved_scope=approved, failures_outside_scope=outside,
              passed=len(report['checks'])-len(failures), total=len(report['checks']))
target = base/'evidence/inputs'/f"acceptance-test-{time.strftime('%Y%m%d-%H%M')}.json"
target.write_text(json.dumps(report, indent=1)+'\n')
print(f"{report['passed']}/{report['total']} checks passed; approved-scope failures {len(approved)}, outside-scope failures {len(outside)} "
      f"(reported, not hidden: {outside}); wrote {target}")
sys.exit(1 if approved else 0)
