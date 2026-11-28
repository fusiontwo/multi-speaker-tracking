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
Every check is tagged 'approved' (a BASELINE READY condition or the package) or 'outside' (a condition of a READY model that is not
Strict PASS); outside failures are reported, never hidden. No GPU is used and no lease is taken. Writes
evidence/inputs/acceptance-test-<time>.json; exits 1 if any approved-scope check fails.
"""
import csv
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

base = Path(__file__).resolve().parents[1]
r = (base/'.artifacts').resolve()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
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
    bad = [f for f, h in v[group].items() if sha(base/f) != h]
    check(f'verification evidence: {group}', v[group] and not bad, files=len(v[group]), changed=bad)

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

# 1c. DiCoW: every approved Strict PASS condition has its own direct official-implementation check, byte-identical
for cid, cond in frozen['baselines']['dicow']['conditions'].items():
    if cond['status'] == 'PASS':
        own = cond.get('direct_official_check') or {}
        check(f"dicow: direct official check {cond['dataset'][:20]} / {cond['condition'][:9]}", own.get('identical') is True,
              condition=cid, check=own.get('name'), evidence=own.get('evidence'), files=own.get('files'))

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
        check(f'community: DER re-score {folder.name}', abs(again['DER_percent']-stored) <= again['rounding_bound_percent'],
              scope=scope, stored=stored, rescored=again['DER_percent'], difference=again['DER_percent']-stored, bound=again['rounding_bound_percent'], files=again['files'])

# 5. master-table rows of the frozen conditions
rows = {}
for row in csv.DictReader((base/'master_evaluation.csv').open()):
    rows.setdefault(row['condition_id'], {})[row['metric']] = row
changed = [(m, c, metric) for m, b in frozen['baselines'].items() for c, cond in b['conditions'].items() for metric, value in cond['metrics'].items()
           if (rows[c][metric]['environment_a_score'], rows[c][metric]['environment_b_score'], rows[c][metric]['status']) != (value['a'], value['b'], value['status'])]
check('master table: frozen conditions', not changed, conditions=sum(len(b['conditions']) for b in frozen['baselines'].values()),
      strict_pass=sum(len(b['strict_pass']) for b in frozen['baselines'].values()), changed=changed[:5])

approved = [f for f in failures if report['checks'][f]['scope'] == 'approved']
outside = [f for f in failures if report['checks'][f]['scope'] == 'outside']
report.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), failures=failures, failures_approved_scope=approved, failures_outside_scope=outside,
              passed=len(report['checks'])-len(failures), total=len(report['checks']))
target = base/'evidence/inputs'/f"acceptance-test-{time.strftime('%Y%m%d-%H%M')}.json"
target.write_text(json.dumps(report, indent=1)+'\n')
print(f"{report['passed']}/{report['total']} checks passed; approved-scope failures {len(approved)}, outside-scope failures {len(outside)} "
      f"(reported, not hidden: {outside}); wrote {target}")
sys.exit(1 if approved else 0)
