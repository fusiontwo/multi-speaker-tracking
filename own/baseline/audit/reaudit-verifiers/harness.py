"""Independent re-audit of the repaired verifiers: bypass attempts on extracted pure functions.

Read-only with respect to the package: every function below is taken from the tool's SOURCE TEXT with ast (the tools are never
imported, because several run their main flow at import), executed in a private namespace, and called on inputs built under
audit/reaudit-verifiers/work/. Nothing outside audit/reaudit-verifiers/ is written. No GPU, no lock, stdlib only.

    nice -n 19 env CUDA_VISIBLE_DEVICES= python3 -I audit/reaudit-verifiers/harness.py
"""
import ast
import collections
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]                      # own/baseline
WORK = HERE/'work'
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir()
SOURCES = {}


def extract(rel, names):
    """Source text of the named top-level functions of PKG/rel (plus the file's sha256 for the record)."""
    text = (PKG/rel).read_text()
    SOURCES[rel] = hashlib.sha256(text.encode()).hexdigest()
    tree = ast.parse(text)
    found = {n.name: ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}
    missing = set(names) - set(found)
    assert not missing, (rel, missing)
    return '\n\n'.join(found[n] for n in names)


def extract_lines(rel, first, last, expect):
    """Module-level statements of PKG/rel between lines FIRST and LAST (inclusive); EXPECT must occur in that text."""
    text = (PKG/rel).read_text()
    SOURCES[rel] = hashlib.sha256(text.encode()).hexdigest()
    chunk = '\n'.join(text.splitlines()[first-1:last])
    assert expect in chunk, (rel, first, last, expect)
    return chunk


def namespace(code, **extra):
    ns = dict(hashlib=hashlib, json=json, re=re, Path=Path, time=time, Counter=collections.Counter, os=os, gzip=gzip)
    ns.update(extra)
    exec(compile(code, '<extracted>', 'exec'), ns)
    return ns


CASES = []


def case(group, requirement, name, expected_ok, got, note=''):
    ok = bool(got[0]) if isinstance(got, tuple) else bool(got)
    problems = got[1] if isinstance(got, tuple) else []
    if isinstance(problems, str):      # status_levels.readiness returns (ready, basis string)
        problems = [problems]
    wrong = ok != expected_ok
    CASES.append(dict(group=group, requirement=requirement, case=name, should=('pass' if expected_ok else 'FAIL'),
                      verifier=('pass' if ok else 'FAIL'), wrong_result=wrong, problems=problems[:3], note=note))
    print(('BYPASS ' if wrong else 'held   ') + f'[{requirement}] {group}: {name}: should {"pass" if expected_ok else "FAIL"}, verifier says '
          f'{"pass" if ok else "FAIL"} {problems[:1]}')


# ------------------------------------------------------------------------------------------------------------------ rules
rules = namespace(extract('tools/acceptance_test.py', ['rule_listed_files', 'rule_fresh_sample', 'rule_coverage', 'rule_both_sides',
                                                      'rule_reference', 'rule_rescore', 'rule_consistency']))
acc_text = (PKG/'tools/acceptance_test.py').read_text()
main_flow = acc_text.split("if '--negative-tests' in sys.argv:", 1)[1]
used = {n: bool(re.search(rf'\b{n}\(', main_flow)) for n in ('rule_listed_files', 'rule_fresh_sample', 'rule_coverage', 'rule_both_sides',
                                                               'rule_reference', 'rule_rescore', 'rule_consistency')}
print('rule called in the main flow of tools/acceptance_test.py:', used)

# (f) rule_consistency: card wording that evades the READY-claim check while 'No model is BASELINE READY' is also present
C = rules['rule_consistency']
banner = '**No model is BASELINE READY.** Readiness is computed.\n\n'
for label, card in [('heading with a colon', '## DiCoW v3.3: BASELINE READY (8 conditions)'),
                    ('heading with an en dash', '## DiCoW v3.3 – BASELINE READY'),
                    ('heading in title case', '## DiCoW v3.3 — Baseline Ready'),
                    ('model name in bold', '## **DiCoW** — BASELINE READY'),
                    ('hyphenated', '## DiCoW v3.3 — BASELINE-READY'),
                    ('claim in body text', '## DiCoW v3.3\n- Status: BASELINE READY for AMI and LibriSpeechMix.'),
                    ('claim in a table', '| DiCoW | BASELINE READY | 8 Strict PASS |')]:
    case('rule_consistency', 'f', f'card claims READY for a non-ready model ({label})', False, C(banner + card, [], [], {}, {}, {}))
case('rule_consistency', 'f', 'card says "8 Strict PASS" for DiCoW while the master table says PROVISIONAL', False,
     C(banner + '## DiCoW v3.3 — 8 Strict PASS (AMI SDM 19.9, ...)', [], [], {'dicow': []}, {'dicow-1': 'PROVISIONAL'}, {}))
case('rule_consistency', 'f', 'READY model frozen with ready=True but NO frozen condition (frozen strict_pass empty)', False,
     C('community — BASELINE READY', ['community'], ['community'], {'community': []}, {'c1': 'PASS', 'c2': 'PASS'}, {'community': ['c1', 'c2']}))
case('rule_consistency', 'f', 'frozen manifest freezes 1 of the 6 approved-scope conditions', False,
     C('community — BASELINE READY', ['community'], ['community'], {'community': ['c1']},
       {f'c{i}': 'PASS' for i in range(1, 7)}, {'community': [f'c{i}' for i in range(1, 7)]}))
case('rule_consistency', 'f', 'natural card wording "pyannote Community-1 — BASELINE READY" for a READY model', True,
     C('## pyannote Community-1 — BASELINE READY', ['community'], ['community'], {'community': ['c1']}, {'c1': 'PASS'}, {'community': ['c1']}),
     note='false FAIL: the rule is keyed on internal model keys, so the correct card fails and invites wording made to satisfy the regex')

# (a)(e) rule_fresh_sample
F = rules['rule_fresh_sample']
tool = 'a'*64
models = ['community', 'lseend', 'diarizen', 'dicow', 'dixtral']
old = dict(created='20261001-0000', tool_sha256=tool, identical={m: True for m in models},
           models={m: dict(returncode=0) for m in models})
case('rule_fresh_sample', 'e', 'evidence two months old, stored outputs replaced since (same tool hash)', False, F(old, tool, models),
     note='the rule binds the evidence to the tool file only: not to the stored outputs it compared, the runners, the environments or a time')
nested = json.loads(json.dumps(old)); nested['models']['dixtral'] = dict(returncode=0, readme_check=dict(returncode=1))
case('rule_fresh_sample', 'a', 'top-level exit 0 hides a nested sub-check that exited 1 (identity verdict True)', False, F(nested, tool, models))

# fresh_sample_check.identical(): the verdict rule_fresh_sample trusts
ident = namespace(extract('tools/fresh_sample_check.py', ['identical']))['identical']
case('fresh_sample_check.identical', 'b', 'dixtral row compared 0 of 0 hypothesis/reference files', False,
     ident('dixtral', dict(returncode=0, rows=[dict(byte_identical_hypothesis_and_reference_files=[0, 0], sessions_with_different_error_counts=[],
                                                    recordings=32)])))
case('fresh_sample_check.identical', 'b', 'dixtral row compared 2 of the 64 files (the others missing on one side)', False,
     ident('dixtral', dict(returncode=0, rows=[dict(byte_identical_hypothesis_and_reference_files=[2, 2], sessions_with_different_error_counts=[],
                                                    recordings=32)])))
h5_identical = all(x for x in [])   # the lseend comparison snippet: identical=all(np.array_equal(...) for n in names) with names == []
case('fresh_sample_check.identical', 'b', 'lseend fresh file with 0 HDF5 datasets', False,
     ident('lseend', dict(returncode=0, identical=bool({'IS1009a': 1}) and h5_identical, recordings={'IS1009a': dict(datasets=0, identical=h5_identical)})))

# (b) rule_coverage (not called in the main flow)
V = rules['rule_coverage']
recordings = [f'r{i:04d}' for i in range(2520)] + [f'r{i:04d}' for i in range(100)]   # 100 duplicates, 100 recordings never decoded
case('rule_coverage', 'b', '2620 decoded entries of which 100 are duplicates (100 recordings never decoded)', False, V(len(recordings), 2620))
case('rule_coverage', 'b', 'count given as a boolean True for a 1-recording condition', False, V(True, 1))

# (c) rule_both_sides (not called in the main flow): official outputs that are copies, log = the tool's own preamble
B = rules['rule_both_sides']
t = WORK/'both'
(t/'modified/wer/s1').mkdir(parents=True)
(t/'modified/wer/s1/tcp_wer_hyp.json').write_text('{"hyp": "x"}')
start = time.time() - 1
(t/'official').mkdir()
shutil.copytree(t/'modified/wer', t/'official/wer')            # copies: new inodes, new mtimes
official_python = '/x/.artifacts/env/dicow-official-torch270/bin/python'
(t/'official.log').write_text('COMMAND ' + json.dumps([official_python, '/x/src/main.py']) + '\nflock: failed to get lock\n')
record = dict(started_unix=start, official=dict(outputs=str(t/'official'), log=str(t/'official.log'), python=official_python),
              modified=dict(outputs=str(t/'modified')))
case('rule_both_sides', 'c', 'official outputs are copies of the modified outputs; the official log is only the COMMAND preamble '
     'dicow_official_tree_check.py writes before the process starts, followed by a failure', False, B(record))
(t/'old').mkdir()
(t/'old/out.txt').write_text('stale')
os.utime(t/'old/out.txt', (time.time() - 86400*30,)*2)
(t/'real.log').write_text(f'running {official_python}\n')
case('rule_both_sides', 'c/e', 'record without started_unix: outputs from 30 days ago accepted as produced by the check', False,
     B(dict(official=dict(outputs=str(t/'old'), log=str(t/'real.log'), python=official_python), modified=dict(outputs=str(t/'modified')))))

# (d) rule_reference (not called in the main flow): the recorded hash comes from the run under test
R = rules['rule_reference']
(t/'posthoc.rttm').write_text('SPEAKER x 1 0.0 1.0 <NA> <NA> a <NA> <NA>\n')
self_attested = hashlib.sha256((t/'posthoc.rttm').read_bytes()).hexdigest()   # as recipes/community_benchmark.py records reference_sha256
case('rule_reference', 'd', 'post-hoc reference whose hash the runner itself recorded', False, R(self_attested, t/'posthoc.rttm', 'DER_percent', 'DER_percent'))

# rule_rescore: non-finite inputs
S = rules['rule_rescore']
case('rule_rescore', 'b/d', 're-scorer returned NaN', False, S(20.32, float('nan'), 20.3, 0.07, 0.10))
case('rule_rescore', 'd', 'published target missing (main flow passes float("nan"))', False, S(25.0, 25.0, float('nan'), 0.07, 0.10),
     note='acceptance_test.py:400 passes nan when the frozen manifest has no matching condition')
case('rule_rescore', 'd', 'rounding bound NaN: a re-score 0.07 away from the stored value passes (a 0.002 bound would fail it)', False,
     S(20.32, 20.39, 20.3, float('nan'), 0.10))

# acceptance_test.condition_status(): an ambiguous match demotes a PASS condition's re-score to the non-blocking 'outside' scope
frozen_two = {'baselines': {'community': {'conditions': {
    'c1': dict(dataset='AMI test', condition='sdm', status='PASS'),
    'c2': dict(dataset='AMI test', condition='sdm, word-level reference', status='PASS')}}}}
cs = namespace(extract('tools/acceptance_test.py', ['condition_status']), frozen=frozen_two)['condition_status']
scope_tag = 'approved' if cs('community', 'AMI test', 'sdm') == 'PASS' else 'outside'
case('acceptance condition_status', 'a', 'two frozen PASS conditions match ("AMI test", "sdm"): the failing re-score of a PASS condition '
     f'is tagged {scope_tag!r} and does not block the exit code', False, scope_tag == 'outside',
     note='fail-open: condition_status() returns None for 0 or 2+ matches, and None means "outside"')

# ---------------------------------------------------------------------------------------------------- results.py audit_resolved
res = namespace(extract('tools/results.py', ['resolving_evidence', 'audit_resolved']), BASE=WORK)
ev = WORK/'evidence/inputs'
ev.mkdir(parents=True)
row = dict(model='dicow', condition='oracle tcpWER, 5 s collar', evidence='dicow-lsmix-1-oracle-ctc-native')
for name in ('dicow-official-full', 'dicow-official-full-b'):
    (ev/f"{name}-{row['evidence']}.json").write_text('{"passed": true, "whole_condition": true}\n')
case('results.audit_resolved', 'a/b/c', 'DiCoW: two two-key files {"passed": true, "whole_condition": true}, no decode at all', False,
     res['audit_resolved'](row, 'dicow-official-full'))
real_like = dict(run='dicow-lsmix-2-oracle-ctc-native', installation='a', official_env='dicow-official-torch270', groups=[], recordings=32,
                 condition_recordings=32, whole_condition=True, passed=True, tool_sha256='0'*64, finished='2026-11-01 00:00:00')
for name in ('dicow-official-full', 'dicow-official-full-b'):   # the SAME installation-a record, of ANOTHER run, under both names
    (ev/f"{name}-{row['evidence']}.json").write_text(json.dumps(real_like))
case('results.audit_resolved', 'b/c/e', 'DiCoW: record of another run (lsmix-2), installation a under the -b name, 32 recordings, '
     'old tool hash', False, res['audit_resolved'](row, 'dicow-official-full'))
drow = dict(model='diarizen', condition='WavLM Large 80%, 16 s, 2-speaker overlap', evidence='diarizen-gpu-batch4-sdm')
(ev/'diarizen-batch32-full-diarizen-gpu-batch4-sdm.json').write_text('{"passed": true, "whole_condition": true, "installation": "A only"}')
case('results.audit_resolved', 'c', 'DiariZen: one first-installation file resolves although the rule text requires batch-32 runs in '
     'BOTH installations', False, res['audit_resolved'](drow, 'diarizen-batch32-full'))
nrow = dict(model='nemotron', condition='30.4 s latency', evidence='nemo-official-cu13-sdm-30.4')
(ev/'nemotron-card-command-nemo-official-cu13-sdm-30.4.json').write_text('{"passed": true, "whole_condition": true, "stacks": ["cu13"]}')
case('results.audit_resolved', 'c', 'Nemotron: one cu13 file resolves although the rule text requires both stacks', False,
     res['audit_resolved'](nrow, 'nemotron-card-command'))
diar = dict(model='dicow', condition='DiariZen tcpWER, 5 s collar', evidence='dicow-lsmix-1-diar-direct-ctc-native')
for name in ('dicow-official-full', 'dicow-official-full-b', 'dicow-official-diarizen-driver'):
    (ev/f"{name}-{diar['evidence']}.json").write_text('{"passed": true, "whole_condition": true}')
case('results.audit_resolved', 'a/c', 'DiCoW DiariZen condition: driver evidence for which no producing tool exists', False,
     res['audit_resolved'](diar, 'dicow-official-full'))

# ------------------------------------------- end to end: results.py provisional loop -> master status -> readiness -> consistency
chain = WORK/'chain'
(chain/'evidence/inputs').mkdir(parents=True)
loop = extract_lines('tools/results.py', 1140, 1190, "for row in rows:")
approved = json.loads((PKG/'research_baseline/approved_scope.json').read_text())['models']
dicow_rows = []
for ds, stem in [('AMI SDM', 'ami-sdm'), ('AMI IHM-mix', 'ami-ihm'), ('LibriSpeechMix 1 speaker', 'lsmix-1'), ('LibriSpeechMix 2 speakers', 'lsmix-2')]:
    for cnd, tag in [('oracle tcpWER, 5 s collar', 'oracle-ctc-native'), ('DiariZen tcpWER, 5 s collar', 'diar-direct-ctc-native')]:
        r = dict(model='dicow', dataset=ds, condition=cnd, status='FULLY_REPRODUCED', evidence=f'dicow-{stem}-{tag}', notes='')
        dicow_rows.append(r)
        names = ['dicow-official-full', 'dicow-official-full-b'] + (['dicow-official-diarizen-driver'] if 'DiariZen' in cnd else [])
        for n in names:   # forged: no decode, two keys
            (chain/'evidence/inputs'/f"{n}-{r['evidence']}.json").write_text('{"passed": true, "whole_condition": true}')
ns = namespace(loop, BASE=chain, rows=dicow_rows)
after = [r['status'] for r in ns['rows']]
# master_evaluation.py:167-171: legacy == {'FULLY_REPRODUCED'} -> 'PASS'; legacy <= {'FULLY_REPRODUCED', 'PROVISIONAL'} -> 'PROVISIONAL'
master = {f'd{i}': [dict(model='dicow', dataset=r['dataset'], evaluation_condition=r['condition'],
                         status='PASS' if {r['status']} == {'FULLY_REPRODUCED'} else 'PROVISIONAL')] for i, r in enumerate(ns['rows'])}
ready_now = namespace(sl_code if 'sl_code' in globals() else extract('tools/status_levels.py', ['in_scope', 'readiness']),
                      SCOPE={'dicow': approved['dicow']}, REAUDIT={'dicow': dict(verdict='VERIFIED')})['readiness']('dicow', master)
consistent = rules['rule_consistency']('### dicow — BASELINE READY\n', ['dicow'] if ready_now[0] else [], ['dicow'],
                                       {'dicow': sorted(master)}, {c: p[0]['status'] for c, p in master.items()}, {'dicow': sorted(master)})
case('end to end', 'a/b/c', f'8 approved DiCoW conditions, zero official decodes, 20 two-key files: statuses after the results.py loop '
     f'{sorted(set(after))}, readiness {ready_now}, consistency ok={consistent[0]}', False, bool(ready_now[0] and consistent[0]),
     note='with a VERIFIED re-audit entry (as the readiness rule requires) the acceptance test sections 5-6 would pass for DiCoW; the '
          'acceptance test never opens the resolving evidence')

# ----------------------------------------------------------------- tools/dicow_official_full.py: "whole condition" of a run in progress
dof_groups = extract_lines('tools/dicow_official_full.py', 40, 46, "groups = sorted(p.parent.parent.name for p in run.glob('group-*/attempt-*/completed.json'))")
dof_whole = extract_lines('tools/dicow_official_full.py', 70, 72, "decoded == sum(expected.values())")
run = WORK/'outputs/dicow-lsmix-1-oracle-ctc-native'
sizes = {'group-00000': 32, 'group-00032': 32, 'group-00064': 32, 'group-00096': 32}
for i, (g, n) in enumerate(sizes.items()):
    attempt = run/g/'attempt-001'
    attempt.mkdir(parents=True)
    with gzip.open(attempt/'reference.jsonl.gz', 'wt') as stream:
        for k in range(n):
            stream.write(json.dumps(dict(id=f'{g}-{k}')) + '\n')
    if i < 2:   # groups 00064 and 00096 are still being decoded by the production worker: no completed.json yet
        (attempt/'completed.json').write_text('{}')
ns = namespace(dof_groups, run=run)
records = [dict(group=g, recordings=ns['expected'][g], expected_recordings=ns['expected'][g], whole_group=True, identical=True) for g in ns['groups']]
ns2 = namespace(dof_whole + "\npassed = whole and all(r.get('identical') for r in records)", records=records, groups=ns['groups'], expected=ns['expected'])
case('dicow_official_full.py', 'b', f"production run with 2 of 4 groups completed (64 of 128 recordings): whole_condition={ns2['whole']}, "
     f"passed={ns2['passed']}, recordings {ns2['decoded']}", False, ns2['passed'],
     note='expected counts come from the run folder itself, not from the condition roster; results.py later scores the completed run '
          'and audit_resolved() accepts the earlier record')

# ----------------------------------------------------------------------------------------------- status_levels.readiness()
sl_code = extract('tools/status_levels.py', ['in_scope', 'readiness'])


def ready(scope, reaudit, conditions):
    ns = namespace(sl_code, SCOPE=scope, REAUDIT=reaudit)
    return ns['readiness']('dicow', conditions)


def cond(cid, dataset, condition, status):
    return {cid: [dict(model='dicow', dataset=dataset, evaluation_condition=condition, status=status, condition_id=cid)]}


base_conditions = {}
for cid, ds, cnd, st in [('d1', 'AMI SDM', 'oracle tcpWER', 'PASS'), ('d2', 'AMI SDM', 'DiariZen tcpWER', 'PROVISIONAL'),
                         ('d3', 'LibriSpeechMix 1 speaker', 'oracle tcpWER', 'PASS'), ('d4', 'LibriSpeechMix 2 speakers', 'oracle tcpWER', 'PASS')]:
    base_conditions.update(cond(cid, ds, cnd, st))
scope = {'dicow': dict(datasets=['AMI SDM', 'LibriSpeechMix 1 speaker', 'LibriSpeechMix 2 speakers'], withdrawn=[])}
verified = {'dicow': dict(verdict='VERIFIED')}
case('status_levels.readiness', 'control', 'scope with a PROVISIONAL condition, re-audit VERIFIED', False, ready(scope, verified, base_conditions))
withdrawn = {'dicow': dict(datasets=scope['dicow']['datasets'], withdrawn=[dict(datasets=['AMI SDM'], condition='DiariZen', verdict='PROVISIONAL')])}
case('status_levels.readiness', 'a/f', 'the PROVISIONAL condition withdrawn from the scope with verdict "PROVISIONAL" (verdict ignored)', False,
     ready(withdrawn, verified, base_conditions), note='approved_scope.json: "ready only if ... none is PROVISIONAL"')
typo = {'dicow': dict(datasets=['AMI  SDM', 'LibriSpeechMix 1 speaker', 'LibriSpeechMix 2 speakers'], withdrawn=[])}
case('status_levels.readiness', 'b/f', 'scope prefix "AMI  SDM" (typo or rename) silently matches nothing; READY on the rest', False,
     ready(typo, verified, base_conditions))
blanket = {'dicow': dict(datasets=['AMI SDM', 'LibriSpeechMix'], withdrawn=[dict(datasets=['AMI'], verdict='MISMATCH')])}
case('status_levels.readiness', 'f', 'withdrawn entry {"datasets": ["AMI"]} without condition removes every AMI condition', False,
     ready(blanket, verified, base_conditions))
later = dict(base_conditions)
later.update(cond('d2', 'AMI SDM', 'DiariZen tcpWER', 'PASS'))     # e.g. after forged resolving evidence (above)
later.update(cond('d5', 'AMI SDM', 'new condition added after the re-audit', 'PASS'))
case('status_levels.readiness', 'e', 'REAUDIT.json VERIFIED stays valid after the master table, scope and verdict code changed', False,
     ready(scope, verified, later), note='REAUDIT.json holds only a verdict string per model: no hash, commit or time of what was audited')

# ------------------------------------------------------------------------------- reproduce.py --freeze: newest evidence only
real_inputs = PKG/'evidence/inputs'
newest_reuse = [str(f.relative_to(PKG)) for f in sorted(real_inputs.glob('reproduce-baselines-reuse-*.log'))[-1:]]
reuse_text = (PKG/newest_reuse[0]).read_text() if newest_reuse else ''
print('a freeze now would list reuse evidence', newest_reuse, '| its last lines:', reuse_text.strip().splitlines()[-3:])
listing = {f: hashlib.sha256((PKG/f).read_bytes()).hexdigest() for f in newest_reuse}
case('acceptance reuse evidence', 'e', 'pre-repair reuse log (18:12, "ready models 5", statuses before the audit) listed by a new freeze', False,
     rules['rule_listed_files'](listing, PKG), note='acceptance_test.py checks only the hash of the reuse and restored-input files')
failed_log = WORK/'evidence/inputs/reproduce-baselines-reuse-20261129-0100.log'
failed_log.write_text('# community\nTraceback (most recent call last):\nAssertionError\nfailed (1): python3 tools/results.py --model community\n')
case('acceptance reuse evidence', 'a', 'reuse log that records a failed run', False,
     rules['rule_listed_files']({str(failed_log.relative_to(WORK)): hashlib.sha256(failed_log.read_bytes()).hexdigest()}, WORK))
fs = WORK/'fs'
fs.mkdir()
(fs/'fresh-sample-check-20261129-0100.json').write_text(json.dumps(dict(old, identical=dict(old['identical'], dicow=False))))
(fs/'fresh-sample-check-20261129-0115.json').write_text(json.dumps(old))      # retry 15 minutes later passes
picked = [f.name for f in sorted(fs.glob('fresh-sample-check-*.json'))[-1:]]
case('reproduce.py --freeze', 'a', f'fresh-sample check failed (dicow not identical), retried and passed: the freeze lists only {picked}', False,
     F(json.loads((fs/picked[0]).read_text()), tool, models), note='nothing records or fails on the earlier non-identical run')

# ---------------------------------------------------------------------------- nemo_full_batch_features.combine(): card phase
comb = namespace(extract('tools/nemo_full_batch_features.py', ['combine']))['combine']
rec = lambda h: dict(dtype='torch.float32', shape=[4, 128, 1000], recordings={'EN2002a': dict(full_sha256=h)})
batch = lambda **kw: dict(batch=0, recording_ids=['EN2002a'], sessions=1, padded_samples=10, sample_lengths=[10], **kw)
default = dict(result=dict(batches=[batch(ours=rec('aaa'))]))                       # card phase skipped: does not fit the default allocator
managed = dict(result=dict(batches=[batch(ours=rec('aaa'), card=rec('zzz'), card_equals_3000=False)]))
out = comb(default, managed)
case('nemo_full_batch_features.combine', 'c', 'card phase never compared between allocators (absent in the default pass) and '
     'card != 3000', False, out['allocator_equivalent'], note=f"allocator_equivalent={out['allocator_equivalent']}, "
     f"card_equals_3000={out['card_equals_3000']}; passed = allocator_active and allocator_equivalent")

summary = dict(run=time.strftime('%Y-%m-%d %H:%M:%S'), sources_sha256=SOURCES, rules_called_in_acceptance_main_flow=used,
               cases=CASES, wrong_results=sum(c['wrong_result'] for c in CASES), total=len(CASES))
(HERE/'harness-results.json').write_text(json.dumps(summary, indent=1) + '\n')
print(f"{summary['wrong_results']} of {summary['total']} cases give a wrong verifier result; wrote {HERE/'harness-results.json'}")
