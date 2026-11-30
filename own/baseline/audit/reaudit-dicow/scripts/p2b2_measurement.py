"""Independent re-audit, phase 2b (copy of the p2a script, outputs to out/phase2b) (copy of q1_measurement.py with the runs as arguments): check every DiCoW official A/B record of the five done
conditions against the files on disk (read-only; writes only audit/reaudit-dicow/out/q1_measurement.json).

    python3 audit/reaudit-dicow/scripts/p2a_measurement.py RUN [RUN ...]

No torch, no GPU, no lock.  Everything is recomputed from the stored files: the record's own claims are compared, never trusted.
"""
import csv
import gzip
import hashlib
import json
import os
import re
import ast
from pathlib import Path

import yaml

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = (base/'.artifacts').resolve()
import sys
out_path = base/'audit/reaudit-dicow/out/phase2b2/p2b2_measurement.json'
RUNS = sys.argv[1:]
# also inspected (phase 2, partial): reported, not judged
PARTIAL = []
SPEC = {'lsmix-1': (2620, 'librispeechmix/librispeechmix_cutset_test-clean-1mix', 1.7, 1.8),
        'lsmix-2': (2620, 'librispeechmix/librispeechmix_cutset_test-clean-2mix', 2.1, 3.1),
        'ami-sdm': (16, 'ami/ami-sdm_cutset_test', 14.5, 18.6),
        'ami-ihm': (16, 'ami/ami-ihm-mix_cutset_test', 11.0, 15.2)}
INST = {'a': ('dicow-official-torch270', root/'src/ts-asr-pristine-4f100c039dd1', 'diarizen-gpu'),
        'b': ('dicow-official-torch270-b', root/'src/ts-asr-pristine-4f100c039dd1-b', 'diarizen-independent')}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
load = lambda p: [json.loads(l) for l in gzip.open(p, 'rt')]
uid = lambda c: c['id'] if c['type'] == 'MixedCut' else c['recording']['id']

# published values and tolerances from evidence/results.csv
published = {}
for row in csv.DictReader(open(base/'evidence/results.csv')):
    if row['model'] == 'dicow':
        published[(row['dataset'], row['condition'])] = (float(row['published']), float(row['absolute_tolerance']))


def sups(cut):
    return cut.get('supervisions', []) if cut['type'] != 'MixedCut' else [s for t in cut['tracks'] for s in t['cut'].get('supervisions', [])]


def speakers(cut):
    return sorted({s['speaker'] for s in sups(cut)})


def check(run, inst):
    problems, facts = [], {}
    env_name, tree, _ = INST[inst]
    split = run.removeprefix('dicow-').split('-oracle')[0].split('-diar')[0]
    n, stem, p_oracle, p_diar = SPEC[split]
    diar = '-diar' in run
    full_p = base/'evidence/inputs'/f"dicow-official-full{'-b' if inst == 'b' else ''}-{run}.json"
    tree_p = base/'evidence/inputs'/f'dicow-official-tree-condition-{inst}-{run}.json'
    if not full_p.is_file():
        return dict(present=False, problems=['no official-full record'])
    full = json.loads(full_p.read_bytes())
    rec = json.loads(tree_p.read_bytes())
    facts['full_record'] = str(full_p.relative_to(base))
    facts['full_record_sha256'] = sha(full_p)
    facts['tree_record_sha256'] = sha(tree_p)
    bound = full.get('evidence_sha256', {}).get(str(tree_p.relative_to(base)))
    if bound != sha(tree_p):
        problems.append(f'full record binds tree record {bound} but file is {sha(tree_p)}')
    for k, want in [('run', run), ('installation', inst), ('official_env', env_name), ('official_tree', str(tree.relative_to(root))),
                    ('official_commit', '4f100c039dd14e4a329afb9e5159eba70bd634aa'), ('passed', True), ('whole_condition', True),
                    ('official_process_ran', True), ('recordings', n), ('condition_recordings', n), ('single_process', True)]:
        if full.get(k) != want:
            problems.append(f'full.{k}={full.get(k)!r} != {want!r}')
    if sum(g['recordings'] for g in full['groups']) != n or not all(g['whole_group'] and not g['failed'] for g in full['groups']):
        problems.append('full record groups not all whole')
    # tree record
    for k, want in [('returncode', 0), ('official_env', env_name), ('official_tree', str(tree.relative_to(root))),
                    ('official_python', str(root/'env'/env_name/'bin/python')), ('full_condition', True),
                    ('condition_recordings', n), ('per_session_sums_agree_with_main_py', True), ('production_run', run),
                    ('name', f'condition-{inst}-{run}')]:
        if rec.get(k) != want:
            problems.append(f'tree.{k}={rec.get(k)!r} != {want!r}')
    for k in ('tcp_errors', 'tcp_length', 'tcpWER_percent', 'manifest_sha256', 'diarization_manifest_sha256'):
        if full.get(k) != rec.get(k):
            problems.append(f'full.{k} {full.get(k)!r} != tree.{k} {rec.get(k)!r}')
    if full['tools_sha256']['tools/dicow_official_tree_check.py'] != rec['tool_sha256']:
        problems.append('tool hash in full record differs from the tree record')
    facts['tool_versions'] = dict(full=full['tool_sha256'], tree=rec['tool_sha256'],
                                  current_tree_check=sha(base/'tools/dicow_official_tree_check.py'),
                                  current_full=sha(base/'tools/dicow_official_full.py'))
    # command
    cmd = rec['official_command']
    want_cmd = [str(root/'env'/env_name/'bin/python'), str(tree/'src/main.py'),
                '+decode=dicow_v3_beam_joint' + ('_diar' if diar else ''), f'model.whisper_model={root}/models/dicow']
    if cmd[:4] != want_cmd:
        problems.append(f'command head {cmd[:4]} != {want_cmd}')
    manifest = root/'data/manifests'/(stem+'.jsonl.gz')
    for key in ('train', 'dev', 'eval'):
        if f'data.{key}_cutsets=[{manifest}]' not in cmd:
            problems.append(f'{key} cutsets not the condition manifest')
    if rec['manifest'] != str(manifest) or sha(manifest) != rec['manifest_sha256']:
        problems.append('manifest path or sha differs')
    # attempt folder
    att = Path(rec['official_attempt'])
    out_dir = att.parent
    attempts = sorted(p.name for p in out_dir.glob('attempt-*'))
    facts['attempts_in_folder'] = attempts
    facts['record_attempt'] = att.name
    if att.name != attempts[-1]:
        problems.append(f'record attempt {att.name} is not the latest {attempts[-1]}')
    if (att/'failed.json').exists():
        problems.append('record attempt has failed.json')
    if json.loads((att/'command.json').read_bytes()) != cmd:
        problems.append('command.json != record command')
    log = (att/'decode.log').read_text(errors='replace')
    first = log.split('\n', 1)[0]
    if first != 'COMMAND ' + json.dumps(cmd):
        problems.append('decode.log first line != command')
    links = [str(p) for p in att.rglob('*') if p.is_symlink()]
    if links:
        problems.append(f'symlinks inside attempt: {links[:3]}')
    mlines = [l for l in log.splitlines() if l.startswith('Metrics {')]
    if len(mlines) != 1:
        problems.append(f'{len(mlines)} Metrics lines')
    metrics = ast.literal_eval(mlines[-1][len('Metrics '):])
    tcp = {k.rsplit('_tcp_', 1)[1]: v for k, v in metrics.items() if '_tcp_' in k and k.startswith('test_')}
    facts['metrics_line'] = dict(wer=tcp['wer'], errors=tcp['errors'], length=tcp['length'])
    if (int(tcp['errors']), int(tcp['length'])) != (rec['tcp_errors'], rec['tcp_length']) or abs(100*tcp['wer']-rec['tcpWER_percent']) > 1e-12:
        problems.append('Metrics line != record')
    m = re.findall(r'Num examples = (\d+)', log)
    facts['num_examples_logged'] = m
    m2 = re.findall(r'Batch size = (\d+)', log)
    facts['batch_size_logged'] = m2
    torch_v = sorted(set(re.findall(r'Detected torch version: (\S+)', log)))
    facts['torch_version_logged'] = torch_v
    if torch_v != ['2.7.0+cu128']:
        problems.append(f'torch version in log {torch_v}')
    tracebacks = log.count('Traceback (most recent call last)')
    facts['tracebacks_in_log'] = tracebacks
    # hydra config of the official process
    hydra = list((att/'decode/outputs').rglob('.hydra/config.yaml'))
    facts['hydra_configs'] = len(hydra)
    if len(hydra) != 1:
        problems.append(f'{len(hydra)} hydra configs')
    cfg = yaml.safe_load(hydra[0].read_text())
    ov = yaml.safe_load((hydra[0].parent/'overrides.yaml').read_text())
    if ov != cmd[2:]:
        problems.append(f'hydra overrides {ov} != command args')
    tr, dec, dat, mod = cfg['training'], cfg.get('decoding', {}), cfg['data'], cfg['model']
    facts['effective_config'] = dict(per_device_eval_batch_size=tr.get('per_device_eval_batch_size'),
                                     whisper_model=mod.get('whisper_model'), eval_cutsets=dat.get('eval_cutsets'),
                                     use_diar=dat.get('use_diar'), eval_diar_cutsets=dat.get('eval_diar_cutsets'),
                                     decoding={k: dec.get(k) for k in ('decoding_ctc_weight', 'num_beams', 'length_penalty')} if dec else None,
                                     generation={k: tr.get(k) for k in ('generation_num_beams', 'decoding_ctc_weight') if k in tr},
                                     bf16=tr.get('bf16'), fp16=tr.get('fp16'), dataloader_drop_last=tr.get('dataloader_drop_last'),
                                     group_by_length=tr.get('group_by_length'))
    if tr.get('per_device_eval_batch_size') != 2:
        problems.append('per_device_eval_batch_size != 2')
    if mod.get('whisper_model') != f'{root}/models/dicow':
        problems.append('model path')
    if bool(dat.get('use_diar')) != diar:
        problems.append('use_diar mismatch')
    # per-session table
    table_p = Path(rec['official_all_session_wer'])
    if att not in table_p.parents:
        problems.append('all_session_wer.csv not inside the record attempt')
    if sha(table_p) != rec['official_all_session_wer_sha256']:
        problems.append('all_session_wer.csv sha differs from the record')
    rows = list(csv.DictReader(table_p.open()))
    ids = [r['session_id'] for r in rows]
    cuts = load(manifest)
    expected = [uid(c) for c in cuts]
    if len(ids) != len(set(ids)) or sorted(ids) != sorted(expected) or len(expected) != n:
        problems.append(f'sessions: {len(ids)} rows, {len(set(ids))} unique, manifest {len(expected)}')
    errs = sum(int(float(r['tcp_errors'])) for r in rows)
    lens = sum(int(float(r['tcp_length'])) for r in rows)
    facts['csv_sums'] = [errs, lens, 100*errs/lens]
    if [errs, lens] != [rec['tcp_errors'], rec['tcp_length']]:
        problems.append('csv sums != record')
    if {r['session_id']: [int(float(r['tcp_errors'])), int(float(r['tcp_length']))] for r in rows} != rec['sessions']:
        problems.append('record sessions != csv')
    hyp_paths = {r['session_id']: r.get('tcp_wer_hyp_json') for r in rows}
    bad_hyp = [s for s, p in hyp_paths.items() if p and Path(p).resolve().parent != (table_p.parent/'wer'/s).resolve()]
    if bad_hyp:
        problems.append(f'csv hypothesis path outside the attempt for {len(bad_hyp)} sessions, e.g. {hyp_paths[bad_hyp[0]]}')
    wer_dirs = sorted(p.name for p in (table_p.parent/'wer').iterdir())
    if sorted(wer_dirs) != sorted(expected):
        problems.append(f'wer dirs {len(wer_dirs)} != manifest')
    missing_files = [s for s in expected if not all((table_p.parent/'wer'/s/f).is_file() for f in ('ref.json', 'tcp_wer_hyp.json'))]
    if missing_files:
        problems.append(f'{len(missing_files)} sessions lack ref/hyp files')
    # reference words: ref.json word count == tcp_length per session (the reference length is the reference word count)
    ref_words_bad = []
    for r in rows:
        segs = json.loads((table_p.parent/'wer'/r['session_id']/'ref.json').read_bytes())
        words = sum(len(s['words'].split()) for s in segs)
        if words != int(float(r['tcp_length'])):
            ref_words_bad.append(r['session_id'])
    if ref_words_bad:
        problems.append(f'ref.json word count != tcp_length for {len(ref_words_bad)} sessions')
    # reference words vs the manifest's own supervisions (normalisation can change counts: report only)
    raw_words = sum(len(s['text'].split()) for c in cuts for s in sups(c))
    facts['manifest_raw_words'] = raw_words
    # diarization
    if diar:
        drv_p = base/'evidence/inputs'/f"dicow-official-diarizen-driver{'-b' if inst == 'b' else ''}-{run}.json"
        drv = json.loads(drv_p.read_bytes())
        facts['driver_record_sha256'] = sha(drv_p)
        dm = Path(rec['diarization_manifest'])
        if drv.get('passed') is not True or drv.get('installation') != inst:
            problems.append('driver record not passed / wrong installation')
        if str(dm) != drv['diar_manifest'] or sha(dm) != drv['diar_manifest_sha256'] or rec['diarization_manifest_sha256'] != drv['diar_manifest_sha256']:
            problems.append('decode diar manifest != driver cut set')
        if f'data.eval_diar_cutsets=[{dm}]' not in cmd or f'data.dev_diar_cutsets=[{dm}]' not in cmd:
            problems.append('command does not read the driver cut set')
        if Path(drv['attempt']) not in dm.parents:
            problems.append('driver cut set not inside the driver attempt')
        dcuts = load(dm)
        items = sum(len(speakers(c)) for c in dcuts)
        facts['diar_items'] = items
        facts['diar_cut_types'] = sorted({c['type'] for c in dcuts})
        facts['diar_cuts_without_speakers'] = [c['id'] for c in dcuts if not speakers(c)][:10]
    else:
        items = sum(len(speakers(c)) for c in cuts)
        facts['oracle_items'] = items
    if m and int(m[-1]) != items:
        problems.append(f'Num examples {m[-1]} != items {items}')
    value = rec['tcpWER_percent']
    pub, tol = published[({'lsmix-1': 'LibriSpeechMix 1 speaker', 'lsmix-2': 'LibriSpeechMix 2 speakers', 'ami-sdm': 'AMI SDM',
                          'ami-ihm': 'AMI IHM-mix'}[split], ('DiariZen' if diar else 'oracle') + ' tcpWER, 5 s collar')]
    facts['value'] = value
    facts['published'] = pub
    facts['tolerance'] = tol
    facts['delta'] = value - pub
    if abs(value - pub) > tol:
        problems.append(f'outside tolerance: {value} vs {pub}')
    # timing (wall clock of the decode)
    facts['decode_seconds'] = rec['finished_unix'] - rec['started_unix']
    return dict(present=True, problems=problems, facts=facts, attempt=str(att), env=env_name, tree=str(tree))


def tree_check(tree):
    """Every commit blob equal, and list files that the commit does not have (extra files on the import path)."""
    import subprocess
    listing = subprocess.check_output(['git', '-C', str(root/'src/ts-asr'), 'ls-tree', '-r', '4f100c039dd14e4a329afb9e5159eba70bd634aa'], text=True)
    paths = {}
    for line in listing.splitlines():
        mode, kind, blob, path = line.split(None, 3)
        paths[path] = (mode, blob)
    bad = []
    for path, (mode, blob) in paths.items():
        p = tree/path
        if mode == '120000':
            if not p.is_symlink() or os.readlink(p).encode() != subprocess.check_output(['git', '-C', str(root/'src/ts-asr'), 'cat-file', 'blob', blob]):
                bad.append(path)
            continue
        if p.is_symlink():
            bad.append(path + ' (symlink)')
            continue
        data = p.read_bytes()
        if hashlib.sha1(b'blob %d\0' % len(data)+data).hexdigest() != blob:
            bad.append(path)
        if (mode == '100755') != bool(p.stat().st_mode & 0o111):
            bad.append(path + ' (mode)')
    extra = sorted(str(p.relative_to(tree)) for p in tree.rglob('*') if (p.is_file() or p.is_symlink())
                   and str(p.relative_to(tree)) not in paths)
    extra_code = [e for e in extra if '__pycache__' not in e]
    pyc = [e for e in extra if '__pycache__' in e]
    return dict(files=len(paths), mismatched=bad, extra_non_cache_files=extra_code, pycache_files=len(pyc),
                symlinked_tree=tree.is_symlink(), resolved=str(tree.resolve()))


result = {'conditions': {}, 'trees': {}, 'partial': {}}
for inst in 'ab':
    result['trees'][inst] = tree_check(INST[inst][1])
for run in RUNS:
    result['conditions'][run] = {inst: check(run, inst) for inst in 'ab'}
for run in PARTIAL:
    result['partial'][run] = {}
    for inst in 'ab':
        try:
            result['partial'][run][inst] = check(run, inst)
        except Exception as e:  # in-progress decodes
            result['partial'][run][inst] = dict(error=repr(e))
# A and B separate: attempts, envs, trees
sep = {}
for run in RUNS:
    a, b = result['conditions'][run]['a'], result['conditions'][run]['b']
    if not (a.get('present') and b.get('present')):
        sep[run] = dict(note='one installation has no record yet', present=[a.get('present'), b.get('present')])
        continue
    sep[run] = dict(different_attempt=a['attempt'] != b['attempt'], different_env=a['env'] != b['env'], different_tree=a['tree'] != b['tree'],
                    values=[a['facts']['value'], b['facts']['value']])
result['a_b_separation'] = sep
out_path.write_text(json.dumps(result, indent=1, default=str)+'\n')
for run in RUNS:
    for inst in 'ab':
        r = result['conditions'][run][inst]
        print(run, inst, r.get('facts', {}).get('value'), 'problems:', r['problems'])
print('trees', {k: (v['files'], v['mismatched'], v['extra_non_cache_files'][:20], v['pycache_files']) for k, v in result['trees'].items()})
for run, v in result['partial'].items():
    for inst, r in v.items():
        print('partial', run, inst, r.get('facts', {}).get('value'), r.get('problems') or r.get('error'))
