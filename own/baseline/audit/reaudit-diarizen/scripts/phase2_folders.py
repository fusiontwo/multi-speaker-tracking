"""Phase 2: integrity, coverage and CPU re-score of the DiariZen batch-32 folders (all five corpora, both checkpoints, A and B).

Per folder: command.json (exact argv, no --diarizen-batch), file inventory, roster once each, no empty or shared-inode RTTM,
URI field, output and input SHA-256 (inputs hashed here, once per corpus), devices and torch, reference SHA-256 against
audit/reaudit-diarizen/reference_registry.json, the release dscore re-run on CPU exactly as recipes/ami.py:259-266 calls it
(stdout compared with the stored dscore.txt), an own exact continuous-time DER (phase 1 implementation, scripts/rescore_ami.py),
timestamps, and the run log (configuration lines, batch size, override, environment, tracebacks, inference lines). Then the A/B
pairs (byte equality, inode disjointness, time order).

Usage: nice <python with numpy/scipy/soundfile> -I phase2_folders.py <artifacts> <baseline> <out.json> <folder> [<folder> ...]
"""
import hashlib, json, os, re, subprocess, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

root, base, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
names = sys.argv[4:]
OUT = root / 'outputs'
DS = root / 'src/diarizen/dscore'
PY = sys.executable
ENV = {'a': 'diarizen-gpu', 'b': 'diarizen-independent'}
N = {'sdm': 16, 'alimeeting': 20, 'nsf': 160, 'msdwild': 490, 'voxconverse': 232}
REG = json.loads((base / 'audit/reaudit-diarizen/reference_registry.json').read_text())['references']
REG_BY_CORPUS = {}
for digest, entry in REG.items():
    for u in entry['used_by']:
        REG_BY_CORPUS[Path(u).name] = digest
cache_path = out.parent / 'input_hashes.json'
CACHE = json.loads(cache_path.read_text()) if cache_path.is_file() else {}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
        try:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)  # do not keep the audio in the page cache
        except OSError:
            pass
    return h.hexdigest()


def pcm_sha(p):
    import soundfile as sf
    h = hashlib.sha256()
    with sf.SoundFile(p) as s:
        for block in s.blocks(blocksize=1 << 18, dtype='int16'):
            h.update(np.ascontiguousarray(block).tobytes())
    return h.hexdigest()


def parse(name):
    m = re.fullmatch(r'(diarizen|diarizen-v2)-(independent-)?b32-(sdm|alimeeting|nsf|msdwild|voxconverse)', name)
    assert m, name
    return m[1], 'b' if m[2] else 'a', m[3]


def corpus_inputs(corpus):
    """uri -> (path, expected sha256 or None) and the roster."""
    if corpus == 'sdm':
        roster = sorted((root / 'src/pyami/lists/test.meetings.txt').read_text().split())
        rows = [r for r in json.loads((root / 'data/ami/manifest.json').read_text()) if r['channel'] == 'sdm']
        return roster, {r['session']: (root / 'data/ami' / r['file'], r['sha256']) for r in rows}
    if corpus == 'alimeeting':
        scp = root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting/wav.scp'
        roster = sorted(l.split()[0] for l in scp.read_text().splitlines() if l.strip())
        return roster, {u: (root / 'data/alimeeting/far' / (u + '.flac'), None) for u in roster}
    if corpus == 'voxconverse':
        rows = json.loads((root / 'data/voxconverse/manifest.json').read_text())
        return sorted(r['uid'] for r in rows), {r['uid']: (root / 'data/voxconverse/audio' / (r['uid'] + '.flac'), r['lossless_sha256']) for r in rows}
    rows = json.loads((root / 'data/diarization-benchmarks' / corpus / 'manifest.json').read_text())
    return sorted(r['uid'] for r in rows), {r['uid']: (Path(r['file']), r['sha256']) for r in rows}


def input_hashes(corpus, files):
    if corpus in CACHE:
        return CACHE[corpus]
    res = {}
    p1 = {}
    if corpus == 'alimeeting':
        p1 = json.loads((base / 'audit/reaudit-diarizen/out/alimeeting_input_check.json').read_text())['files']
    for u, (p, expected) in sorted(files.items()):
        entry = dict(path=str(p), resolved=str(Path(p).resolve()), file_sha256=sha(p), expected=expected)
        if corpus == 'alimeeting':
            entry['pcm_sha256'] = pcm_sha(p)
            entry['phase1_pcm_sha256'] = p1[u]['pcm_sha256']
            entry['phase1_equals_archive_channel0'] = p1[u]['equals_archive_channel0']
        res[u] = entry
    CACHE[corpus] = res
    cache_path.write_text(json.dumps(CACHE, indent=1))
    return res


def reference(corpus, folder):
    if corpus in ('sdm', 'alimeeting'):
        return root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test' / {'sdm': 'AMI', 'alimeeting': 'AliMeeting'}[corpus] / 'rttm'
    if corpus == 'nsf':
        return root / 'data/diarizen-nsf-reference/rttm'
    if corpus == 'msdwild':
        return root / 'data/diarization-benchmarks/msdwild/rttm'
    return folder / 'reference.txt'


def load(paths):
    turns = defaultdict(list)
    for p in paths:
        for l in Path(p).read_text().splitlines():
            f = l.split()
            if f and f[0] == 'SPEAKER':
                s, d = float(f[3]), float(f[4])
                if d > 0:
                    turns[f[1]].append((s, s + d, f[7]))
    return turns


def der(ref, hyp):  # phase 1 implementation (scripts/rescore_ami.py), unchanged
    tot = miss = fa = conf = 0.0
    for uri in sorted(set(ref) | set(hyp)):
        R, H = ref.get(uri, []), hyp.get(uri, [])
        lo = min(t[0] for t in R + H); hi = max(t[1] for t in R + H)
        pts = sorted({lo, hi, *[t[0] for t in R + H], *[t[1] for t in R + H]})
        rs = sorted({t[2] for t in R}); hs = sorted({t[2] for t in H})
        ri = {s: i for i, s in enumerate(rs)}; hi_ = {s: i for i, s in enumerate(hs)}
        segs = []
        evr = defaultdict(list); evh = defaultdict(list)
        for s, e, k in R: evr[s].append((k, 1)); evr[e].append((k, -1))
        for s, e, k in H: evh[s].append((k, 1)); evh[e].append((k, -1))
        cr = defaultdict(int); ch = defaultdict(int)
        O = np.zeros((len(rs), len(hs)))
        for a, b in zip(pts[:-1], pts[1:]):
            for k, v in evr.get(a, []): cr[k] += v
            for k, v in evh.get(a, []): ch[k] += v
            A = [k for k, v in cr.items() if v > 0]; B = [k for k, v in ch.items() if v > 0]
            d = b - a
            segs.append((d, A, B))
            for x in A:
                for y in B:
                    O[ri[x], hi_[y]] += d
        mapping = {}
        if len(rs) and len(hs):
            r_i, c_i = linear_sum_assignment(-O)
            mapping = {rs[i]: hs[j] for i, j in zip(r_i, c_i) if O[i, j] > 0}
        for d, A, B in segs:
            tot += d * len(A); miss += d * max(0, len(A) - len(B)); fa += d * max(0, len(B) - len(A))
            correct = sum(1 for x in A if mapping.get(x) in B)
            conf += d * (min(len(A), len(B)) - correct)
    return dict(DER=100 * (miss + fa + conf) / tot, miss=100 * miss / tot, fa=100 * fa / tot, conf=100 * conf / tot, ref_speech=tot)


def birth(p):
    r = subprocess.run(['stat', '-c', '%W', str(p)], capture_output=True, text=True).stdout.strip()
    return float(r) if r and r != '0' else None


def log_check(name, side, roster):
    log = root / 'logs' / (name + '.log')
    raw = log.read_bytes()
    text = raw.replace(b'\x00', b'').decode(errors='replace')
    lines = text.splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith('Loaded configuration:')]
    other_env = ENV['b' if side == 'a' else 'a']
    # the last attempt = from the last configuration load (pipeline loads once per process, recipes/ami.py:205-206)
    last = lines[starts[-1]:] if starts else []
    inf_last = [l.split()[1] for l in last if l.startswith('inference ')]
    batch = [re.search(r"'inference': \{'args': \{[^}]*'batch_size': (\d+)", lines[i]) for i in starts]
    return dict(log=str(log), bytes=len(raw), nul_bytes=raw.count(b'\x00'),
                configuration_loads=len(starts), batch_sizes=[int(b[1]) if b else None for b in batch],
                overriding_lines=sum('Overriding' in l or 'diarizen_batch' in l for l in lines),
                own_env_site_packages=sum(f'env/{ENV[side]}/lib/' in l for l in lines),
                other_env_site_packages=sum(f'env/{other_env}/lib/' in l for l in lines),
                tracebacks_total=sum(l.startswith('Traceback') or 'Traceback (most recent call last)' in l for l in lines),
                tracebacks_last_attempt=sum('Traceback (most recent call last)' in l for l in last),
                errors_last_attempt=[l[:200] for l in last if re.match(r'^\w*(Error|Exception)\b', l)],
                inference_lines_total=sum(l.startswith('inference ') for l in lines),
                inference_last_attempt=len(inf_last), inference_last_attempt_unique=len(set(inf_last)),
                inference_last_attempt_equals_roster=sorted(inf_last) == roster,
                cuda_oom=sum('OutOfMemory' in l or 'CUDA out of memory' in l for l in lines))


res = {}
for name in names:
    model, side, corpus = parse(name)
    folder = OUT / name
    r = dict(model=model, installation=side, corpus=corpus, folder=str(folder), problems=[])
    P = r['problems']
    argv = json.loads((folder / 'command.json').read_text())
    expected_argv = [str(root / 'env' / ENV[side] / 'bin/python'), 'recipes/ami.py', model, corpus, str(folder)]
    r['command'] = argv
    r['command_exact'] = argv == expected_argv
    r['batch_override'] = any('diarizen-batch' in a for a in argv)
    if not r['command_exact']: P.append(f'command.json {argv} != {expected_argv}')
    if r['batch_override']: P.append('--diarizen-batch in command.json')
    roster, files = corpus_inputs(corpus)
    if len(roster) != N[corpus] or len(set(roster)) != N[corpus]: P.append(f'roster size {len(roster)}')
    entries = sorted(folder.iterdir())
    rttms = sorted(p for p in entries if p.suffix == '.rttm')
    allowed = {'.run.lock', 'command.json', 'recordings.json', 'dscore.txt'} | ({'reference.txt'} if corpus == 'voxconverse' else set()) | (
        {'reference.sha256.json'} if corpus == 'nsf' else set())
    r['other_files'] = sorted(p.name for p in entries if p.suffix != '.rttm')
    unexpected = sorted(set(r['other_files']) - allowed)
    missing = sorted(allowed - set(r['other_files']))
    r['unexpected_files'], r['missing_files'] = unexpected, missing
    if unexpected: P.append(f'unexpected files {unexpected}')
    if missing: P.append(f'missing files {missing}')
    recs = json.loads((folder / 'recordings.json').read_text())
    uris = [x['uri'] for x in recs]
    r['recordings'] = len(recs)
    r['recordings_unique'] = len(set(uris))
    if sorted(uris) != roster: P.append('recordings.json is not the roster once each')
    if sorted(p.stem for p in rttms) != roster: P.append('RTTM set is not the roster')
    sizes = {p.stem: p.stat().st_size for p in rttms}
    r['rttm_count'] = len(rttms)
    r['rttm_zero_byte'] = sorted(u for u, s in sizes.items() if s == 0)
    r['rttm_min_bytes'] = min(sizes.values()) if sizes else None
    r['rttm_nlink_gt1'] = sorted(p.name for p in rttms if p.stat().st_nlink > 1)
    if r['rttm_zero_byte']: P.append(f'zero-byte RTTMs {r["rttm_zero_byte"]}')
    if r['rttm_nlink_gt1']: P.append(f'hard-linked RTTMs {r["rttm_nlink_gt1"][:5]}')
    hashes = input_hashes(corpus, files)
    bad_lines = 0
    rttm_sha = {}
    for x in recs:
        u = x['uri']
        f = folder / (u + '.rttm')
        rttm_sha[u] = sha(f)
        if rttm_sha[u] != x['output_sha256']: P.append(f'{u}: output hash')
        h = hashes[u]
        if x['input_sha256'] != h['file_sha256']: P.append(f'{u}: input hash differs from the file')
        if h['expected'] is not None and h['expected'] != h['file_sha256']: P.append(f'{u}: file differs from the manifest')
        if corpus == 'alimeeting' and h['pcm_sha256'] != h['phase1_pcm_sha256']: P.append(f'{u}: AliMeeting PCM differs from phase 1')
        if corpus == 'sdm' and not h['path'].endswith('.Array1-01.wav'): P.append(f'{u}: not Array1-01')
        lines = [l for l in f.read_text().splitlines() if l.strip()]
        fields = {l.split()[1] for l in lines}
        if lines and fields != {u}: P.append(f'{u}: URI field {fields}')
        bad_lines += sum(1 for l in lines if l.split()[0] != 'SPEAKER' or len(l.split()) != 10 or float(l.split()[4]) <= 0)
    r['rttm_bad_lines'] = bad_lines
    if bad_lines: P.append(f'{bad_lines} malformed RTTM lines')
    r['devices'] = sorted({x['device'] for x in recs})
    r['torch'] = sorted({x['torch'] for x in recs})
    r['inference_seconds_sum'] = sum(x['seconds'] for x in recs)
    if r['devices'] != ['cuda'] or r['torch'] != ['2.8.0+cu128']: P.append(f'devices {r["devices"]} torch {r["torch"]}')
    # reference
    ref = reference(corpus, folder)
    r['reference'] = str(ref)
    r['reference_sha256'] = sha(ref)
    r['reference_registered'] = r['reference_sha256'] == REG_BY_CORPUS.get(name)
    if not r['reference_registered']: P.append(f'reference sha256 {r["reference_sha256"]} is not the registered one {REG_BY_CORPUS.get(name)}')
    if corpus == 'nsf':
        receipt = json.loads((folder / 'reference.sha256.json').read_text())
        r['nsf_receipt'] = receipt
        if receipt['sha256'] != r['reference_sha256'] or Path(receipt['reference']).resolve() != ref.resolve(): P.append('NSF receipt mismatch')
    # dscore, exactly the runner's command (recipes/ami.py:259-266), on CPU, with this auditor's interpreter
    cmd = [PY, str(DS / 'score.py'), '-r', str(ref), '-s', *map(str, sorted(folder.glob('*.rttm'))), '--collar', '0', '--n_digits', '15']
    done = subprocess.run(cmd, capture_output=True, text=True, cwd=DS, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                                                                                OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'))
    if done.returncode: P.append(f'dscore exit {done.returncode}: {done.stderr[-300:]}')
    stored_text = (folder / 'dscore.txt').read_text()
    overall = [l for l in stored_text.splitlines() if l.startswith('*** OVERALL ***')]
    r['stored_overall_lines'] = len(overall)
    if len(overall) != 1: P.append('stored dscore.txt has no single OVERALL line')
    stored = float(overall[0].split()[3]) if overall else None
    new = [l for l in done.stdout.splitlines() if l.startswith('*** OVERALL ***')]
    rescored = float(new[0].split()[3]) if new else None
    r['dscore_stored'], r['dscore_rescored'] = stored, rescored
    r['dscore_equal'] = stored is not None and stored == rescored
    r['dscore_text_equal'] = done.stdout == stored_text
    per_file = [l.split()[0] for l in stored_text.splitlines()[2:] if l.strip() and not l.startswith('***')]
    r['dscore_file_rows'] = len(per_file)
    if sorted(per_file) != roster: P.append('dscore.txt rows are not the roster')
    # DER columns of the per-file rows, stored vs re-run
    der_rows = lambda t: {l.split()[0]: l.split()[1] for l in t.splitlines()[2:] if l.strip() and not l.startswith('***')}
    r['dscore_per_file_der_equal'] = der_rows(stored_text) == der_rows(done.stdout)
    if not r['dscore_equal']: P.append(f'dscore re-run {rescored} != stored {stored}')
    own = der(load([ref]), load(rttms))
    r['own_exact'] = own
    r['own_minus_dscore'] = own['DER'] - rescored if rescored is not None else None
    if rescored is None or abs(r['own_minus_dscore']) > 1e-6: P.append(f'own DER {own["DER"]} vs dscore {rescored}')
    # timestamps
    t_cmd = birth(folder / 'command.json')
    m = [p.stat().st_mtime for p in rttms]
    b = [birth(p) for p in rttms]
    r['times'] = dict(folder_birth=birth(folder), command_birth=t_cmd, rttm_first_birth=min(x for x in b if x), rttm_last_mtime=max(m),
                      dscore_mtime=(folder / 'dscore.txt').stat().st_mtime, recordings_mtime=(folder / 'recordings.json').stat().st_mtime)
    if t_cmd is None or min(x for x in b if x) < t_cmd or max(m) > r['times']['dscore_mtime']: P.append('RTTM times outside the run')
    r['log'] = log_check(name, side, roster)
    L = r['log']
    if L['batch_sizes'] and set(L['batch_sizes']) != {32}: P.append(f'log batch sizes {L["batch_sizes"]}')
    if not L['batch_sizes']: P.append('no configuration line in the log')
    if L['overriding_lines']: P.append('override line in the log')
    if L['other_env_site_packages'] or not L['own_env_site_packages']: P.append('log shows the other installation')
    if L['tracebacks_last_attempt'] or L['errors_last_attempt']: P.append('traceback in the last attempt')
    if L['cuda_oom']: P.append('CUDA OOM in the log')
    if not L['inference_last_attempt_equals_roster']:
        r['log_note'] = 'last attempt does not run the whole roster (resumed run?)'
    r['rttm_sha256'] = rttm_sha
    res[name] = r
    print(name, 'problems:', P, 'stored', stored, 'rescored', rescored, 'own', own['DER'], 'text_equal', r['dscore_text_equal'], flush=True)

# A/B pairs among the folders given
pairs = {}
for name in names:
    model, side, corpus = parse(name)
    if side != 'a':
        continue
    bname = f'{model}-independent-b32-{corpus}'
    if bname not in res:
        continue
    A, B = res[name], res[bname]
    fa, fb = OUT / name, OUT / bname
    ino_a = {(p.stat().st_dev, p.stat().st_ino) for p in fa.iterdir()}
    ino_b = {(p.stat().st_dev, p.stat().st_ino) for p in fb.iterdir()}
    same = sum(A['rttm_sha256'][u] == B['rttm_sha256'].get(u) for u in A['rttm_sha256'])
    pairs[f'{model}/{corpus}'] = dict(a=name, b=bname, a_der=A['dscore_rescored'], b_der=B['dscore_rescored'], equal=A['dscore_rescored'] == B['dscore_rescored'],
                                     rttm_byte_identical=same, rttm_total=len(A['rttm_sha256']), shared_inodes=len(ino_a & ino_b),
                                     a_interval=[A['times']['command_birth'], A['times']['dscore_mtime']],
                                     b_interval=[B['times']['command_birth'], B['times']['dscore_mtime']],
                                     disjoint_in_time=A['times']['dscore_mtime'] < B['times']['command_birth'] or B['times']['dscore_mtime'] < A['times']['command_birth'])
    print('pair', model, corpus, pairs[f'{model}/{corpus}'], flush=True)
previous = json.loads(out.read_text()) if out.is_file() else {'folders': {}, 'pairs': {}}
previous['folders'].update(res)
previous['pairs'].update(pairs)
previous['python'] = PY
out.write_text(json.dumps(previous, indent=1))
