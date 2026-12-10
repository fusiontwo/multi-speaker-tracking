"""Licensed Gemma run planning, chunk validation and private two-scorer publication."""
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pllm_common as C
import pllm_gemma_rotation as rotation

CONDITIONS = ('baseline', 'sft', 'zero', 'shuffle', 'different_audio', 'rotate90', 'query')
SUITES = {'eval': CONDITIONS[:2], 'controls': CONDITIONS[1:], 'rotation': rotation.PAIR}
CHUNK = 400
MAX_NEW = 1024


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False) + '\n').encode()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def install(path, data):
    """A retry can reproduce the same bytes. Never replace an existing result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.partial-', delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ValueError(f'conflicting existing output {path}')
            sync_dir(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


def preflight(stage, volume, data=0, largest=0):
    if min(data, largest) < 0:
        raise ValueError('negative budget')
    # E4B adapter + projector + AdamW moments are ~288 MB fp32.
    # Allow 1 GB per checkpoint generation and 1 GB scratch, plus stage output.
    budget = dict(capture=31_000_000_000, reserve=20_000_000_000, checkpoint=1_000_000_000,
                  temporary=1_000_000_000 + largest,
                  output=data if stage == 'download' else 1_000_000_000)
    free = shutil.disk_usage(volume).free
    needed = sum(budget.values())
    print(json.dumps(dict(stage=stage, volume=str(volume), free=free, needed=needed, budget=budget)), flush=True)
    if free < needed:
        raise ValueError(f'{stage}: insufficient free disk ({free} < {needed})')


def revision(model):
    model = Path(model).resolve(strict=True)
    receipt = json.loads((model / 'licensed-snapshot.json').read_text())
    rev = receipt['revision']
    if (receipt['repo'] != 'google/gemma-3n-E4B-it' or not re.fullmatch('[0-9a-f]{40}', rev)
            or model != (C.OUT / 'model' / f'gemma-3n-E4B-it@{rev}').resolve()):
        raise ValueError('expected the official pinned E4B download directory')
    files = receipt['files']
    if 'config.json' not in files or not any(n.endswith('.safetensors') for n in files):
        raise ValueError('incomplete E4B receipt')
    for name, entry in files.items():
        stat = (model / name).stat()
        if [stat.st_size, stat.st_mtime_ns] != [entry['size'], entry['mtime_ns']]:
            raise ValueError(f'snapshot changed: {name}')
    return rev


def read_scenes(path):
    scenes = {}
    for line in path.read_text().splitlines():
        sc = json.loads(line)
        if sc['id'] in scenes:
            raise ValueError(f'duplicate scene in {path}: {sc["id"]}')
        scenes[sc['id']] = sc
    return scenes


def changed_query(sc, q):
    """Same scene, a different unambiguous T4 target; prefer another audible speaker."""
    present = [(i, s) for i, s in enumerate(sc['sources']) if not s['dropped']]
    coords = [(C.snap_az(s['az']), C.snap_dist_dm(s['dist'])) for _, s in present]
    template = C.PROMPTS['T4']['user']['Specific location'][0]
    for (i, s), (az, dm) in zip(present, coords):
        if i != q['target_source'] and coords.count((az, dm)) == 1 and C.answer_t4(s) != q['answer']:
            break
    else:
        if q['target_source'] is None:
            return None
        az = next((a for a in C.AZ_VALUES if all(C.circ_diff(a, s['az']) >= 90 for _, s in present)), None)
        if az is None:
            return None
        i, s, dm = None, None, C.DIST_DM[0]
    user = template.format(azimuth=az, distance=f'{int(dm)/10:.1f}')
    return dict(task='T4', category='Specific location', target_source=i, user=user, answer=C.answer_t4(s))


def cases(root, split, cond):
    """Return condition-specific scorer truth and original (scene, QA offset) order."""
    scenes = read_scenes(root / f'data/specs-{split}.jsonl')
    if cond in rotation.PAIR:
        return rotation.cases(root, split, cond, scenes)
    rotated = read_scenes(root / f'data/specs-{split}sub-rot90.jsonl') if cond == 'rotate90' else {}
    items = []
    for sid, sc in scenes.items():
        original = sc['qa'].copy()
        if sid in rotated:
            sc['sources'] = rotated[sid]['sources']
        for qi, q in enumerate(original):
            if cond == 'rotate90':
                matches = [v for v in rotated.get(sid, {}).get('qa', [])
                           if (v['task'], v['user']) == (q['task'], q['user'])]
                if not matches:
                    continue
                if len(matches) != 1:
                    raise ValueError(f'ambiguous rotated QA {sid}/{qi}')
                q = matches[0]
            elif cond == 'query':
                q = changed_query(sc, q) if q['task'] == 'T4' else None
                if q is None:
                    continue
            sc['qa'][qi] = q
            items.append((sid, qi, q))
    if not items or (cond == 'rotate90' and len(items) != sum(len(s['qa']) for s in rotated.values())):
        raise ValueError(f'incomplete {split}/{cond} QA plan')
    return scenes, items


def donors(items, audio_scenes=None):
    """Cyclic same-task derangement. A changed scene ID can still name identical RSL audio."""
    groups = defaultdict(list)
    for sid, qi, q in items:
        groups[q['task']].append((sid, qi))
    keys = {}
    if audio_scenes is not None:
        for sid, sc in audio_scenes.items():
            sources = tuple((s.get('member', s.get('utt')), s['start'], s['n'])
                            for s in sc['sources'] if not s['dropped'])
            keys[sid] = (sc['n_samples'], sources)
    result = {}
    for group in groups.values():
        for step in range(1, len(group)):
            shifted = group[step:] + group[:step]
            if all(sid != other and (not keys or keys[sid] != keys[other])
                   for (sid, _), (other, _) in zip(group, shifted)):
                result.update((key, other) for key, (other, _) in zip(group, shifted))
                break
        else:
            raise ValueError('no same-task cyclic donor assignment with distinct inputs')
    return result


def validate(rows, items, max_new=MAX_NEW):
    if len(rows) != len(items):
        raise ValueError(f'expected {len(items)} predictions, found {len(rows)}')
    for row, (sid, qi, q) in zip(rows, items):
        if (type(row['qa']) is not int or (row['id'], row['qa']) != (sid, qi)
                or (row['task'], row['user'], row['reference'], row['category'])
                != (q['task'], q['user'], q['answer'], q.get('category'))
                or not isinstance(row['prediction'], str) or type(row['new_tokens']) is not int
                or not 0 <= row['new_tokens'] <= max_new):
            raise ValueError(f'unexpected or incomplete prediction at {sid}/{qi}')


def chunk_path(stage, split, cond, offset):
    return stage / 'chunks' / f'{split}-{cond}-{offset}.json'


def validate_chunk(binding, rows, items):
    validate(rows, items)
    cond = binding[2]
    for row in rows:
        if (row['condition'] != cond or (row['audio_id'] != row['id']) != (cond == 'different_audio')
                or (cond == 'baseline' and (row['spatial_id'] is not None or row['projected_sha'] is not None))
                or (cond != 'baseline' and (row['spatial_id'] != row['id']) != (cond == 'shuffle'))):
            raise ValueError(f'wrong conditioning in chunk {binding}')
        digests = [row['mono_sha'], row['prompt_sha']]
        if cond != 'baseline':
            digests.append(row['projected_sha'])
        if not all(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h) for h in digests):
            raise ValueError('missing input fingerprints')


def seal(path, binding, rows, items):
    validate_chunk(binding, rows, items)
    payload = dict(binding=binding, rows=rows)
    install(path, encoded(dict(payload=payload, sha256=hashlib.sha256(encoded(payload)).hexdigest())))


def unseal(path, binding, items):
    envelope = json.loads(path.read_bytes())
    payload = envelope['payload']
    if payload['binding'] != binding or envelope['sha256'] != hashlib.sha256(encoded(payload)).hexdigest():
        raise ValueError(f'chunk provenance or digest differs: {path}')
    validate_chunk(binding, payload['rows'], items)
    return payload['rows']


def score_pair(folder, split, cond):
    # Each unmodified main sees only the validated predictions and matching scene truth.
    for kind, exe in [('A', C.ART / 'env/dixtral/bin/python'), ('B', '/usr/bin/python3')]:
        subprocess.run([exe, '-I', '-B', __file__, 'scorer', kind, str(folder), split, cond], check=True,
                       stdout=subprocess.DEVNULL)


def scorer(kind, folder, split, cond):
    if kind == 'A':
        import pllm_score as scorer_module
        scorer_module.C.OUT = Path(folder)
    else:
        import pllm_score_independent as scorer_module
        scorer_module.ROOT = Path(folder)
    sys.argv[1:] = [split, cond]
    scorer_module.main()


def publish(stage, plans, run_hash, chunk_size=CHUNK, scoring=score_pair):
    # Read ALL expected chunks in manifest order before either scorer can run.
    rows = {}
    paths = set()
    for (split, cond), (_, items) in plans.items():
        output = []
        for off in range(0, len(items), chunk_size):
            path = chunk_path(stage, split, cond, off)
            paths.add(path)
            output.extend(unseal(path, [run_hash, split, cond, off], items[off:off+chunk_size]))
        validate(output, items)
        rows[split, cond] = output
    if set((stage / 'chunks').glob('*.json')) != paths:
        raise ValueError('unexpected committed chunks in run')
    dest = stage / 'results'
    with tempfile.TemporaryDirectory(prefix='.publish-', dir=stage) as tmp:
        root = Path(tmp) / 'results'
        for (split, cond), output in rows.items():
            work = root / cond
            scenes, _ = plans[split, cond]
            install(work / f'data/specs-{split}.jsonl', b''.join(encoded(sc) for sc in scenes.values()))
            install(work / f'eval/{cond}-{split}.jsonl', b''.join(encoded(row) for row in output))
        if dest.exists():
            receipt = json.loads((dest / 'publication.json').read_text())
            if (receipt['run'] != run_hash or tree_hashes(dest) != receipt['files']
                    or any(sha(dest / p) != h for p, h in tree_hashes(root).items())):
                raise ValueError('existing publication differs')
            return
        for split, cond in rows:
            scoring(root / cond, split, cond)
            for label in ('A', 'B', 'AB'):
                scorefile = root / cond / f'eval/score-{label}-{split}.json'
                json.loads(scorefile.read_bytes())
                with scorefile.open('rb') as f:
                    os.fsync(f.fileno())
            sync_dir(root / cond / 'eval')
        install(root / 'publication.json', encoded(dict(run=run_hash, files=tree_hashes(root))))
        for d in sorted((d for d in root.rglob('*') if d.is_dir()), reverse=True):
            sync_dir(d)
        os.rename(root, dest)
        sync_dir(stage)


def tree_hashes(root):
    return {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file() and p != root/'publication.json'}


@contextmanager
def exclusive(path):
    path.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def speech_digest(split):
    scenes = read_scenes(C.OUT / f'data/specs-{split}.jsonl')
    files = sorted({s['utt'] for sc in scenes.values() for s in sc['sources'] if not s['dropped']})
    return hashlib.sha256(encoded([(name, sha(C.LIBRI/name)) for name in files])).hexdigest()


def fingerprint(mode, run, model, ck):
    assets = ['plan.json', 'data/prompts-appendixD.json', 'data/rsl-mono.npz', 'data/mrir-test.npz']
    for split in ('test', 'rsl'):
        assets.extend(f'data/{name}-{split}.{ext}' for name, ext in [('specs','jsonl'), ('index','json'), ('emb','npy')])
        if mode == 'controls':
            assets += [f'data/specs-{split}sub-rot90.jsonl', f'controls/index-{split}-rot90.json',
                       f'controls/emb-{split}-rot90.npy']
    if mode == 'rotation':
        assets += [str(rotation.FOLDER / p) for p in ('inputs.json', 'test-reference.npy', 'test-plus90.npy')]
        assets += ['controls/emb-rsl-rot90.npy', 'controls/index-rsl-rot90.json']
    scripts = ['pllm_gemma_run.py', 'pllm_gemma_rotation.py', 'pllm_gemma3n.py', 'gemma_when_licensed.sh', 'pllm_model.py',
               'pllm_common.py', 'pllm_score.py', 'pllm_score_independent.py']
    return dict(run=str(run.resolve()), mode=mode, revision=revision(model), snapshot=sha(model/'licensed-snapshot.json'),
                checkpoint=sha(ck), test_speech=speech_digest('test'), max_new=MAX_NEW, chunk=CHUNK, conditions=SUITES[mode],
                assets={p: sha(C.OUT/p) for p in assets}, scripts={p: sha(HERE/p) for p in scripts})


def check_completed(saved, rev):
    if (not saved['state']['done'] or saved.get('revision') != rev
            or saved.get('plan') != json.loads((C.OUT/'plan.json').read_text())):
        raise ValueError('expected the completed checkpoint for this Gemma revision and plan')


def suite(mode, run, model):
    ck = run / 'train/resume.pt'
    stage = run / mode
    preflight(mode, run)
    with exclusive(stage):
        identity = fingerprint(mode, run, model, ck)
        # Do not bind a retry directory to an unfinished trainer or start baseline chunks for it.
        import torch
        saved = torch.load(ck, map_location='cpu', mmap=True, weights_only=False)
        check_completed(saved, identity['revision'])
        if saved.get('training_identity') != sha(run/'train/run.json'):
            raise ValueError('checkpoint differs from the training run manifest')
        del saved
        install(stage/'run.json', encoded(identity))
        run_hash = hashlib.sha256(encoded(identity)).hexdigest()
        plans = {}
        for split in ('test', 'rsl'):
            for cond in SUITES[mode]:
                scenes, items = cases(C.OUT, split, cond)
                counts = Counter(q['task'] for _, _, q in items)
                if cond in ('baseline', 'sft', 'zero', 'shuffle', 'different_audio'):
                    if counts != {t: 512 for t in ('T1','T2','T3','T4')}:
                        raise ValueError(f'incomplete registered split: {counts}')
                if cond == 'rotate90':
                    tasks = ('T1','T2','T3') if split == 'test' else ('T1','T2')
                    if counts != {t: 128 for t in tasks}:
                        raise ValueError(f'incomplete registered rotation subset: {counts}')
                plans[split, cond] = scenes, items
                for off in range(0, len(items), CHUNK):
                    path = chunk_path(stage, split, cond, off)
                    subset = items[off:off+CHUNK]
                    binding = [run_hash, split, cond, off]
                    if path.exists():
                        unseal(path, binding, subset)
                        continue
                    with tempfile.TemporaryDirectory(prefix='.infer-', dir=stage) as temp:
                        out = Path(temp) / 'rows.jsonl'
                        args = ['flock', C.ART/'large-gpu.lock', 'flock', C.ART/'dicow-second-gpu.lock',
                                'timeout', '1800', 'taskset', '-c', '8-11', 'nice', '-n', '10',
                                sys.executable, '-I', '-B', HERE/'pllm_gemma3n.py', 'eval', '--licensed',
                                '--model-dir', model, '--ple-on-cpu', '--split', split, '--condition', cond,
                                '--offset', str(off), '--limit', str(CHUNK), '--max-new', str(MAX_NEW), '--out', out]
                        if cond != 'baseline':
                            args.extend(['--ckpt', ck, '--checkpoint-sha', identity['checkpoint']])
                        subprocess.run(args, check=True)
                        rows = [json.loads(l) for l in out.read_text().splitlines()]
                        seal(path, binding, rows, subset)
        if fingerprint(mode, run, model, ck) != identity:
            raise ValueError('inputs changed during evaluation')
        preflight('publication', stage)
        publish(stage, plans, run_hash)


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    if action == 'scorer':
        scorer(*args)
    elif action == 'revision':
        print(revision(args[0]))
    elif action in SUITES:
        suite(action, Path(args[0]), Path(args[1]))
    else:
        raise SystemExit('unknown Gemma run action')
