"""Independently count the registered direction and quieter-target tests on native CUDA receipts."""
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RELEASE = '99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815'
PARENT = '35e6745b525d733f2cb791e4a48bdc78d66f94641e1d1fbc0cbfe5e6283ddbb6'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    if not path.exists() and path.resolve() == HERE/'cuda-registration.md':
        root = next(parent for parent in HERE.parents if (parent/'evidence/historical-documents.zip').is_file())
        with ZipFile(root/'evidence/historical-documents.zip') as documents:
            return hashlib.sha256(documents.read(path.resolve().relative_to(root).as_posix())).hexdigest()
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def recount(rows):
    if [r['scene'] for r in rows] != list(range(16)):
        raise ValueError('Incomplete, repeated or unordered Gate 3 scene')
    joint = quiet = 0
    for r in rows:
        metrics = r['si_snr']
        assert r['level'] == 0 and len(metrics) == len(r['wave_sha256']) == 4
        assert all(len(v) == 3 and all(math.isfinite(x) for x in v) for v in metrics)
        chosen = [max(range(3), key=v.__getitem__) for v in metrics]
        q = r['quiet_target']
        assert q in (0, 1, None) and chosen == r['chosen']
        switched = chosen[:2] == [0, 1]
        quiet_ok = chosen[q] == q if q is not None else None
        assert r['joint'] == switched and r['quiet_correct'] == quiet_ok
        joint += switched
        quiet += bool(quiet_ok)
    return dict(n=16,joint=joint,quiet=quiet)


def assess(root, config):
    fresh = HERE.parent/'fresh-inputs.json'
    definition = read(fresh)
    assert definition['thresholds'] == dict(n=16,joint=12,quiet=12)
    assert not definition['train_val_speaker_overlap']
    results = {}
    updates = {}
    hashes = {}
    for arm in ('release','original','radial'):
        path = root/arm
        end = read(path/'done.json')
        bind = end['binding']
        assert bind['arm'] == arm and bind['inputs'] == sha(fresh) and bind['config'] == sha(config)
        assert bind['design'] == sha(HERE/'cuda-registration.md') and bind['script'] == sha(HERE/'cuda_native.py')
        hashes[arm] = {'done':sha(path/'done.json')}
        if arm == 'release':
            assert bind['weights'] == RELEASE
        else:
            assert bind['initial'] == PARENT and bind['endpoint'] == sha(path/'resume.pt')
            progress = read(path/'progress.json')
            assert progress['binding'] == {k:v for k,v in bind.items() if k != 'endpoint'}
            assert progress['next_sample'] == len(bind['sampler']) == 512
            assert [uid for r in progress['updates'] for uid in r['ids']] == bind['sampler']
            assert len(progress['updates']) == 64 and len(set(bind['sampler'])) == 512
            assert all(r['updated'] in (0,1) for r in progress['updates'])
            updates[arm] = sum(r['updated'] for r in progress['updates'])
            assert updates[arm] == progress['optimizer_updates'] == progress['global_step']-750
            hashes[arm].update(endpoint=bind['endpoint'],progress=sha(path/'progress.json'))
        panels = {}
        for name in ('historical','validation','fresh'):
            file = path/(name+'.json')
            trial = read(file)
            assert trial['binding'] == bind
            panels[name] = recount(trial['rows'])
            assert panels[name] == end['panels'][name]
            assert all(trial[key] == panels[name][key] for key in ('joint','quiet'))
            if name == 'fresh':
                for row, roster in zip(trial['rows'],definition['rows'],strict=True):
                    p0,p1 = roster['power'][:2]
                    assert p0 != p1 and row['scene'] == roster['index']
                    assert row['quiet_target'] == int(p1 < p0)
            hashes[arm][name] = sha(file)
        results[arm] = panels
    def passes(arm):
        return all(results[arm][panel][metric] >= 12 for panel in ('historical','fresh') for metric in ('joint','quiet'))
    matched = updates['original'] == updates['radial']
    control = passes('release')
    choice = next((arm for arm in ('original','radial') if matched and control and passes(arm)),None)
    if not matched:
        decision = 'INCONCLUSIVE: unequal successful optimizer updates'
    elif not control:
        decision = 'INCONCLUSIVE: release positive control failed'
    else:
        decision = 'Gate 3 passed' if choice else 'Gate 3 thresholds not met'
    return dict(panels=results, receipts=hashes, successful_updates=updates,
                comparable_update_counts=matched, release_control_passed=control,
                decision=decision, selected_arm=choice)
