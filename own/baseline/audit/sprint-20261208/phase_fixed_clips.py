"""Matched physical frame intervention on a finite clean speech corpus."""
import hashlib
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'practical-20261208'))
from phase_room_rotation import p

r = p.R
BATCH = 16
PANELS = {'train': 123754, 'development_a': 61553, 'development_b': 87343}
ARMS = ('fixed', 'redrawn')


def corpus(channels, seed, bank, pool, render_features):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(256 // BATCH):
        b = r.assemble(rng, channels, BATCH, bank, pool, label_empty_context=True, label_rir_support=True)
        np.testing.assert_array_equal(r.mpe_batch(b['mics']).astype('f4'), b['mpe'])
        parts.append({k: b[k] for k in ('mpe', 'truth', 'mics', 'lab')})
        parts[-1]['features'] = np.asarray(render_features(r.to_device(b)))
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def rotated(panel, ids, rng):
    radians = rng.uniform(-np.pi, np.pi, len(ids))
    mics = panel['mics'][ids].copy()
    x, y = mics[..., 0].copy(), mics[..., 1].copy()
    cos, sin = np.cos(radians)[:, None], np.sin(radians)[:, None]
    mics[..., 0], mics[..., 1] = x*cos - y*sin, x*sin + y*cos
    lab = panel['lab'][ids].copy()
    active = lab[:, 0] != r.NO_AZ
    az = (panel['truth'][ids, 0][active] + np.degrees(radians[active]) + 180) % 360 - 180
    lab[active, 0] = np.abs(az[:, None] - r.grids()[0]).argmin(1)
    return r.mpe_batch(mics).astype('f4'), lab


def predictor(gd, rest):
    @jax.jit
    def estimate(params, features, mpe):
        az = r.forward_logits(nnx.merge(gd, params, rest), features, mpe)[0]
        return jnp.stack([az[:, :r.NO_AZ].argmax(1), az.argmax(1)], axis=1), jnp.isfinite(az).all()
    return estimate


def evaluate(predict, weights, panel):
    results = []
    for i in range(0, len(panel['lab']), BATCH):
        ids = slice(i, i+BATCH)
        result, finite = predict(weights, panel['features'][ids], panel['mpe'][ids])
        assert bool(finite)
        results.append(np.asarray(result))
    return np.concatenate(results).astype('u1')


def summarize(predictions, truth):
    active = np.isfinite(truth[:, 0])
    report = p.G._gate3d_azimuth_metrics(predictions[active], truth[active, 0], r.grids()[0])
    return dict(report, silence=int((~active).sum()),
                correct_silence=int((predictions[~active, 1] == r.NO_AZ).sum()))


def main():
    assert {d.platform for d in jax.devices()} == {'cpu'}
    start = time.monotonic()
    output = r.OUT / 'sprint-finite-clean'
    output.mkdir(exist_ok=True)
    scope, template = p.native.setup()
    parent = r.tree_load(p.PARENT, template)
    states = dict.fromkeys(ARMS, parent)
    funcs = r.make_fns(scope['gd'], scope['rest'], scope['hp'], scope['ut'])
    predict = predictor(scope['gd'], scope['rest'])
    cu, mh, _, _ = r.import_official()
    hp = mh.HParams()
    assert (hp.window_size, hp.hop_size) == (scope['hp'].window_size, scope['hp'].hop_size)
    gd, release, rest = nnx.split(cu.load_model(checkpoint_path=r.tb.CKPT, hparams=hp), nnx.Param, ...)
    released_predict = predictor(gd, rest)

    def objective(params, features, mpe, labels):
        return funcs['losses_x'](params, features, mpe, labels)[0]

    @jax.jit
    def step(state, features, mpe, labels):
        params, adam = state
        loss, grad = jax.value_and_grad(objective)(params, features, mpe, labels)
        delta, adam = scope['tx'].update(grad, adam, params)
        return (optax.apply_updates(params, delta), adam), loss

    train, val = r.Window(), r.Window()
    train.set([371, 372, 373, 374], wait=False)
    val.shards = {0: r.load_shard(r.VALBANK)}
    val.keys, val.counts = [0], [len(val.shards[0]['length'])]
    files, dev_files = r.train_pool_files(0, 96), r.val_pool_files(96)
    assert {f.parent.parent.name for f in files}.isdisjoint(f.parent.parent.name for f in dev_files)
    pool, dev = [r.load_pool(group, threads=1) for group in (files, dev_files)]
    assert len(pool) == len(files) and len(dev) == len(dev_files)
    report = dict(start_sha256=p.native.sha(p.PARENT), backend='cpu', training_examples=512,
                  batch_size=BATCH, crop_seeds=PANELS, features_sha256={}, speaker_ids={},
                  rir_sha256={str(i): p.native.sha(r.shard_path(i)) for i in train.keys},
                  development_rir_sha256=p.native.sha(r.VALBANK), learning_curve={}, endpoints={},
                  updates_per_arm=512, official_updates=0, optimizer_milestones={})
    for key, group in [('train', files), ('development', dev_files)]:
        report['speaker_ids'][key] = sorted({f.parent.parent.name for f in group})
    panels, rows = {}, {}
    for split, seed in PANELS.items():
        for channels in (4, 7):
            name = f'{split}_{channels}'
            bank, voices = (train, pool) if split == 'train' else (val, dev)
            panel = corpus(channels, seed+channels, bank, voices, funcs['features'])
            panels[name] = panel
            rows[f'{name}__truth'] = panel['truth']
            report['features_sha256'][name] = hashlib.sha256(panel['features']).hexdigest()
            assert np.isfinite(panel['features']).all()

    def measure(key, fn, params):
        report['learning_curve'][key] = {}
        for name, panel in panels.items():
            pred = evaluate(fn, params, panel)
            rows[f'{name}__{key}'] = pred
            report['learning_curve'][key][name] = summarize(pred, panel['truth'])

    measure('parent', predict, parent[0])
    measure('released', released_predict, release)
    shuffle = np.random.default_rng(171629)
    rotation = np.random.default_rng(137841)
    losses = {arm: [] for arm in ARMS}
    for epoch in range(16):
        orders = {ch: shuffle.permutation(256).reshape(-1, BATCH) for ch in (4, 7)}
        for pos in range(16):
            for column, channels in enumerate((4, 7)):
                update = epoch*32 + pos*2 + column + 1
                ids, panel = orders[channels][pos], panels[f'train_{channels}']
                features = panel['features'][ids]
                for arm in ARMS:
                    mpe, labels = panel['mpe'][ids], panel['lab'][ids]
                    if arm == 'redrawn' and epoch:
                        mpe, labels = rotated(panel, ids, rotation)
                    states[arm], loss = step(states[arm], features, mpe, labels)
                    losses[arm].append(float(loss))
                if update in (32, 128, 512):
                    digests = {arm: r.params_digest(states[arm]) for arm in ARMS}
                    assert (digests['fixed'] == digests['redrawn']) == (update == 32)
                    report['optimizer_milestones'][update] = digests
                    for arm in ARMS:
                        measure(f'{arm}_{update}', predict, states[arm][0])
                    print(f'Adam {98656 + update}, elapsed {time.monotonic()-start:.1f}s', flush=True)

    for arm in ARMS:
        assert np.isfinite(losses[arm]).all()
        path = output / f'{arm}-99168.npz'
        if not path.exists():
            r.tree_save(path, states[arm])
        restored = r.tree_load(path, template)
        assert r.params_digest(restored) == report['optimizer_milestones'][512][arm]
        for name, panel in panels.items():
            np.testing.assert_array_equal(evaluate(predict, restored[0], panel), rows[f'{name}__{arm}_512'])
        rows[f'{arm}_loss'] = np.asarray(losses[arm])
        report['endpoints'][arm] = dict(name=path.name, sha256=p.native.sha(path), verified_rows=256*len(panels))
    rowfile = HERE / 'phase-fixed-clips-predictions.npz'
    with r.atomic_output(rowfile, 'wb') as f:
        np.savez_compressed(f, **rows)
    report.update(row_sha256=p.native.sha(rowfile), elapsed_cpu_run_seconds=time.monotonic()-start)
    r.write_json(HERE / 'phase-fixed-clips.json', report)


if __name__ == '__main__':
    main()
