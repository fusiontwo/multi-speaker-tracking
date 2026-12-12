"""Compress the released model into the native small architecture. Research transfer only."""
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'practical-20261208'))
from phase_room_rotation import forward, p


def transfer(small, large):
    source = flatten_dict(nnx.to_pure_dict(large))
    target = flatten_dict(nnx.to_pure_dict(small))
    blocks = sorted(large['transformer_block_list'])
    endpoints = [blocks[0], blocks[-1]]
    heads = {}
    for block in endpoints:
        kernel = source['transformer_block_list', block, 'attention', 'out', 'kernel']
        importance = np.linalg.norm(np.asarray(kernel).reshape(kernel.shape[0], -1), axis=1)
        heads[block] = np.sort(np.argsort(importance)[-2:]).tolist()
    mapped = {}
    for path, template in target.items():
        source_path = path
        if path[0] == 'transformer_block_list':
            block = endpoints[path[1]]
            source_path = (path[0], block, *path[2:])
        value = source[source_path]
        if value.shape != template.shape:
            assert path[2] == 'attention'
            axis = 1 if path[-1] == 'kernel' and path[-2] != 'out' else 0
            value = jnp.take(value, np.array(heads[block]), axis=axis)
        assert value.shape == template.shape
        mapped[path] = value
    state = jax.tree.map(lambda x: x, small)
    nnx.replace_by_pure_dict(state, unflatten_dict(mapped))
    return state, heads


def main():
    start = time.monotonic()
    r = p.R
    scope, template = p.native.setup()
    parent = r.tree_load(p.PARENT, template)[0]
    student = forward(scope['gd'], scope['rest'], scope['hp'], scope['ut'])
    cu, mh, _, ut = r.import_official()
    hp = mh.HParams()
    gd, release, rest = nnx.split(cu.load_model(checkpoint_path=r.tb.CKPT, hparams=hp), nnx.Param, ...)
    teacher = forward(gd, rest, hp, ut)
    params, heads = transfer(parent, release)
    render = r.make_fns(scope['gd'], scope['rest'], scope['hp'], scope['ut'])['wave']
    opt = optax.adam(1e-4)
    state = opt.init(params)

    @jax.jit
    def update(weights, adam, wave, geo, target, latent, labels):
        def loss(w):
            logits, hidden = student(w, wave, geo)
            supervised = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
            soft = optax.softmax_cross_entropy(logits, jax.nn.softmax(target)).mean()
            alignment = optax.cosine_distance(hidden, latent).mean()
            return (supervised + soft) / 2 + alignment
        value, grad = jax.value_and_grad(loss)(weights)
        change, adam = opt.update(grad, adam, weights)
        return optax.apply_updates(weights, change), adam, value

    training = r.Window()
    training.set([371], wait=False)
    val = r.Window()
    val.shards = {0: r.load_shard(r.VALBANK)}
    val.keys, val.counts = [0], [len(val.shards[0]['length'])]
    files, dev_files = r.train_pool_files(0, 96), r.val_pool_files(96)
    assert {f.parent.parent.name for f in files}.isdisjoint(f.parent.parent.name for f in dev_files)
    pool, dev = [r.load_pool(group, threads=1) for group in (files, dev_files)]
    rng = np.random.default_rng(784522)
    initial = params
    losses = []
    for step in range(256):
        b = r.assemble(rng, (4, 7)[step % 2], 8, training, pool, label_empty_context=True)
        wave = render(r.to_device(b))
        targets, latent = teacher(release, wave, b['mpe'])
        params, state, value = update(params, state, wave, b['mpe'], targets, latent, b['lab'][:, 0])
        losses.append(float(value))
    assert np.isfinite(losses).all()
    output = r.OUT / 'sprint-transfer-256.npz'
    r.tree_save(output, params)
    restored = r.tree_load(output, parent)
    report = dict(teacher_block_heads=heads, modified_updates=len(losses), official_updates=0,
                  loss=losses, sha256=p.native.sha(output), train_sha256=p.native.sha(r.shard_path(371)),
                  dev_sha256=p.native.sha(r.VALBANK), development={})
    for channels in (4, 7):
        b = r.assemble(np.random.default_rng(61553+channels), channels, 128, val, dev, label_empty_context=True)
        wave = render(r.to_device(b))
        valid = b['keep_s'].astype(bool)
        panel = {}
        for name, fn, weights in [('parent', student, parent), ('transferred', student, initial),
                                  ('trained', student, restored), ('released', teacher, release)]:
            logits = np.concatenate([np.asarray(fn(weights, wave[i:i+8], b['mpe'][i:i+8])[0]) for i in range(0,128,8)])
            labels = np.stack([logits[:, :r.NO_AZ].argmax(1), logits.argmax(1)], axis=1)
            panel[name] = p.G._gate3d_azimuth_metrics(labels[valid], b['truth'][valid,0], r.grids()[0])
            panel[name]['silent_correct'] = int((labels[~valid,1] == r.NO_AZ).sum())
            panel[name]['silent_n'] = int((~valid).sum())
        report['development'][channels] = panel
    report['cpu_elapsed_seconds'] = time.monotonic() - start
    r.write_json(HERE / 'phase-transfer.json', report)


if __name__ == '__main__':
    main()
