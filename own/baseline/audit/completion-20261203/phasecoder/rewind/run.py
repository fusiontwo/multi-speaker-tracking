"""Cross the learned two-layer spatial projection with the rest of the native small model."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import minimal as m
from minimal import R, jax, jnp, nnx, np, optax


def exchange(receiver, donor):
    changed = []
    def choose(path, left, right):
        parts = [getattr(key, 'key', None) for key in path]
        if parts[0] in ('dense_1', 'dense_2'):
            changed.append((parts[0], parts[1]))
            return right
        return left
    result = jax.tree_util.tree_map_with_path(choose, receiver, donor)
    assert set(changed) == {(layer, part) for layer in ('dense_1','dense_2') for part in ('bias','kernel')}
    assert len(changed) == 4
    return result


def main(out):
    assert jax.default_backend() == 'cpu'
    hp, graph, fresh, rest, utils = R.build(R.SMALL, seed=0)
    origin = m.src.PARENT / 'final-params.npz'
    assert R.tb.sha256(origin) == m.src.read(m.src.PARENT / 'verified.json')['checkpoint_sha256']
    learned = R.tree_load(origin, fresh)
    arms = {'fresh_dense_on_endpoint': exchange(learned, fresh), 'learned_dense_on_initial': exchange(fresh, learned)}
    assert R.params_digest(exchange(arms['fresh_dense_on_endpoint'], learned)) == R.params_digest(learned)
    assert R.params_digest(exchange(arms['learned_dense_on_initial'], fresh)) == R.params_digest(fresh)
    starts = {name:R.params_digest(p) for name,p in dict(initial=fresh, endpoint=learned, **arms).items()}
    assert len(set(starts.values())) == 4
    render = m.src.renderer()
    train, train_ids = m.speech(R.train_pool_files(9,900), 16)
    dev, dev_ids = m.speech(R.val_pool_files(600), 12)
    assert dict(train=train_ids,dev=dev_ids) == m.src.read(HERE.parent/'minimal/contexts.json')
    def data(w):
        return m.corpus(w, m.rings([0]), m.TWO, render, hp, utils)
    tr, va = data(train), data(dev)
    schedule = optax.join_schedules([optax.linear_schedule(0.,1e-4,200),optax.constant_schedule(1e-4)],[200])
    tx = optax.adamw(schedule, **R.CFG['adamw'])
    def loss(params, features, geometry, labels):
        azi, dist, elev, _ = R.forward_logits(nnx.merge(graph, params, rest), features, geometry)
        return sum(w*optax.softmax_cross_entropy_with_integer_labels(l,labels[:,i]).mean()
                   for i,(l,w) in enumerate(((azi,1.),(elev,1.),(dist,.5))))

    @jax.jit
    def step(params, state, features, geometry, labels):
        grads = jax.grad(loss)(params, features, geometry, labels)
        updates, state = tx.update(grads, state, params)
        return optax.apply_updates(params, updates), state

    @jax.jit
    def predict(params, features, geometry):
        return R.forward_logits(nnx.merge(graph,params,rest), features, geometry)[0]

    def evaluate(params, ds):
        return m.score(np.concatenate([np.array(predict(params, ds['f'][k:k+8], ds['m'][k:k+8]))
                                       for k in range(0,len(ds['f']),8)]), ds)

    rng = np.random.default_rng(908)
    groups = np.unique(np.stack([tr['array'],tr['direction']],axis=1),axis=0)
    deck, order = [], []
    for _ in range(600):
        while len(deck) < 8:
            for a,d in groups[rng.permutation(len(groups))]:
                deck.append(int(rng.choice(np.flatnonzero((tr['array']==a)&(tr['direction']==d)))))
        order.append(deck[:8])
        del deck[:8]

    def run(params, length):
        state = tx.init(params)
        records = []
        for k in range(length+1):
            if k in (0,50,200,400,600):
                records.append(dict(step=k, train=evaluate(params,tr), dev=evaluate(params,va)))
            if k < length:
                ix = order[k]
                params,state = step(params,state,tr['f'][ix],tr['m'][ix],tr['lab'][ix])
        return params,records

    for name, p in [('initial',fresh),('endpoint',learned)]:
        ref = m.src.read(HERE.parent/f'minimal/0-{name}.json')
        assert ref['script_sha'] == R.tb.sha256(Path(m.__file__))
        assert run(p,50)[1] == ref['history'][:2]
    controls = m.src.read(HERE.parent/'minimal/controls-0.json')
    assert controls['release']['forced_acc'] >= .90 and controls['observer_hits']/controls['observer_n'] >= .95
    results = {}
    for name, p in arms.items():
        state, curve = run(p,600)
        path = out / (name+'.npz')
        R.tree_save(path,state)
        row = dict(history=curve, checkpoint_file=path.name, checkpoint_sha256=R.tb.sha256(path))
        row['passed_existing_panel'] = all(curve[-1][s]['acc']>=.90 and curve[-1][s]['cell_min']>=.75 for s in ('train','dev'))
        results[name] = row
    m.save(out/'result.json',dict(starts=starts, arms=results, source_sha256=R.tb.sha256(Path(__file__)),
           design_sha256=R.tb.sha256(HERE/'design.md'), passed_both_50_update_controls=True, original_controls=controls))
    print({k:[r['history'][-1][s]['full_hits'] for s in ('train','dev')] for k,r in results.items()})


if __name__ == '__main__':
    main(Path(sys.argv[1]))
