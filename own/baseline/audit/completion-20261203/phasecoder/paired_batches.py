"""Isolate the effect of keeping the same source on both sides of a direction pair."""
from collections import Counter
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import minimal as m
from minimal import R, src, np, jax, nnx, optax


def schedules(seed, count):
    rng = np.random.default_rng(seed)
    arms = {"unpaired": [], "paired": []}
    for _ in range(count // 4):
        chunks = rng.permutation(16).reshape(4, 4)
        for index in range(4):
            left = chunks[index]
            for arm in arms:
                right = chunks[index if arm == "paired" else (index + 2) % 4]
                assert len(set(left) & set(right)) == (4 if arm == "paired" else 0)
                arms[arm].append(np.stack([left, 16 + right], axis=1).ravel())
    assert len(arms["paired"]) == len(arms["unpaired"]) == count
    assert Counter(np.ravel(arms["paired"])) == Counter(np.ravel(arms["unpaired"]))
    return arms


def main():
    assert R.MIC_LAYOUT == "repeat" and jax.default_backend() == "cpu"
    out = HERE / "paired-batches"
    out.mkdir(exist_ok=True)
    hp, graph, initial, rest, utils = R.build(R.SMALL, seed=0)
    renderer = src.renderer()
    train, _ = m.speech(R.train_pool_files(9, 900), 16)
    dev, _ = m.speech(R.val_pool_files(600), 12)
    independent, roster = m.speech(sorted((R.LIBRI / "test-clean").rglob("*.flac")), 16)
    m.save(out / "roster.json", roster)
    def corpus(dry):
        return m.corpus(dry, m.rings([0]), m.TWO, renderer, hp, utils)
    datasets = {key: corpus(dry) for key, dry in (("train",train), ("dev",dev), ("held",independent))}
    train = datasets["train"]
    assert np.array_equal(train["truth"], np.repeat(m.TWO, 16))
    schedules_by_arm = schedules(908, m.STEPS)
    sched = optax.join_schedules([optax.linear_schedule(0.,1e-4,200),optax.constant_schedule(1e-4)],[200])
    tx = optax.adamw(sched, **R.CFG["adamw"])
    @jax.jit
    def pred(p, f, geometry):
        return R.forward_logits(nnx.merge(graph,p,rest), f, geometry)[0]
    def objective(p, f, geometry, labels):
        az, dist, el, _ = R.forward_logits(nnx.merge(graph,p,rest),f,geometry)
        return sum(w*optax.softmax_cross_entropy_with_integer_labels(l,labels[:,i]).mean()
                   for i,(l,w) in enumerate(((az,1.),(el,1.),(dist,.5))))
    @jax.jit
    def update(p, state, f, g, labels):
        grad = jax.grad(objective)(p,f,g,labels)
        delta,state = tx.update(grad,state,p)
        return optax.apply_updates(p,delta),state
    def evaluate(p,data,features=None):
        f = data["f"] if features is None else features
        logits = [np.asarray(pred(p, f[i:i+8], data["m"][i:i+8])) for i in range(0,len(f),8)]
        return m.score(np.concatenate(logits), data)
    loader, cfg, _, _ = R.import_official()
    model = loader.load_model(checkpoint_path=R.tb.CKPT,hparams=cfg.HParams())
    held = datasets["held"]
    control = m.controls(held, model, hp)
    m.save(out/"controls.json",control)
    del model
    mono = np.tile(np.repeat(held["w"][:16].mean(axis=2,keepdims=True),4,axis=2),(2,1,1))
    mono_features = utils.get_mag_phase_features(mono,hparams=hp)
    for arm, sequence in schedules_by_arm.items():
        p = initial
        state = tx.init(p)
        for indices in sequence:
            p,state = update(p,state,train["f"][indices],train["m"][indices],train["lab"][indices])
        scores = {key:evaluate(p,ds) for key,ds in datasets.items()}
        scores["mono"] = evaluate(p,held,mono_features)
        assert scores["mono"]["full_hits"] <= 16
        scores["passed"] = all(scores[key]["acc"] >= .9 and scores[key]["cell_min"] >= .75 for key in datasets)
        scores["passed"] &= control["release"]["forced_acc"] >= .9 and control["observer_hits"] / control["observer_n"] >= .95
        path = out/(arm+".npz")
        R.tree_save(path,p)
        scores["checkpoint_sha256"] = R.tb.sha256(path)
        m.save(out/(arm+".json"),scores)


if __name__ == "__main__":
    main()
