"""Replay the two ancestral training intervals without modifying any retained checkpoint."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
import jax
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R
import phase_small_continue as original
import phase_replay as replay


def panels(ctx):
    data, _ = P.collect(ctx, 64)
    root = replay.evaluation.RSL_TEST_META.parent
    manifest = {
        Path(r["member"]).name: r
        for r in json.loads((replay.ARCHIVE / "rsl/rsl-dev.json").read_bytes())["recordings"]
    }
    geo = np.array(json.loads((replay.ARCHIVE / "rsl/array-geometry.json").read_bytes())["meters"])
    ws = []
    ts = []
    for p in sorted(root.glob("*cm/*/*.wav")):
        row = manifest.get(p.name)
        if row is None:
            continue
        assert P.sha(p) == row["raw_sha256"]
        sr, pcm = wavfile.read(p)
        assert sr == 48000
        idx = [0, 1, 2, 3] if pcm.shape[1] == 4 else [1, 2, 3, 4]
        wave = resample_poly(pcm[:, idx].astype("f4") / 32768, 1, 3, axis=0)
        n = row["frames"]
        ws.append(wave[(n // 2) * 4000 : (n // 2 + 1) * 4000])
        ts.append(row["azimuth_deg"])
    assert len(ws) >= 100
    data["rsl_dev_fixed_centres"] = (
        np.stack(ws),
        np.tile(geo[None], (len(ws), 1, 1)),
        None,
        np.array(ts),
    )
    return {k: data[k] for k in ("new_room4", "known_yaw", "new_array", "rsl_dev_fixed_centres")}


def make_observer(ctx, data, output):
    hp, g, p, rest, u = ctx
    fn = P.record_function(g, rest, hp, u)
    obs = []

    def measure(n, weights):
        result = {}
        for k, (wave, xyz, _, truth) in data.items():
            logits = P.get_logits(fn, weights, wave, xyz)
            r = P.score(logits, truth)
            hist = np.array(r["hist_forced"])
            active = np.isfinite(truth)
            rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
            moved = P.get_logits(fn, weights, wave, xyz @ rot)[:, :37].argmax(1)
            delta = 10 * (moved - logits[:, :37].argmax(1))
            result[k] = dict(
                coverage=r["coverage"],
                accuracy=r["all_acc10"],
                force_accuracy=r["direction_acc10"],
                mae=r["mae"],
                p_none=r["none_active"],
                mode=int(hist.argmax()),
                mode_share=float(hist.max() / hist.sum()),
                minus20_share=float(hist[16] / hist.sum()),
                rotate90_acc=100 * float((np.abs((delta[active] - 90 + 180) % 360 - 180) <= 10).mean()),
            )
        obs.append(dict(step=n, panels=result))
        P.dump(output, dict(rows=obs))

    return measure


def early():
    sys.path.insert(0, str(P.BASE / "audit/sprint-20261208"))
    import phase_fixed_clips as old
    import optax

    scope, template = old.p.native.setup()
    ctx = R.build(R.SMALL)
    data = panels(ctx)
    measure = make_observer(ctx, data, "timeline-early.json")
    state = R.tree_load(P.PARENT, template)
    measure(98656, state[0])
    f = R.make_fns(scope["gd"], scope["rest"], scope["hp"], scope["ut"])

    @jax.jit
    def step(state, x, mpe, y):
        def loss(p):
            return f["losses_x"](p, x, mpe, y)[0]

        value, grad = jax.value_and_grad(loss)(state[0])
        delta, mom = scope["tx"].update(grad, state[1], state[0])
        return (optax.apply_updates(state[0], delta), mom), value

    win = R.Window()
    win.set([371, 372, 373, 374], wait=False)
    voices = R.load_pool(R.train_pool_files(0, 96), threads=1)
    crops = {c: old.corpus(c, old.PANELS["train"] + c, win, voices, f["features"]) for c in (4, 7)}
    shuffle = np.random.default_rng(171629)
    turn = np.random.default_rng(137841)
    epochs = json.loads((P.BASE / "audit/sprint-20261208/phase-fixed-clips.json").read_bytes())
    hashes = {}
    for c, panel in crops.items():
        key = f"train_{c}"
        with np.load(P.BASE / "audit/sprint-20261208/phase-fixed-clips-predictions.npz") as saved:
            np.testing.assert_allclose(panel["truth"], saved[key + "__truth"], equal_nan=True)
        hashes[key] = dict(
            original_features=epochs["features_sha256"][key],
            replay_features=hashlib.sha256(panel["features"].tobytes()).hexdigest(),
        )
    first_updates = {}
    for epoch in range(16):
        order = {c: shuffle.permutation(256).reshape(-1, 16) for c in (4, 7)}
        for i in range(16):
            for col, c in enumerate((4, 7)):
                n = epoch * 32 + i * 2 + col + 1
                ids = order[c][i]
                panel = crops[c]
                m, y = old.rotated(panel, ids, turn) if epoch else (panel["mpe"][ids], panel["lab"][ids])
                x = panel["features"][ids]
                if n <= 2:

                    def objective(p):
                        return f["losses_x"](p, x, m, y)

                    (value, aux), grad = jax.value_and_grad(objective, has_aux=True)(state[0])
                    first_updates[str(n)] = dict(
                        indices=ids.tolist(),
                        geometry=panel["mics"][ids].tolist(),
                        classes=y.tolist(),
                        loss=float(value),
                        mean_head_ce=[float(v.mean()) for v in aux[:3]],
                        azimuth_logits=np.asarray(aux[3]).tolist(),
                        gradient_norm=float(optax.global_norm(grad)),
                        azimuth_kernel_gradient_norm=float(
                            optax.global_norm(grad["dense_azimuth"]["kernel"])
                        ),
                        stft_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                    )
                    P.dump("early-batches.json", first_updates)
                state, _ = step(state, x, m, y)
                if n in (32, 128, 512):
                    hashes[str(n)] = dict(
                        replayed=R.params_digest(state),
                        original=epochs["optimizer_milestones"][str(n)]["redrawn"],
                    )
                if n <= 16 or n % 16 == 0:
                    measure(98656 + n, state[0])
    expected = R.tree_load(P.REDRAWN, template)
    a, b = state[0], expected[0]
    pred = old.predictor(scope["gd"], scope["rest"])
    deltas = {
        k: int(np.count_nonzero(old.evaluate(pred, a, v) != old.evaluate(pred, b, v)))
        for k, v in crops.items()
    }
    P.dump(
        "early-validation.json",
        dict(
            milestones=hashes,
            training_decision_differences=deltas,
            max_parameter_difference=float(
                max(
                    jax.tree.leaves(
                        jax.tree.map(lambda x, y: np.abs(np.asarray(x) - np.asarray(y)).max(), a, b)
                    )
                )
            ),
        ),
    )


def late(directory):
    if (directory / "training.json").exists():
        raise ValueError("Use an empty output directory to capture the complete replay timeline.")
    ctx = R.build(R.SMALL)
    data = panels(ctx)
    measure = make_observer(ctx, data, "timeline-late.json")
    init = P.load_params(P.REDRAWN, ctx[2])
    measure(99168, init)

    def observe(n, params):
        if n <= 16 or n < 256 and n % 16 == 0 or n % 128 == 0 or n >= 8192 and n % 16 == 0 or n == 8559:
            measure(99168 + n, params)

    original.train(directory, observe)
    new = P.load_params(directory / "small-107727.npz", ctx[2])
    target = P.load_params(P.FINAL, ctx[2])
    leaves = jax.tree.leaves(
        jax.tree.map(lambda a, b: np.max(np.abs(np.asarray(a) - np.asarray(b))), new, target)
    )
    P.dump(
        "replay-validation.json",
        dict(
            replayed_steps=8559,
            retained=P.sha(P.FINAL),
            replayed=P.sha(directory / "small-107727.npz"),
            max_abs_leaf_difference=float(max(leaves)),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("early", "late"))
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    if args.part == "early":
        early()
    elif args.directory is None:
        parser.error("late requires a fresh replay directory")
    else:
        late(args.directory)
