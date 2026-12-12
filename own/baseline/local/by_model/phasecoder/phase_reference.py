"""Verify the actual release forward and all Small parameter derivatives independently."""

import dataclasses
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_recovery_panels import R, BASE

OUT = BASE / "audit/phase-reference-20261211"
WEIGHTS = BASE / "local/by_model/phasecoder/training_runs/reference-20261211"


def save(name, data):
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / name
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def public(seed=712):
    _, h, mod, u = R.import_official()
    hp = dataclasses.replace(
        h.HParams(),
        transformer_embed_dim=256,
        transformer_num_heads=2,
        transformer_ff_dim=256,
        transformer_num_blocks=2,
    )
    model = mod.PhasecoderModel(nnx.Rngs(params=seed), hp)
    return hp, *nnx.split(model, nnx.Param, ...), u


def inspect_forward(model, x, geo, mode):
    observed = {}
    modules = {
        id(getattr(model, k)): k
        for k in (
            "proj_layer",
            "sin_embedding_layer_frames",
            "sin_embeddings",
            "dense_1",
            "dense_2",
            "dense_azimuth",
            "dense_dist",
            "dense_elevation",
        )
    }
    classes = {
        type(getattr(model, k)) for k in ("proj_layer", "sin_embedding_layer_frames", "sin_embeddings")
    }
    for i, b in enumerate(model.transformer_block_list):
        for k, v in [
            ("block", b),
            ("attention", b.attention),
            ("ln1", b.layer_norm_1),
            ("ln2", b.layer_norm_2),
            ("ff1", b.dense_1),
            ("ff2", b.dense_2),
        ] + [(k, getattr(b.attention, k)) for k in ("query", "key", "value", "out")]:
            modules[id(v)] = f"block{i}_{k}"
            classes.add(type(v))

    def wrap(orig):
        def call(obj, *args, **kwargs):
            result = orig(obj, *args, **kwargs)
            key = modules.get(id(obj))
            if key:
                observed[key] = np.asarray(result)
                if key in ("proj_layer", "sin_embedding_layer_frames", "sin_embeddings"):
                    observed[key + "_input"] = np.asarray(args[0])
            return result

        return call

    with ExitStack() as hooks:
        for c in classes:
            hooks.enter_context(patch.object(c, "__call__", wrap(c.__call__)))
        if mode == "public":
            out = model(x, geo, train=False)
        else:
            *heads, h = R.forward_logits(model, x, geo, layout=mode)
            out = [*map(jax.nn.softmax, heads), h]
    for i, v in enumerate(out):
        observed[f"return{i}"] = np.asarray(v)
    return observed


def indices(hp, g, p, r):
    rows = []
    for c in (3, 4, 5, 7, 8):
        f = hp.num_frames
        mic = np.arange(c)
        for perm in (mic, np.roll(mic, 1)):
            tag = np.broadcast_to(
                (100 * np.arange(f)[:, None] + perm)[None, :, None, :], (1, f, 129, c)
            ).astype("f4")
            x = np.concatenate([tag, tag], -1)
            geo = np.broadcast_to(perm[None, :, None], (1, c, 256)).astype("f4")
            for mode in ("public", "repeat", "tile"):
                model = nnx.merge(g, p, r)
                # Mark the actual frame and sequence lookup tables with their row IDs.
                for layer in (model.sin_embedding_layer_frames, model.sin_embeddings):
                    v = layer.pe[...]
                    layer.pe[...] = jnp.broadcast_to(jnp.arange(v.shape[1])[None, :, None], v.shape)
                o = inspect_forward(model, x, geo, mode)
                code = o["proj_layer_input"][0, :, 0].astype(int)
                before = o["sin_embedding_layer_frames_input"]
                frame = o["sin_embedding_layer_frames"]
                binding = np.rint(before[0, 1:, 0] - o["proj_layer"][0, :, 0]).astype(int)
                fr = np.rint(frame[0, 1:, 0] - before[0, 1:, 0]).astype(int)
                seq = np.rint(o["sin_embeddings"][0, 1:, 0] - frame[0, 1:, 0]).astype(int)
                np.testing.assert_array_equal(fr, 1 + code // 100)
                np.testing.assert_array_equal(seq, 1 + np.arange(f * c))
                if mode == "tile":
                    np.testing.assert_array_equal(binding, code % 100)
                else:
                    np.testing.assert_array_equal(binding, np.repeat(perm, f))
                rows.extend(
                    [
                        [
                            mode,
                            c,
                            bool(perm[0]),
                            int(i),
                            int(t // 100),
                            int(t % 100),
                            int(b),
                            int(a),
                            int(s),
                        ]
                        for i, (t, b, a, s) in enumerate(zip(code, binding, fr, seq))
                    ]
                )
    save(
        "indices.json",
        dict(
            columns=[
                "path",
                "channels",
                "permuted",
                "patch",
                "frame",
                "physical_mic",
                "geometry_mic",
                "frame_pe",
                "sequence_pe",
            ],
            rows=rows,
        ),
    )


def run():
    hp, g, p, r, u = public()
    lh, lg, lp, lr, lu = R.build(R.SMALL, seed=712)
    pcm = np.random.default_rng(440).integers(-24000, 24000, (4, 4000, 4), dtype="i2")
    pcm[-1] = 0
    wave = pcm.astype("f4") / 32768
    xyz = np.random.default_rng(743).normal(size=(4, 4, 3)) * 0.042
    _, _, mod, _ = R.import_official()
    geo = np.stack([mod.arbitrary_mic_geometry_embeddings(q, embedding_dim=256) for q in xyz]).astype(
        "f4"
    )
    localgeo = R.mpe_batch(xyz).astype("f4")
    x = np.asarray(u.get_mag_phase_features(wave, hparams=hp))
    localx = np.asarray(lu.get_mag_phase_features(wave, hparams=lh))
    _, _, s = signal.stft(wave.transpose(0, 2, 1), fs=1, nperseg=256, noverlap=128)
    s = s.swapaxes(1, 3)
    mag, phase = np.split(x, 2, -1)
    nz = abs(s) > 1e-6
    scipy_check = dict(
        magnitude=float(abs(abs(s) - mag).max()),
        wrapped_phase=float(abs(np.angle(np.exp(1j * (np.angle(s) - phase))))[nz].max()),
    )
    labels = jnp.array([[0, 8, 0], [36, 16, 11], [19, 2, 4], [37, 17, 12]])

    def compare(a, b):
        a, b = np.asarray(a), np.asarray(b)
        np.testing.assert_allclose(a, b, rtol=4e-4, atol=5e-5)
        return dict(shape=list(a.shape), max_abs=float(abs(a - b).max()))

    report = dict(
        parameters=sum(v.size for v in jax.tree.leaves(p)),
        pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
        scipy_stft=scipy_check,
        geometry=compare(geo, localgeo),
        stft=compare(x, localx),
        paths={},
    )
    for name, lx, lgeo in [("injected", x, geo), ("raw", localx, localgeo)]:
        a = inspect_forward(nnx.merge(g, p, r), x, geo, "public")
        b = inspect_forward(nnx.merge(lg, lp, lr), lx, lgeo, "repeat")
        assert a.keys() == b.keys()
        report["paths"][name] = {k: compare(v, b[k]) for k, v in a.items()}
    native = R.make_fns(lg, lr, lh, lu)

    def objective(w):
        prob = nnx.merge(g, w, r)(x, geo, train=False)[:3]
        return sum(
            scale * (-jnp.sum(jax.nn.one_hot(labels[:, col], z.shape[-1]) * jnp.log(z), axis=1)).mean()
            for z, col, scale in zip(prob, (0, 2, 1), (1, 0.5, 1))
        )

    va, ga = jax.value_and_grad(objective)(p)
    vb, gb = jax.value_and_grad(lambda w: native["losses_x"](w, localx, localgeo, labels)[0])(lp)
    tx = optax.adamw(1e-4, **R.CFG["adamw"])
    da, ma = tx.update(ga, tx.init(p), p)
    db, mb = tx.update(gb, tx.init(lp), lp)

    def paired(a, b):
        return {
            jax.tree_util.keystr(k): compare(v, w)
            for (k, v), w in zip(jax.tree_util.tree_leaves_with_path(a), jax.tree.leaves(b), strict=True)
        }

    report.update(
        init=paired(p, lp),
        loss=[float(va), float(vb)],
        gradient=paired(ga, gb),
        adam_update=paired(da, db),
        adam_state=paired(ma, mb),
    )
    # Adam's first update can magnify near-zero FP32 differences, particularly key bias.
    adam_delta = np.concatenate(
        [
            np.ravel(np.asarray(a - b))
            for a, b in zip(jax.tree.leaves(da), jax.tree.leaves(db), strict=True)
        ]
    )
    adam_vector = np.concatenate([np.ravel(np.asarray(a)) for a in jax.tree.leaves(da)])
    worst = max(report["adam_update"], key=lambda k: report["adam_update"][k]["max_abs"])
    paths = {jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_leaves_with_path(da)}
    others = {jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_leaves_with_path(db)}
    loc = np.unravel_index(np.argmax(abs(paths[worst] - others[worst])), paths[worst].shape)
    vals = [
        next(
            np.asarray(v)[loc]
            for k, v in jax.tree_util.tree_leaves_with_path(tree)
            if jax.tree_util.keystr(k) == worst
        )
        for tree in (ga, gb)
    ]
    report["adam_precision"] = dict(
        worst_leaf=worst,
        underlying_gradients=list(map(float, vals)),
        max_abs=float(abs(adam_delta).max()),
        relative_l2=float(np.linalg.norm(adam_delta) / np.linalg.norm(adam_vector)),
        percentiles_abs=np.percentile(abs(adam_delta), [50, 99, 99.9, 99.99]).tolist(),
        coordinates_gt_1e_6=int((abs(adam_delta) > 1e-6).sum()),
    )
    report["wrong_double_softmax_loss"] = float(
        sum(
            scale
            * optax.softmax_cross_entropy_with_integer_labels(
                a["return" + str(i)], labels[:, col]
            ).mean()
            for i, (col, scale) in enumerate(zip((0, 2, 1), (1, 0.5, 1)))
        )
    )
    report["public_files"] = {
        k: hashlib.sha256((Path(mod.__file__).parent / k).read_bytes()).hexdigest()
        for k in ("phasecoder_model.py", "model_transformer.py", "model_hparams.py", "utils.py")
    }
    indices(hp, g, p, r)
    save("reference.json", report)


if __name__ == "__main__":
    run()
