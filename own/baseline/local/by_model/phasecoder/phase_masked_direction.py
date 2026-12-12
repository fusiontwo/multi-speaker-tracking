"""Learn a time-frequency speech mask from train-only RIR mixtures and steer GCC-PHAT."""

import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reference import public
from phase_room_continue import R, digest
from phase_scratch import PHYSICAL_SCALE, functions
from phase_spatial_feature import spectrum
from phase_spatial_readout import fuse
from phase_valid_components import ensure_components


def mask_input(power):
    # Level-invariant temporal and spectral contrasts from the observed mixture.
    power = power / jnp.maximum(power.mean((1, 2), keepdims=True), 1e-16)
    logp = jnp.log(jnp.maximum(power, 1e-7))
    n = power.shape[-1]
    bins = jnp.arange(n)
    freq = jnp.broadcast_to(jnp.log1p(bins) / jnp.log(n), power.shape)
    cols = [
        logp,
        freq,
        logp - logp.mean(1, keepdims=True),
        logp - logp.mean(2, keepdims=True),
    ]
    for d in (1, 4):
        for shift in (-d, d):
            cols.append(logp - logp[:, :, jnp.clip(bins + shift, 0, n - 1)])
            time = jnp.clip(jnp.arange(power.shape[1]) + shift, 0, power.shape[1] - 1)
            cols.append(logp - logp[:, time, :])
    # A voiced harmonic series often contains energy at the first subharmonic.
    cols += [logp[:, :, bins // 2], logp[:, :, jnp.minimum(2 * bins, n - 1)]]
    return jnp.clip(jnp.stack(cols, -1), -12, 12)


def ingredients(render, shard, files, folds, seed, batches):
    bank = R.Window()
    bank.keys = [0]
    bank.shards = {0: R.load_shard(shard)}
    bank.counts = [len(bank.shards[0]["room"])]
    speech, noise = R.load_pool(files), R.load_esc(set(folds))
    for i in range(batches):
        b = R.assemble(
            np.random.default_rng([seed, i]),
            3 + i % 6,
            16,
            bank,
            speech,
            noise,
            label_rir_support=True,
            source_metadata=True,
        )
        ensure_components(b, render, speech, noise, seed, i)
        ctx = {k: b[k] for k in ("spc", "rir", "dsp", "drir", "snr")}
        ctx["keep_s"] = np.ones(16, "f4")
        clean = render(dict(ctx, keep_d=np.zeros(16, "f4")))
        mixed = render(dict(ctx, keep_d=np.ones(16, "f4")))
        yield b, clean, mixed


def collect(rooms, output):
    hp, g, _, r, u = public()
    render = R.make_fns(g, r, hp, u)["wave"]

    def power(wave):
        x = u.get_mag_phase_features(wave, hparams=hp)
        return jnp.square(x[..., : wave.shape[-1]]).mean(-1)

    @jax.jit
    def examples(clean, mixed, t, f):
        signal, noise = power(clean), power(mixed - clean)
        target = signal / jnp.maximum(signal + noise, 1e-16)
        ix = jnp.arange(16)[:, None], t, f
        return mask_input(power(mixed))[ix], target[ix]

    xx, yy, shards, entries = [], [], {}, []
    for k, seed in zip((0, 1, 3, 4), (31004, 31006, 31007, 31008), strict=True):
        path = rooms / f"rooms-{k}.npz"
        files = R.train_pool_files(seed, 320)
        group = []
        for i, (_, a, b) in enumerate(
            ingredients(render, path, files, [1, 2, 3, 4], seed, 60)
        ):
            rng = np.random.default_rng([4351, seed, i])
            t = rng.integers(1, 32, size=(16, 64))
            f = rng.integers(1, 128, size=(16, 64))
            x, y = examples(a, b, t, f)
            xx.append(np.asarray(x).reshape(-1, x.shape[-1]))
            yy.append(np.asarray(y).ravel())
            group.append(int(len(y)))
        shards[path.name] = digest(path)
        entries.append(
            dict(seed=seed, files=[f.stem for f in files], mixtures=sum(group))
        )
    np.savez_compressed(output, x=np.concatenate(xx), y=np.concatenate(yy))
    output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                shards=shards,
                training=entries,
                esc_folds=[1, 2, 3, 4],
                bins=len(np.concatenate(yy)),
                sha256=digest(output),
            ),
            indent=2,
        )
        + "\n"
    )


def fit(inputs, output):
    import optax

    with np.load(inputs) as data:
        x, y = data["x"], data["y"]
    rng = np.random.default_rng(6147)
    hidden = 24
    params = tuple(
        jnp.asarray(a, dtype="f4")
        for a in (
            rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], hidden)),
            np.zeros(hidden),
            rng.normal(0, np.sqrt(1 / hidden), (hidden, 1)),
            np.zeros(1),
        )
    )
    optimizer = optax.adam(0.001)
    state = optimizer.init(params)

    @jax.jit
    def update(params, state, x, y):
        def loss(weights):
            w0, b0, w1, b1 = weights
            logits = (jax.nn.relu(x @ w0 + b0) @ w1 + b1)[:, 0]
            return optax.sigmoid_binary_cross_entropy(logits, y).mean()

        value, gr = jax.value_and_grad(loss)(params)
        change, state = optimizer.update(gr, state, params)
        return optax.apply_updates(params, change), state, value

    losses = []
    for _ in range(32):
        order = rng.permutation(len(y)).reshape(-1, 512)
        batch_losses = []
        for indices in order:
            params, state, loss = update(params, state, x[indices], y[indices])
            batch_losses.append(float(loss))
        losses.append(float(np.mean(batch_losses)))
    np.savez(
        output,
        **dict(zip(("w0", "b0", "w1", "b1"), map(np.asarray, params), strict=True)),
    )
    output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                training_sha=digest(inputs),
                weights_sha=digest(output),
                fitted_bins=len(y),
                batch=512,
                updates=len(order) * len(losses),
                loss=losses,
            ),
            indent=2,
        )
        + "\n"
    )


def masked_profile(x, xyz, coefficients):
    mag, phase = jnp.split(x, 2, -1)
    inputs = mask_input((mag * mag).mean(-1))
    w0, b0, w1, b1 = coefficients
    mask = jax.nn.sigmoid((jax.nn.relu(inputs @ w0 + b0) @ w1 + b1)[..., 0])
    spec = mag * jnp.exp(1j * phase)
    left, right = np.triu_indices(xyz.shape[1], 1)
    cross = (mask[..., None] * spec[..., left] * jnp.conj(spec[..., right])).sum(1)
    mass = mask.mean(1)
    cross = cross / jnp.maximum(abs(cross), 1e-15) * mass[:, :, None]
    corr = jnp.fft.irfft(cross.transpose(0, 2, 1), n=1024)
    az, el = np.meshgrid(np.arange(-180, 180, 10), np.arange(-90, 91, 10))
    a, e = np.radians(az.ravel()), np.radians(el.ravel())
    steer = jnp.asarray(
        np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]), dtype="f4"
    )
    lag = jnp.rint((xyz[:, right] - xyz[:, left]) @ steer * (4 * R.FS / 343)).astype(
        "i4"
    )
    peak = (
        jnp.take_along_axis(corr, lag % 1024, axis=2)
        .mean(1)
        .reshape(-1, len(el), 36)
        .max(1)
    )
    return (peak - peak.mean(1, keepdims=True)) / jnp.maximum(
        peak.std(1, keepdims=True), 0.003
    )


def inference(model, hp, mask_file):
    """Predict azimuth probabilities on 250 ms waveforms with one known array."""
    _, _, _, utils = R.import_official()
    with np.load(mask_file) as z:
        coeff = tuple(z[k] for k in ("w0", "b0", "w1", "b1"))

    @jax.jit
    def predict_batch(wave, coords, mpe):
        x = utils.get_mag_phase_features(wave, hparams=hp)
        hidden = model(x, mpe, train=False)[-1]
        native = model.dense_azimuth(hidden)
        return jax.nn.softmax(
            fuse(native, masked_profile(x, coords, coeff), PHYSICAL_SCALE)
        )

    def predict(waves, xyz):
        coords = np.broadcast_to(xyz, (32, *xyz.shape)).astype("f4")
        mpe = R.mpe_batch(np.broadcast_to(xyz, (32, *xyz.shape))).astype("f4")
        out = []
        for start in range(0, len(waves), 32):
            wave = waves[start : start + 32]
            padded = np.pad(wave, ((0, 32 - len(wave)), (0, 0), (0, 0)))
            out.append(np.asarray(predict_batch(padded, coords, mpe))[: len(wave)])
        return np.concatenate(out)

    return predict


def evaluate(checkpoint, mask_file, shard, seed, output):
    hp, g, init, r, u = ctx = public()
    render = R.make_fns(g, r, hp, u)["wave"]
    model = R.tree_load(checkpoint, init)
    native = functions(ctx, "reference")[0]
    with np.load(mask_file) as z:
        coeff = tuple(z[k] for k in ("w0", "b0", "w1", "b1"))

    @jax.jit
    def heads(wave, xyz, mpe):
        x = u.get_mag_phase_features(wave, hparams=hp)
        pred = native(model, x, mpe, jnp.zeros((16, 1), "f4"))[0]
        return jnp.stack(
            [
                pred,
                fuse(pred, spectrum(x, xyz), PHYSICAL_SCALE),
                fuse(pred, masked_profile(x, xyz, coeff), PHYSICAL_SCALE),
            ]
        )

    allfiles = R.libri_files("test-clean")
    select = np.random.default_rng(seed).choice(len(allfiles), 160, replace=False)
    files = [allfiles[i] for i in select]
    archive = {k: [] for k in ("clean", "mixed", "truth", "snr")}
    for b, clean, mixed in ingredients(render, shard, files, [5], seed, 24):
        _, t = R.source_targets(b["source_xyz"])
        for kind, wave in (("clean", clean), ("mixed", mixed)):
            az = heads(wave, b["mics"].astype("f4"), b["mpe"])
            archive[kind].append(np.asarray(az[:, :, :37].argmax(2)))
        archive["truth"].append(t[:, 0])
        archive["snr"].append(b["snr"])
    truth = np.concatenate(archive["truth"])
    archive = {
        k: np.concatenate(v, axis=1 if k in ("clean", "mixed") else 0)
        for k, v in archive.items()
    }
    result = {}
    for k in ("clean", "mixed"):
        result[k] = {}
        for name, az in zip(
            ("native", "broadband", "estimated_mask"), archive[k], strict=True
        ):
            err = np.abs((R.grids()[0][az] - truth + 180) % 360 - 180)
            result[k][name] = dict(
                n=len(err), direction_hits=int((err <= 10).sum()), mae=float(err.mean())
            )
    np.savez_compressed(output.with_suffix(".npz"), **archive)
    output.write_text(
        json.dumps(
            dict(
                checkpoint=digest(checkpoint),
                mask=digest(mask_file),
                room_bank=digest(shard),
                seed=seed,
                esc_folds=[5],
                test_files=[p.stem for p in files],
                conditions=result,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, args in [
        ("collect", ("rooms", "output")),
        ("fit", ("inputs", "output")),
        ("evaluate", ("checkpoint", "mask_file", "shard", "seed", "output")),
    ]:
        c = sub.add_parser(name)
        for k in args:
            c.add_argument(k, type=int if k == "seed" else Path)
    a = vars(p.parse_args())
    op = a.pop("command")
    {"fit": fit, "collect": collect, "evaluate": evaluate}[op](**a)
