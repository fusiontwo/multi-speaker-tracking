"""Paired RIR and update-schedule intervention on a small common synthetic corpus."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_fixed_fit import RUN, R, RAM, resources
from phase_pipeline_stream import SEED, room
from phase_pipeline_subset import make_bank, score
from phase_pipeline_train import PLAN
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp

CACHE = RAM / "paired-corpus"
OUT = RUN / "factorial"


def pair(i):
    import pyroomacoustics as pra

    original_id, b = room(i)
    geometry = b["geometry_draw"]
    seed = [SEED, i, geometry] if geometry else [SEED, i]
    a = R.make_room(
        seed,
        used_channels=6,
        materials_for_room=lambda dims, alpha: pra.Material(alpha),
        rt60_target=b["rt60"] if geometry else None,
    )
    for k in ("mics", "srcs", "dims"):
        np.testing.assert_equal(a[k], b[k])
    return original_id, a, b


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    hp, g, _, rest, u = public()
    render = R.make_fns(g, rest, hp, u)["wave"]
    receipt = {}
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as workers:
        for split, nrooms, repeats, base in [("train", 32, 8, 241203), ("dev", 16, 6, 341205)]:
            ids = list(range(base + (3 - base % 6) % 6, base + 6 * nrooms + (3 - base % 6) % 6, 6))
            resources("cpu")
            started = time.monotonic()
            pairs = list(workers.map(pair, ids))
            pool = R.load_pool(
                R.train_pool_files(41, 480) if split == "train" else R.val_pool_files(160)
            )
            noise = R.load_esc({5}) if split == "dev" else None
            arr = {}
            for k, tag in enumerate(("scalar", "calibrated")):
                path = CACHE / f"{split}-{tag}-rir.npz"
                R.write_shard(path, [(i, [a, b][k]) for i, a, b in pairs])
                win = R.Window()
                win.keys = [0]
                win.shards = {0: R.load_shard(path)}
                win.counts = [nrooms * 2]
                items = {}
                ids_flat = np.tile(np.arange(nrooms * 2), repeats)
                np.random.default_rng(base).shuffle(ids_flat)
                for j, indices in enumerate(np.split(ids_flat, len(ids_flat) // 16)):
                    rng = np.random.default_rng([7191, base, j])
                    b = R.assemble(
                        rng,
                        6,
                        16,
                        win,
                        pool,
                        noise if j % 2 else None,
                        label_rir_support=True,
                        fixed_layout=True,
                        entry_ids=indices,
                        provenance=True,
                        source_metadata=True,
                        room_metadata=True,
                    )
                    keys = ("spc", "rir", "keep_s", "dsp", "drir", "keep_d", "snr")
                    parts = dict(
                        wave=np.asarray(render({key: b[key] for key in keys if key in b})),
                        lab=b["lab"],
                        truth=b["truth"],
                        mpe=b["mpe"],
                        room=b["room_id"],
                        crop=b["crop_start"],
                        utterance=b["speech_index"],
                        entry=b["entry_index"],
                        noisy=np.full(16, bool(noise is not None and j % 2)),
                    )
                    for name, x in parts.items():
                        items.setdefault(name, []).append(x)
                arr[tag] = {name: np.concatenate(v) for name, v in items.items()}
                with R.atomic_output(CACHE / f"{split}-{tag}.npz", "wb") as f:
                    np.savez(f, **arr[tag])
            for name in ("lab", "truth", "mpe", "room", "crop", "utterance", "entry", "noisy"):
                np.testing.assert_equal(arr["scalar"][name], arr["calibrated"][name])
            receipt[split] = dict(
                windows=len(ids_flat),
                rooms=ids,
                source_rirs=nrooms * 2,
                pairing_exact=True,
                seconds=time.monotonic() - started,
                wave_sha256={
                    k: hashlib.sha256(v["wave"].tobytes()).hexdigest() for k, v in arr.items()
                },
            )
    R.write_json(OUT / "data.json", receipt)


def measure(logits, lab, t):
    from scipy.special import logsumexp

    active = lab[:, 0] != 37
    r = score([x[active] for x in logits], lab[active], t[active])
    ce = [logsumexp(z, axis=1) - z[np.arange(len(lab)), lab[:, i]] for i, z in enumerate(logits)]
    r.update(
        total_loss=float(np.mean(ce[0] + ce[1] + 0.5 * ce[2])),
        active=int(active.sum()),
        negative=int((~active).sum()),
        false_active=int(((logits[0].argmax(1) != 37) & ~active).sum()),
    )
    return r


def fit(until, summarize=False):
    resources("cpu")
    hp, g, initial, rest, u = ctx = public()
    pred, grad, apply, tx = functions(ctx, "reference")
    features = jax.jit(lambda w: u.get_mag_phase_features(w, hparams=hp))
    empty = jnp.zeros((16, 1))
    sets = {}
    for split in ["train", "dev"]:
        for r in ["scalar", "calibrated"]:
            with np.load(CACHE / f"{split}-{r}.npz") as f:
                x = np.concatenate(
                    [np.asarray(features(z)) for z in np.split(f["wave"], len(f["wave"]) // 16)]
                )
                sets[split, r] = (x, f["mpe"], f["lab"], f["truth"])
    bank, _ = make_bank()
    for name in ["train", "utterance", "array", "new_room"]:
        w, c, y, t = bank[name]
        sets["direct", name] = (
            np.concatenate([np.asarray(features(z)) for z in np.split(w, 4)]),
            R.mpe_batch(c).astype("f4"),
            y,
            t,
        )
    del bank
    histories = {}
    for name, rir, lrtype in [
        ("A", "scalar", "old"),
        ("B", "scalar", "paper"),
        ("C", "calibrated", "old"),
        ("D", "calibrated", "paper"),
    ]:
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        saved = folder / "resume.npz"
        w = initial
        m = tx.init(w)
        step = 0
        if saved.is_file():
            w, m, count = R.tree_load(saved, (w, m, np.int32(0)))
            step = int(count)
        histories[name] = dict(rir=rir, lrtype=lrtype, w=w, m=m, step=step)

    room_counts = {}

    def assess(name, v):
        result = {}
        for key, values in sets.items():
            split, variant = key
            if split == "train" and variant != v["rir"]:
                continue
            x, m, y, t = values
            pieces = [pred(v["w"], x[i : i + 16], m[i : i + 16], empty) for i in range(0, len(x), 16)]
            logits = list(map(np.concatenate, zip(*pieces)))
            result[f"{split}-{variant}"] = measure(logits, y, t)
            if summarize and split == "dev":
                with np.load(CACHE / f"dev-{variant}.npz") as samples:
                    rooms = samples["room"]
                    noisy = samples["noisy"]
                native = logits[0].argmax(1)
                forced = logits[0][:, :37].argmax(1)
                error = np.abs((forced * 10 - 180 - t[:, 0] + 180) % 360 - 180)
                active = y[:, 0] != 37
                counts = []
                for room_id in np.unique(rooms):
                    mask = rooms == room_id
                    counts.append(
                        [
                            int(np.sum(m & mask))
                            for m in (
                                active,
                                active & (error <= 10),
                                active & (error <= 10) & (native != 37),
                                ~active,
                                ~active & (native != 37),
                            )
                        ]
                    )
                room_counts[name, variant] = np.array(counts)
                for subset, use in (("clean", ~noisy), ("mixed", noisy)):
                    result[f"{split}-{variant}-{subset}"] = measure(
                        [z[use] for z in logits], y[use], t[use]
                    )
        folder = OUT / name
        R.write_json(
            folder / ("endpoint.json" if summarize else f"step-{v['step']:05d}.json"),
            dict(
                step=v["step"],
                batch=16,
                rir=v["rir"],
                lrtype=v["lrtype"],
                lr=v.get("lr"),
                panels=result,
            ),
        )

    if summarize:
        steps = {v["step"] for v in histories.values()}
        if steps != {until}:
            raise ValueError(f"Four matched checkpoints required at {until}, found {steps}")
        for name, v in histories.items():
            assess(name, v)
        receipt = {}
        for variant in ("scalar", "calibrated"):
            draws = np.random.default_rng(19851).integers(16, size=(10000, 16))
            for a, b in (("A", "B"), ("C", "D"), ("A", "C"), ("B", "D")):
                left, right = room_counts[a, variant], room_counts[b, variant]
                np.testing.assert_array_equal(left[:, [0, 3]], right[:, [0, 3]])
                for metric, num, denom in (("forced", 1, 0), ("native", 2, 0), ("false_alarm", 4, 3)):
                    diff, count = right[:, num] - left[:, num], left[:, denom]
                    total = count[draws].sum(1)
                    deltas = 100 * diff[draws].sum(1)[total > 0] / total[total > 0]
                    receipt[f"{variant}/{b}-{a}/{metric}"] = dict(
                        denominator=int(count.sum()),
                        before=int(left[:, num].sum()),
                        after=int(right[:, num].sum()),
                        delta_pp=float(100 * diff.sum() / count.sum()),
                        ci95_pp=np.percentile(deltas, [2.5, 97.5]).tolist(),
                    )
        R.write_json(
            OUT / "paired-effects.json",
            dict(step=until, clusters=16, resamples=10000, contrasts=receipt),
        )
        return
    start = min(v["step"] for v in histories.values())
    if start == 0:
        for n, v in histories.items():
            assess(n, v)
    for step in range(start, until):
        if step % 8 == 0:
            resources("cpu")
        epoch, offset = divmod(step, 32)
        rows = np.random.default_rng([94313, epoch]).permutation(512).reshape(32, 16)[offset]
        for name, v in histories.items():
            if v["step"] > step:
                continue
            x, m, y, t = sets["train", v["rir"]]
            loss, h = grad(v["w"], x[rows], m[rows], empty, y[rows], np.float32(1))
            lr = (
                R.lr_at(PLAN, 1, step)
                if v["lrtype"] == "paper"
                else min(1, (step + 1) / 2000) * (1e-5 + 4.5e-5 * (1 + np.cos(np.pi * step / 12288)))
            )
            v["w"], v["m"] = apply(v["w"], v["m"], h, np.float32(lr))
            v["step"] = step + 1
            v["lr"] = float(lr)
            if not np.isfinite(float(loss)):
                raise FloatingPointError(name)
        n = step + 1
        if n in (32, 128, 512, 1024, 2000, until):
            for name, v in histories.items():
                assess(name, v)
                R.tree_save(OUT / name / "resume.npz", (v["w"], v["m"], np.int32(n)))
            print("Factorial checkpoint", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "fit", "summarize"])
    p.add_argument("--until", type=int, default=2304)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare()
    else:
        fit(a.until, a.mode == "summarize")
