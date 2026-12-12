"""Measure the existing clean calibration population and explicitly test four source-dropout cases."""

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_data import FS, OUT, P, R, convolution, save, teacher, wave_stats


def main():
    import jax.numpy as jnp

    gates = P.gates
    held = R.load_pool(R.val_pool_files(160))
    count = 128
    xyz = gates._gate3d_microphones(
        None, count, 4, geometry_rng=np.random.default_rng(43619), continuous=True
    )
    dry, dist, _, lab, az = gates._gate3d_source_scene(
        np.random.default_rng(891), xyz, held, R.grids(), label_empty_context=True
    )
    f = jnp.fft.rfftfreq(R.NFFT, 1 / R.FS)
    h = jnp.exp(-2j * jnp.pi * f[None, None, :] * dist[:, :, None] / 343) / dist[:, :, None]
    w = np.asarray(
        jnp.fft.irfft(jnp.fft.rfft(dry, n=R.NFFT)[:, None, :] * h, n=R.NFFT)[
            :, :, R.LH - 1 : R.LH - 1 + 4000
        ].transpose(0, 2, 1)
    ).copy()
    w[::13] = 0
    az[::13] = np.nan
    predict = teacher()
    rows = []
    for i in range(0, count, 16):
        c = xyz[i : i + 16]
        a, z = map(np.asarray, predict(w[i : i + 16], c.astype("f4"), R.mpe_batch(c).astype("f4")))
        for j in range(16):
            y = az[i + j]
            rows.append(
                dict(
                    az=float(y) if np.isfinite(y) else None,
                    public_deg=int(a[j, :37].argmax()) * 10 - 180,
                    native=int(a[j].argmax()),
                    physics_deg=int(z[j].argmax()) * 10 - 180,
                    **wave_stats(w[i + j], c[j]),
                )
            )
    save("known-yaw.json", rows)
    original = [
        x
        for x in json.loads((OUT / "physical.json").read_bytes())
        if x["kind"] == "mixture" and x["batch"] == 0
    ]
    patterns = {}
    with np.load(OUT / "physical/batch-00.npz") as raw:
        for ks, kd in [(1, 0), (0, 1), (0, 0), (1, 1)]:
            waves = []
            targets = []
            coords = []
            for x in original:
                j = x["row"]
                ws = convolution(raw[f"{j}_speech"], raw[f"{j}_rir"])
                wd = convolution(raw[f"{j}_noise"], raw[f"{j}_noise_rir"]) * x["distractor_gain"]
                waves.append(ks * ws + kd * wd)
                coords.append(x["xyz"])
                targets.append(x["target"] if ks else [37, 17, 12])
            w = np.array(waves)
            c = np.array(coords)
            azout, _ = map(np.asarray, predict(w, c.astype("f4"), R.mpe_batch(c).astype("f4")))
            patterns[f"speech{ks}_noise{kd}"] = dict(
                source_target=targets,
                native_emits=int((azout.argmax(1) != 37).sum()),
                nonzero=int(np.any(w != 0, axis=(1, 2)).sum()),
                n=len(w),
            )
            if not (ks or kd):
                assert np.all(w == 0)
    save("source-intervention.json", patterns)


def material_transfer():
    import soundfile as sf
    from phase_pipeline_stream import SEED, room
    from phase_pipeline_data import azimuth

    receipts = json.loads((OUT / "held-materials.json").read_bytes())
    pool = R.val_pool_files(160)
    rng = np.random.default_rng(267880)
    pc = teacher()
    result = []
    for row in receipts:
        i = row["id"]
        c = 3 + i % 6
        baseline = R.make_room([SEED, i])
        adjusted = room(i)[1]
        assert row["geometry"] == 0
        np.testing.assert_equal(baseline["srcs"], adjusted["srcs"])
        x = baseline["mics"][:c]
        center = x.mean(0)
        coords = np.broadcast_to(x - center, (8, c, 3)).astype("f4")
        geo = R.mpe_batch(coords).astype("f4")
        samples = []
        while len(samples) < 8:
            path = pool[rng.integers(len(pool))]
            s, sr = sf.read(path, dtype="float32")
            if len(s) < R.FRAME or sr != FS:
                continue
            off = int(rng.integers(len(s) - R.FRAME + 1))
            dry = np.zeros(R.CTX, "f4")
            part = s[max(0, off - R.LH + 1) : off + R.FRAME]
            dry[-len(part) :] = part
            if np.max(abs(part[-R.FRAME :])) > 0:
                samples.append((path.stem, off, dry))
        for tag, scene in [("scalar", baseline), ("calibrated", adjusted)]:
            ws = np.stack(
                [convolution(dry, scene["rirs"][j % 2][:c]) for j, (_, _, dry) in enumerate(samples)]
            )
            a, z = map(np.asarray, pc(ws, coords, geo))
            for j, (name, start, _) in enumerate(samples):
                result.append(
                    dict(
                        room=i,
                        source=j % 2,
                        utterance=name,
                        crop=start,
                        variant=tag,
                        az=float(azimuth(scene["srcs"][j % 2] - center)),
                        public_deg=int(a[j, :37].argmax()) * 10 - 180,
                        physics_deg=int(z[j].argmax()) * 10 - 180,
                        public_native=int(a[j].argmax()),
                        rms=float(np.sqrt(np.mean(ws[j] ** 2))),
                    )
                )
    save("material-transfer.json", result)
    deltas = []
    rng = np.random.default_rng(9832)
    for row in receipts:
        group = [x for x in result if x["room"] == row["id"]]
        diff = []
        for k in ("physics_deg", "public_deg"):
            counts = [
                sum(abs((x[k] - x["az"] + 180) % 360 - 180) <= 10 for x in group if x["variant"] == v)
                for v in ["scalar", "calibrated"]
            ]
            diff.append(counts[1] - counts[0])
        deltas.append(diff)
    deltas = np.array(deltas)
    draws = deltas[rng.integers(12, size=(10000, 12))].sum(1) * 100 / 96
    save(
        "material-transfer-paired.json",
        dict(
            order=["physics", "public"],
            rooms=12,
            delta_pp=(100 * deltas.sum(0) / 96).tolist(),
            room_ci95_pp=np.percentile(draws, [2.5, 97.5], axis=0).T.tolist(),
        ),
    )


def consumed():
    """Replay unmodified 64-example clean draws, then score a fixed 16 rows per archived update."""
    from phase_pipeline_data import azimuth, circular, wave_stats

    train, _ = P.windows()
    hp, g, _, rest, u = R.build(R.SMALL)
    render = R.make_fns(g, rest, hp, u)["wave"]
    predict = teacher()
    folder = OUT / "consumed"
    folder.mkdir(exist_ok=True)
    rows = []
    hashes = {}
    import hashlib

    for start, c in zip((0, 3072, 6144, 9216, 12240), range(4, 9), strict=True):
        for step in range(start, 12288):
            rng = np.random.default_rng([84751, 0, step, 0])
            if int(rng.integers(3, 9)) == c:
                break
        else:
            raise RuntimeError("Historical channel configuration absent")
        files = R.train_pool_files(40 + step // 512, 640)
        pool = R.load_pool(files)
        assert len(pool) == len(files)
        b = R.assemble(
            rng,
            c,
            64,
            train,
            pool,
            label_rir_support=True,
            provenance=True,
            source_metadata=True,
            room_metadata=True,
        )
        other = np.random.default_rng([84751, 0, step, 0])
        assert int(other.integers(3, 9)) == c
        legacy = R.assemble(other, c, 64, train, pool, label_rir_support=True)
        for k, v in legacy.items():
            np.testing.assert_equal(v, b[k])
        full = np.asarray(render(R.to_device(legacy)))
        ids = np.arange(3, 64, 4)
        coords = b["mics"][ids]
        waves = full[ids]
        rel, spatial = map(np.asarray, predict(waves, coords.astype("f4"), b["mpe"][ids]))
        stored = {}
        for ix, j in enumerate(ids):
            shard = train.shards[b["shard_index"][j]]
            entry = b["entry_index"][j]
            L = shard["length"][entry]
            h = b["rir"][j, :, :L]
            dry = b["spc"][j]
            w = waves[ix]
            independent = convolution(dry, h) * b["keep_s"][j]
            raw = shard["mics"][entry, b["channel_indices"][j]]
            src = shard["src"][entry]
            d = np.linalg.norm(raw - src, axis=1)
            np.testing.assert_allclose(
                d, np.linalg.norm(coords[ix] - b["source_xyz"][j], axis=1), atol=1e-10
            )
            a = b["source_xyz"][j] - coords[ix].mean(0)
            angles = [
                float(azimuth(a)),
                float(np.degrees(np.arctan2(a[2], np.linalg.norm(a[:2])))),
                float(np.linalg.norm(a)),
            ]
            labels = [int(abs(grid - v).argmin()) for grid, v in zip(R.grids(), angles)]
            np.testing.assert_equal(b["lab"][j], labels if b["keep_s"][j] else [37, 17, 12])
            l, r = np.triu_indices(c, 1)
            rows.append(
                dict(
                    step=step,
                    row=int(j),
                    channels=c,
                    room_id=int(b["room_id"][j]),
                    entry=int(entry),
                    shard=int(b["shard_index"][j]),
                    file=files[b["speech_index"][j]].stem,
                    crop=int(b["crop_start"][j]),
                    channel_indices=b["channel_indices"][j].tolist(),
                    raw_mics=raw.tolist(),
                    raw_source=src.tolist(),
                    coords=coords[ix].tolist(),
                    source=b["source_xyz"][j].tolist(),
                    signed_tdoa_samples=((d[r] - d[l]) * FS / 343).tolist(),
                    active=bool(b["keep_s"][j]),
                    truth=angles,
                    target=b["lab"][j].tolist(),
                    physics_deg=int(spatial[ix].argmax()) * 10 - 180,
                    public_deg=int(rel[ix, :37].argmax()) * 10 - 180,
                    public_native=int(rel[ix].argmax()),
                    max_absolute_error=float(abs(w - independent).max()),
                    gain=1.0,
                    snr=None,
                    **wave_stats(w, coords[ix]),
                )
            )
            stored.update({f"{j}_speech": dry, f"{j}_rir": h, f"{j}_wave": w})
        path = folder / f"update-{step:05d}.npz"
        with R.atomic_output(path, "wb") as f:
            np.savez_compressed(f, **stored)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    active = [x for x in rows if x["active"]]
    hit = lambda k: sum(int(circular(x[k], x["truth"][0]) <= 10) for x in active)
    save(
        "consumed.json",
        dict(
            rows=rows,
            sha256=hashes,
            active=len(active),
            physics_hits=hit("physics_deg"),
            public_hits=hit("public_deg"),
            emitted=int(sum(x["public_native"] != 37 for x in active)),
            max_error=max(x["max_absolute_error"] for x in rows),
        ),
    )


if __name__ == "__main__":
    if "--consumed" in sys.argv:
        consumed()
    elif "--materials" in sys.argv:
        material_transfer()
    else:
        main()
