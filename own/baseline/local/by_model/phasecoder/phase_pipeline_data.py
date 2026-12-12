"""Trace training draws through dry speech, propagation, input features and independent direction estimates."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy import signal, spatial
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reference import R, BASE
import phase_recovery_panels as P

OUT = BASE / "audit/phase-pipeline-20261211"
FS = 16000


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    with R.atomic_output(path, "w") as f:
        json.dump(value, f, allow_nan=False, indent=1)
        f.write("\n")


def pct(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return np.percentile(x, [5, 50, 95]).tolist() if x.size else None


def azimuth(x):
    return np.degrees(np.arctan2(x[..., 1], x[..., 0]))


def circular(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def direct_filter(xyz, src):
    """Finite windowed-sinc Green function with the simulator's 40-sample common fractional-delay latency."""
    dist = np.linalg.norm(xyz - src, axis=1)
    delay = 40 + dist * FS / 343
    centers = np.floor(delay).astype(int)
    idx = centers[:, None] + np.arange(-40, 41)
    h = np.zeros((len(xyz), int(idx.max()) + 1), "f4")
    vals = np.sinc(idx - delay[:, None]) * np.hanning(81)[None, :]
    h[np.arange(len(xyz))[:, None], idx] = vals / dist[:, None]
    return h


def convolution(dry, h):
    return signal.fftconvolve(np.asarray(h, "f8"), np.asarray(dry, "f8")[None, :], axes=1)[
        :, R.LH - 1 : R.LH - 1 + 4000
    ].T.astype("f4")


def wave_stats(w, xyz):
    """Pair spectra averaged in time, with 8x-interpolated GCC lags in samples (mic j minus mic i)."""
    freq, _, s = signal.stft(w.T, fs=FS, nperseg=256, noverlap=128)
    l, r = np.triu_indices(len(xyz), 1)
    cross = s[r] * s[l].conj()
    cs = cross.sum(-1)
    power = (abs(s) ** 2).sum(-1)
    coherence = abs(cs) ** 2 / np.maximum(power[l] * power[r], 1e-20)
    corr = np.fft.irfft(cs / np.maximum(abs(cs), 1e-15), n=2048, axis=1)
    laglimit = np.ceil(np.linalg.norm(xyz[r] - xyz[l], axis=1) * FS / 343 * 8).astype(int) + 4
    lag = np.arange(-laglimit.max(), laglimit.max() + 1)
    best = lag[np.where(abs(lag) <= laglimit[:, None], corr[:, lag % 2048], -np.inf).argmax(1)] / 8
    bands = [(150, 500), (500, 1500), (1500, 3500), (3500, 7800)]
    masks = [(freq >= a) & (freq < b) for a, b in bands]
    return dict(
        rms=float(np.sqrt(np.mean(w.astype("f8") ** 2))),
        peak=float(abs(w).max()),
        over_fullscale=int((abs(w) > 1).sum()),
        samples=w.size,
        magnitude=pct(abs(s)),
        phase_hist=np.histogram(np.angle(s)[abs(s) > 1e-7], bins=12, range=(-np.pi, np.pi))[
            0
        ].tolist(),
        coherence=[float(coherence[:, m].mean()) for m in masks],
        ipd_cos=[float(np.cos(np.angle(cs[:, m])).mean()) for m in masks],
        ipd_hist=np.histogram(np.angle(cs[abs(cs) > 1e-10]), bins=12, range=(-np.pi, np.pi))[
            0
        ].tolist(),
        wave_tdoa=best.tolist(),
        spacing=pct(spatial.distance.pdist(xyz)),
    )


def exposure():
    train, _ = P.windows()
    rooms = np.concatenate([train.shards[k]["room"] for k in train.keys])
    files = R.libri_files("train-clean-100")
    perm = np.random.default_rng([R.SEED_TRAIN, 7]).permutation(len(files))
    lengths = {}
    records = []
    stats = {}
    for step in range(12288):
        if step % 512 == 0:
            start = (40 + step // 512) * 640
            ids = perm[(start + np.arange(640)) % len(files)]
            for i in ids:
                if i not in lengths:
                    lengths[i] = sf.info(files[i]).frames
            ids = np.array([i for i in ids if lengths[i] >= 4000])
            lens = np.array([lengths[i] for i in ids])
        rng = np.random.default_rng([84751, 0, step, 0])
        c = rng.integers(3, 9)
        ri = rng.integers(len(rooms), size=64)
        order = np.argsort(rng.random((64, 8)), axis=1)[:, :c]
        subset = (1 << order).sum(1)
        angle = rng.uniform(-np.pi, np.pi, 64)
        rng.random(64)
        ui = rng.integers(len(ids), size=64)
        offset = (rng.random(64) * (lens[ui] - 3999)).astype(int)
        records.append((ri, ids[ui], ids[ui] * 2**32 + offset, rooms[ri] * 256 + subset, angle))
        if step + 1 in (4096, 12288):
            rr, uu, dry, arr, rot = [np.concatenate(x) for x in zip(*records)]
            stats[step + 1] = dict(
                optimizer_updates=step + 1,
                batch=64,
                exposures=len(rr),
                unique_source_rirs=len(np.unique(rr)),
                unique_rooms_arrays=len(np.unique(rooms[rr])),
                unique_mic_subsets=len(np.unique(arr)),
                unique_rotations=len(np.unique(rot)),
                unique_dry_crops=len(np.unique(dry)),
                unique_utterances=len(np.unique(uu)),
                unique_speakers=len({files[i].parent.parent.name for i in np.unique(uu)}),
                mean_source_rir_reuse=len(rr) / len(np.unique(rr)),
                mean_dry_crop_reuse=len(rr) / len(np.unique(dry)),
            )
    save("exposure.json", stats)


def teacher():
    import jax
    from phase_spatial_feature import spectrum

    loader, hm, _, u = R.import_official()
    hp = hm.HParams()
    model = loader.load_model(checkpoint_path=R.tb.CKPT, hparams=hp)

    @jax.jit
    def both(w, xyz, m):
        x = u.get_mag_phase_features(w, hparams=hp)
        return model(x, m, train=False)[0], spectrum(x, xyz)

    return both


def training_audit():
    rng = np.random.default_rng(131100)
    tr, held = P.windows()
    files = R.train_pool_files(40, 640)
    pool = R.load_pool(files)
    assert len(files) == len(pool)
    esc = R.load_esc({1, 2, 3, 4})
    predict = teacher()
    hp, g, _, rest, u = R.build(R.SMALL)
    official_wave = R.make_fns(g, rest, hp, u)["wave"]
    out = []
    batches = OUT / "physical"
    batches.mkdir(parents=True, exist_ok=True)
    for idx, c in enumerate([4, 5, 6, 7, 8] * 2):
        b = R.assemble(
            rng,
            c,
            16,
            tr if idx < 5 else held,
            pool,
            esc,
            label_rir_support=True,
            source_metadata=True,
            room_metadata=True,
            provenance=True,
        )
        if idx == 0:
            replay_rng = np.random.default_rng(131100)
            original = R.assemble(
                replay_rng,
                c,
                16,
                tr,
                pool,
                esc,
                label_rir_support=True,
                source_metadata=True,
                room_metadata=True,
            )
            for key, values in original.items():
                np.testing.assert_equal(b[key], values)
        w = np.asarray(official_wave(R.to_device(b)))
        variants = {k: [] for k in ("direct", "reverb", "mixture")}
        provenance = []
        stored = {}
        for j in range(len(w)):
            x, src, h, dry = b["mics"][j], b["source_xyz"][j], b["rir"][j].astype("f4"), b["spc"][j]
            room = (tr if idx < 5 else held).shards[b["shard_index"][j]]
            e = b["entry_index"][j]
            h = h[:, : room["length"][e]]
            hd = direct_filter(x, src)
            wd = convolution(dry, hd)
            wr = convolution(dry, h)
            nd = b["drir"][j]
            noise = convolution(b["dsp"][j], nd.astype("f4"))
            ps, pn = np.mean(wr**2), np.mean(noise**2)
            gain = np.sqrt(ps / max(pn, 1e-12) / 10 ** (b["snr"][j] / 10)) if pn > 1e-12 else 0.0
            recon = wr * b["keep_s"][j] + noise * gain * b["keep_d"][j]
            relative_error = float(np.linalg.norm(recon - w[j]) / max(np.linalg.norm(w[j]), 1e-7))
            # Validate in original room coordinates before the sampled rigid transformation.
            raw_x = room["mics"][e][b["channel_indices"][j]]
            raw_s = room["src"][e]
            lengths = np.linalg.norm(raw_x - raw_s, axis=1)
            np.testing.assert_allclose(lengths, np.linalg.norm(x - src, axis=1), atol=1e-8)
            a = src - x.mean(0)
            az = azimuth(a)
            el = np.degrees(np.arctan2(a[2], np.linalg.norm(a[:2])))
            dist = np.linalg.norm(a)
            y = [int(np.abs(grid - t).argmin()) for grid, t in zip(R.grids(), [az, el, dist])]
            np.testing.assert_array_equal(b["lab"][j], y if b["keep_s"][j] else [37, 17, 12])
            expected = lengths * FS / 343 + 40
            peaks = []
            for mic, arrive in enumerate(expected):
                lo = max(0, int(arrive) - 3)
                peaks.append(lo + int(np.argmax(abs(h[mic, lo : int(arrive) + 5]))))
            l, r = np.triu_indices(c, 1)
            td = (lengths[r] - lengths[l]) * FS / 343
            proj = x - x.mean(0)
            sing = np.linalg.svd(proj, compute_uv=False)
            common = dict(
                batch=idx,
                row=j,
                room_split="train" if idx < 5 else "held",
                channels=c,
                shard=int(b["shard_index"][j]),
                entry=int(e),
                room_id=int(b["room_id"][j]),
                utterance=files[b["speech_index"][j]].stem,
                crop=int(b["crop_start"][j]),
                noise_index=int(b["noise_index"][j]),
                noise_crop=int(b["noise_crop_start"][j]),
                xyz=x.tolist(),
                src=src.tolist(),
                original_mics=raw_x.tolist(),
                original_src=raw_s.tolist(),
                channel_indices=b["channel_indices"][j].tolist(),
                az=float(az),
                el=float(el),
                distance=float(dist),
                rt60_target=float(room["rt60"][e]),
                physical_tdoa=td.tolist(),
                arrival_samples=expected.tolist(),
                local_rir_peak=peaks,
                target=y,
                training_target=b["lab"][j].tolist(),
                keep_s=int(b["keep_s"][j]),
                keep_d=int(b["keep_d"][j]),
                snr_db=float(b["snr"][j]),
                distractor_gain=float(gain),
                wave_gain=1.0,
                direct_rms=float(np.sqrt(np.mean(wd**2))),
                recon_relative_l2=relative_error,
                noise_reference_rms=float(np.sqrt(pn)),
                recon_max_error=float(abs(recon - w[j]).max()),
                array_singular_ratio=float(sing[-1] / sing[0]),
            )
            provenance.append(common)
            for k, z in zip(variants, [wd, wr, w[j]]):
                variants[k].append(z)
            # Exact sampled dry contexts and filters for all rows, shared across the paired interventions.
            stored.update(
                {
                    f"{j}_speech": dry,
                    f"{j}_noise": b["dsp"][j],
                    f"{j}_rir": h.astype("f2"),
                    f"{j}_noise_rir": nd[:, : room["length"][room["pair"][e]]],
                    f"{j}_mixture": w[j],
                }
            )
        np.savez_compressed(batches / f"batch-{idx:02}.npz", **stored)
        for kind, waves in variants.items():
            waves = np.array(waves)
            aa, zz = map(np.asarray, predict(waves, b["mics"].astype("f4"), b["mpe"]))
            for j, ww in enumerate(waves):
                t = provenance[j]
                stats = wave_stats(ww, b["mics"][j])
                src_active = bool(b["keep_s"][j]) if kind == "mixture" else t["direct_rms"] > 0
                out.append(
                    dict(
                        **t,
                        kind=kind,
                        speech_active=src_active,
                        public_az=float(aa[j, :37].argmax() * 10 - 180),
                        public_native=int(aa[j].argmax()),
                        physics_az=float(zz[j].argmax() * 10 - 180),
                        **stats,
                    )
                )
    save("physical.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["audit", "exposure"])
    a = p.parse_args()
    exposure() if a.mode == "exposure" else training_audit()
