"""Run frozen waveform systems on entire RSL splits and LOCATA Tasks 1/2 and retain per-window decisions."""

import argparse
import io
import json
from pathlib import Path
import sys

import jax
import numpy as np
from flax import nnx
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
import phase_small_endpoint as E
from phase_reference import R, BASE, OUT, WEIGHTS, save
from phase_scratch import forward
from phase_spatial_feature import spectrum
from phase_system import Vad, probs, peak_grid, components, model_pair, gain_factors, decisions, activity

OLD = BASE / "audit/protocol-recovery-20261211"
CACHE = Path("/dev/shm/phase-final-reference-rsl")
ARMS = (
    "reference",
    "corrected",
    "warmup",
    "medium",
    "physics_clean",
    "physics_noisy",
    "physics_balanced",
)


def recordings(split, cache=CACHE):
    root = E.replay.ARCHIVE
    if split == "locata":
        manifest = json.loads((root / "locata/recordings.json").read_bytes())["recordings"]
        for idx, row in enumerate(manifest):
            name = row["recording"]
            if name.split("/")[1] not in ("task1", "task2"):
                continue
            src = E.replay.evaluation.locata_source(name)
            _, pcm = wavfile.read(io.BytesIO(src.read(name + "/benchmark2/audio_array_benchmark2.wav")))
            if pcm.dtype.kind != "f":
                raise ValueError(f"Unscaled LOCATA integer recording {name}: {pcm.dtype}")
            w, t, v, xyz, meta = E.replay.evaluation.rs.load_recording(src, name)
            assert meta["files_sha256"] == row["files_sha256"]
            n = len(t)
            active = v >= 2 / 3
            quiet = (v == 0).all(1)
            valid = (~active | np.isfinite(t)).all(1)
            t = np.where(active, t, np.nan)
            yield (
                w[: n * 4000].reshape(n, 4000, -1),
                xyz,
                np.pad(t, ((0, 0), (0, 4 - t.shape[1])), constant_values=np.nan),
                quiet,
                valid,
                np.full(n, idx),
                np.full(n, name.startswith("eval/")),
            )
        return
    rows = json.loads((root / "rsl" / f"rsl-{split}.json").read_bytes())["recordings"]
    xyz = np.array(json.loads((root / "rsl/array-geometry.json").read_bytes())["meters"])
    with np.load(OLD / f"rsl-{split}-scoring.npz") as ref:
        sizes = ref["recording_frames"].astype(int)
        speech = ref["active_packets"] >= 17
        quiet = ref["active_packets"] == 0
        truth = np.where(speech, np.repeat(ref["azimuth_deg"], sizes), np.nan)[:, None]
        rec = np.repeat(np.arange(len(rows)), sizes)
    if split == "dev":
        proof = json.loads((cache / "complete.json").read_bytes())
        assert proof["archive_sha256"] == E.replay.evaluation.RSL_SHA and proof["frames"][split] == len(
            truth
        )
        waves = np.load(cache / "dev.npy", mmap_mode="r")
        assert waves.shape == (len(truth), 4000, 4)
        pieces = (waves[j : j + 1024] for j in range(0, len(waves), 1024))
    else:
        pieces = E.test_recordings(rows)
    start = 0
    for w in pieces:
        end = start + len(w)
        yield (
            w,
            xyz,
            truth[start:end],
            quiet[start:end],
            np.ones(len(w), bool),
            rec[start:end],
            np.zeros(len(w), bool),
        )
        start = end
    assert start == len(truth)


def training_predictors():
    models = []
    for k in ARMS:
        hp, g, p, r, u = R.build(R.MEDIUM if k == "medium" else R.SMALL)
        models.append((k, g, P.load_params(WEIGHTS / (k + ".npz"), p), r))

    @jax.jit
    def run(w, c, m):
        x = u.get_mag_phase_features(w, hparams=hp)
        z = spectrum(x, c)
        return {k: forward(nnx.merge(g, p, r), x, m, k, z)[0] for k, g, p, r in models}

    return run


def extract(split, scratch, cache=CACHE):
    cfg = json.loads((OUT / "calibration.json").read_bytes())
    items = []
    if scratch:
        run = training_predictors()
    else:
        core, big, scale = model_pair()
        vad = Vad()
    try:
        for w, xyz, t, quiet, valid, rec, group in recordings(split, cache):
            for i in range(0, len(w), 64):
                s = slice(i, i + 64)
                n = len(w[s])
                q = np.pad(w[s], ((0, 64 - n), (0, 0), (0, 0)))
                c = np.broadcast_to(xyz, (64, *xyz.shape)).astype("f4")
                m = R.mpe_batch(c).astype("f4")
                row = dict(rec=rec[s], group=group[s], truth=t[s], quiet=quiet[s], valid=valid[s])
                if scratch:
                    outputs = jax.device_get(run(q, c, m))
                else:
                    a, b, z = map(np.asarray, core(q, c, m))
                    vp = vad(q)
                    estimated = decisions(z, vp, cfg)
                    gs = gain_factors(q, activity(vp), cfg)[cfg["gain"]].astype("f4")
                    gained = np.asarray(big(q * gs[:, None, None], m)) if cfg["gain"] != "raw" else b
                    outputs = components(a, b, z, scale)
                    outputs["release_gain"] = gained
                    row.update(
                        estimated=estimated[:n].astype("i1"),
                        gate=activity(vp)[:n],
                        rms=np.sqrt((q[:n] ** 2).mean((1, 2))),
                        peak=abs(q[:n]).max((1, 2)),
                    )
                    # Sparse systematic sample keeps independent amplitude comparison compact.
                    take = np.arange(n) % 16 == 0
                    from scipy.signal import stft

                    _, _, st = stft(q[:n][take, :, 0], 16000, nperseg=256, noverlap=128)
                    row["stft_mag_sample"] = np.mean(abs(st), axis=(1, 2))
                for name, log in outputs.items():
                    log = np.asarray(log)[:n]
                    row[name + "_angles"] = (peak_grid(log, 4) // 10).astype("i1")
                    row[name + "_native"] = log.argmax(1) != 37
                    row[name + "_presence"] = (1 - probs(log)[:, 37]).astype("f4")
                items.append(row)
    finally:
        if not scratch:
            vad.close()
    result = {k: np.concatenate([x[k] for x in items]) for k in items[0]}
    np.savez_compressed(OUT / (("trained-" if scratch else "system-") + split + ".npz"), **result)
    print(split, "trained" if scratch else "system", len(result["rec"]), flush=True)


def report(data, counts, angles):
    t = data["truth"]
    n = np.isfinite(t).sum(1)
    ok = data["valid"]
    pos = (n > 0) & ok
    neg = data["quiet"] & ok
    rec = data["rec"]
    group = data["group"]
    angles = angles.astype(float) * 10.0
    if t.shape[1] == 1:
        d = abs((angles - t + 180) % 360 - 180)
        oracle = d[:, 0]
        emitted = np.where(np.arange(angles.shape[1])[None, :] < counts[:, None], d, np.inf)
        best = emitted.min(1)
        hits = (best <= 10).astype(int)
        emerr = best[(counts > 0) & pos]
    else:
        oracle = np.full(len(n), np.nan)
        hits = np.zeros(len(n), int)
        emerr = []
        for i in np.flatnonzero(pos):
            tr = t[i, np.isfinite(t[i])]
            d = abs((angles[i, :, None] - tr + 180) % 360 - 180)
            a, b = linear_sum_assignment(d[: len(tr)])
            oracle[i] = d[a, b].mean()
            if counts[i]:
                a, b = linear_sum_assignment(d[: counts[i]])
                err = d[a, b]
                hits[i] = (err <= 10).sum()
                emerr.extend(err.tolist())
        emerr = np.array(emerr)
    means = []
    for g in np.unique(group[pos]):
        mask = pos & (group == g)
        ids = rec[mask]
        den = np.bincount(ids)
        keep = den > 0
        means.append(
            [
                np.mean(np.bincount(ids, weights=v[mask])[keep] / den[keep])
                for v in (oracle, 100.0 * (oracle <= 10))
            ]
        )
    nref = n[pos].sum()
    out = counts[pos | neg].sum()
    numhits = hits[pos].sum()
    two = pos & (n == 2)
    return dict(
        macro=np.mean(means, axis=0).tolist(),
        active=int(pos.sum()),
        quiet=int(neg.sum()),
        emitted=int((pos & (counts > 0)).sum()),
        false_active=int((neg & (counts > 0)).sum()),
        any_hits=int(np.sum(hits[pos] > 0)),
        sources=int(nref),
        predictions=int(out),
        count_accuracy=float((counts[pos | neg] == n[pos | neg]).mean()),
        missed_source_rate=float(1 - numhits / nref),
        false_sources_per_reference=float((out - numhits) / nref),
        conditional_matched_mae=float(np.mean(emerr)) if len(emerr) else None,
        two=int(two.sum()),
        two_any=int((hits[two] > 0).sum()),
        two_both=int((hits[two] == 2).sum()),
    )


def summarize():
    summary = {}
    for split in ("dev", "test", "locata"):
        with np.load(OUT / f"system-{split}.npz") as f:
            data = dict(f)
        with np.load(OUT / f"trained-{split}.npz") as f:
            np.testing.assert_equal(f["rec"], data["rec"])
            np.testing.assert_equal(f["truth"], data["truth"])
            data.update({k: f[k] for k in f if k.endswith(("_angles", "_native", "_presence"))})
        summary[split] = {}
        for k in (x.removesuffix("_angles") for x in data if x.endswith("_angles")):
            counts = {
                "native": data[k + "_native"].astype(int),
                "gated": data["estimated"],
                "sum": (data[k + "_presence"] > 0.5).astype(int),
            }
            if k == "physics":
                counts = {"gated": data["estimated"]}
            if split == "locata" or k in ("small_physics", "release_gain"):
                nt = np.isfinite(data["truth"]).sum(1)
                counts["oracle"] = nt
                counts["estimated_vad_known_count"] = np.where(data["estimated"] > 0, nt, 0)
            summary[split][k] = {
                method: report(data, ct, data[k + "_angles"]) for method, ct in counts.items()
            }
        from phase_acoustic_study import curve

        active = np.isfinite(data["truth"]).any(1)
        ok = (active | data["quiet"]) & data["valid"]
        summary[split]["gate_curve"] = curve(data["gate"][ok], active[ok])
        summary[split]["amplitude"] = {
            key: {
                s: np.percentile(data[key][g], [5, 50, 95]).tolist()
                for s, g in [("active", active & ok), ("quiet", data["quiet"] & ok)]
            }
            for key in ("rms", "peak")
        }
        summary[split]["amplitude"]["stft_magnitude_systematic_sample"] = np.percentile(
            data["stft_mag_sample"], [5, 50, 95]
        ).tolist()
    save("real.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["system", "trained", "score"])
    p.add_argument("split", nargs="*")
    p.add_argument(
        "--cache",
        type=Path,
        default=CACHE,
        help="Verified dev.npy and complete.json from phase_rsl_cache.py",
    )
    a = p.parse_args()
    if a.kind == "score":
        summarize()
    else:
        for split in a.split or ["locata", "test", "dev"]:
            extract(split, a.kind == "trained", a.cache)
