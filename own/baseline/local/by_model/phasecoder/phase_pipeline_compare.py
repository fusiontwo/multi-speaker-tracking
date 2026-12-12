"""Re-score frozen decisions by room, and measure waveform features on hash-verified real recordings."""

import argparse
import hashlib
import io
import json
import sys
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_data import P, save, wave_stats
from phase_reference import OUT as REFERENCE
from phase_acoustic_study import match
from phase_real_system import E, recordings
from phase_system import components, decisions


def paired(split):
    cfg = json.loads((REFERENCE / "calibration.json").read_bytes())
    scale = json.loads((P.OUT / "spatial-readout.json").read_bytes())["scale"]
    with np.load(REFERENCE / f"acoustics-{split}.npz") as f:
        z = dict(f)
    truth = z["t"]
    count = np.isfinite(truth).sum(axis=1)
    estimated = decisions(z["z"], z["vad"], cfg)
    profiles = components(z["a"], z["b"], z["z"], scale)
    select = z["kind"] == "stream_overlay" if split == "holdout" else np.ones(len(count), bool)
    rooms = np.unique(z["rec"][select])
    bootstrap = np.random.default_rng(131204).integers(len(rooms), size=(10000, len(rooms)))
    result = {}
    for mode, predicted in [("estimated", estimated), ("oracle", count)]:
        conditions = {}
        for name in ["physics", "release_physics"]:
            by_room = []
            for room in rooms:
                use = select & (z["rec"] == room)
                s = match(
                    profiles[name][use], predicted[use], truth[use], z["quiet"][use], z["valid"][use]
                )
                ok = use & z["valid"] & ((count > 0) | z["quiet"])
                active = ok & (count > 0)
                by_room.append(
                    [
                        (s["any_hit"], s["active"]),
                        (s["any_hit"] - s["two_any"], s["active"] - s["two"]),
                        (s["two_any"], s["two"]),
                        (s["two_both"], s["two"]),
                        (np.sum(active & (predicted == 0)), s["active"]),
                        (s["false_active"], s["quiet"]),
                        (np.sum(ok & (count == predicted)), s["eligible"]),
                    ]
                )
                assert (count[ok] <= 2).all()
            conditions[name] = np.asarray(by_room)
        metrics = {}
        for col, metric in enumerate(
            [
                "any_active",
                "single",
                "two_any",
                "two_both",
                "speech_miss",
                "quiet_fpr",
                "count_accuracy",
            ]
        ):
            base, combo = [conditions[k][:, col] for k in ["physics", "release_physics"]]
            np.testing.assert_equal(base[:, 1], combo[:, 1])
            a, b = base.sum(0), combo.sum(0)
            if not a[1]:
                metrics[metric] = None
                continue
            delta = (combo[:, 0] - base[:, 0])[bootstrap].sum(1)
            denom = base[:, 1][bootstrap].sum(1)
            draws = 100 * delta[denom > 0] / denom[denom > 0]
            metrics[metric] = dict(
                physics=int(a[0]),
                release_physics=int(b[0]),
                denominator=int(a[1]),
                delta_pp=100 * (b[0] - a[0]) / a[1],
                ci95_pp=np.percentile(draws, [2.5, 97.5]).tolist(),
            )
        result[mode] = metrics
    return dict(
        clusters=len(rooms),
        units="room" if split == "fresh" else "recording",
        resamples=10000,
        metrics=result,
    )


def real_panel():
    index = E.replay.ARCHIVE / "rsl"
    geometry = np.array(json.loads((index / "array-geometry.json").read_bytes())["meters"])
    backup = Path("/home/yereum/baseline-backup-20261125-zHoBz4/snapshot/data_external/rsl2019")
    rng = np.random.default_rng(1812003)
    out = []
    for split in ["dev", "test", "locata"]:
        with np.load(REFERENCE / f"system-{split}.npz") as f:
            labels = {k: f[k] for k in ["rec", "truth", "valid", "quiet", "release_angles"]}

        def record(waves, xyz, sel, global_ids, name, distance=None):
            for i, g in zip(sel, global_ids, strict=True):
                t = labels["truth"][g]
                t = t[np.isfinite(t)]
                out.append(
                    dict(
                        split=split,
                        recording=name,
                        window=int(i),
                        global_index=int(g),
                        targets=t.tolist(),
                        distance=distance,
                        quiet=bool(labels["quiet"][g]),
                        release_deg=int(labels["release_angles"][g, 0]) * 10,
                        **wave_stats(waves[i], xyz),
                    )
                )

        if split == "locata":
            offset = 0
            for waves, xyz, t, q, valid, rec, group in recordings(split):
                n = len(waves)
                np.testing.assert_equal(labels["rec"][offset : offset + n], rec)
                np.testing.assert_equal(t, labels["truth"][offset : offset + n])
                keep = np.flatnonzero(valid & (np.isfinite(t).any(1) | q))
                sel = np.sort(rng.choice(keep, min(8, len(keep)), replace=False))
                record(waves, xyz, sel, sel + offset, int(rec[0]))
                offset += n
            assert offset == len(labels["rec"])
            continue
        rows = json.loads((index / f"rsl-{split}.json").read_bytes())["recordings"]
        offsets = np.cumsum([0] + [r["frames"] for r in rows])
        ids = [j for j, r in enumerate(rows) if split == "test" or (backup / r["member"]).is_file()]
        # Keep distance strata represented equally within the available Dev subset.
        for dist in sorted({rows[j]["distance_cm"] for j in ids}):
            subset = [j for j in ids if rows[j]["distance_cm"] == dist]
            for j in sorted(rng.choice(subset, min(40, len(subset)), replace=False)):
                row = rows[j]
                member = row["member"]
                raw = (
                    (backup / member).read_bytes()
                    if split == "dev"
                    else E.replay.rsl_wave_bytes(
                        E.replay.evaluation.RSL_TEST_META / Path(member).name
                    )
                )
                assert hashlib.sha256(raw).hexdigest() == row["raw_sha256"]
                rate, pcm = wavfile.read(io.BytesIO(raw))
                assert pcm.dtype == np.int16 and rate == row["sample_rate"]
                channels = [0, 1, 2, 3] if pcm.shape[1] == 4 else [1, 2, 3, 4]
                g = gcd(rate, 16000)
                w = resample_poly(
                    pcm[:, channels].astype("f4") / 32768, 16000 // g, rate // g, axis=0
                )
                waves = w[: row["frames"] * 4000].reshape(-1, 4000, 4)
                assert len(w) // 4000 == row["frames"]
                start, end = offsets[j : j + 2]
                keep = np.flatnonzero(
                    labels["valid"][start:end]
                    & (np.isfinite(labels["truth"][start:end]).any(1) | labels["quiet"][start:end])
                )
                sel = np.sort(rng.choice(keep, min(4, len(keep)), replace=False))
                record(waves, geometry, sel, start + sel, member, dist / 100)
    save("real-features.json", out)


def score_endpoint(folder, checkpoint):
    from phase_pipeline_data import R
    from phase_real_system import report
    from phase_recovery_score import rsl

    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    results = {}
    for split in ("test", "dev"):
        with np.load(folder / f"small-{split}-classes.npz") as scores:
            assert str(scores["checkpoint_sha256"]) == digest
            classes = scores["classes"]
            assert float(scores.get("direction_offset_deg", 0)) == 0.0
        with np.load(REFERENCE / f"system-{split}.npz") as source:
            truth = {k: source[k] for k in ("truth", "quiet", "valid", "rec", "group")}
        assert classes.shape == (len(truth["rec"]), 2)
        metrics = rsl(E.replay.ARCHIVE / "rsl", split, classes)
        metrics["native_all_windows"] = report(
            truth, (classes[:, 1] != 37).astype(int), classes[:, :1].astype(int) - 18
        )
        results[split] = metrics
    locata = json.loads((folder / "small-locata.json").read_bytes())
    assert locata["checkpoint_sha256"] == digest
    results["locata"] = locata
    R.write_json(
        folder / "endpoint.json",
        dict(checkpoint_sha256=digest, protocol="independent", splits=results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("paired", "real", "endpoint"))
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.mode == "endpoint":
        if not args.folder or not args.checkpoint:
            parser.error("endpoint requires --folder and --checkpoint")
        score_endpoint(args.folder, args.checkpoint)
    elif args.mode == "paired":
        save("paired.json", {s: paired(s) for s in ["fresh", "holdout"]})
    else:
        real_panel()
