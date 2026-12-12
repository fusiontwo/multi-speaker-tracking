"""Rescore fixed model outputs with Baek et al. Eqs. 26/27, and independently audit speech decisions."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_replay as replay  # noqa: E402
from phase_decode import presence_counts  # noqa: E402
from phase_failure import HERE, summarize  # noqa: E402


def aggregate(errors, ids, weights, n):
    weights = np.asarray(weights, dtype=np.int64)
    counts = np.bincount(ids, weights=weights, minlength=n)
    sel = counts > 0

    def metric(x):
        if not sel.any():
            return None, None
        sums = np.bincount(ids, weights=weights * x, minlength=n)
        return float((sums[sel] / counts[sel]).mean()), float(sums.sum() / counts.sum())

    m, mp = metric(errors)
    a, ap = metric(100 * (errors <= 10))
    return dict(
        recordings=int(sel.sum()),
        units=int(weights.sum()),
        macro_mae=m,
        macro_acc10=a,
        pooled_mae=mp,
        pooled_acc10=ap,
    )


def rsl(folder, split, labels=None, hop_counts=None):
    meta = json.loads((replay.ARCHIVE / "rsl" / f"rsl-{split}.json").read_bytes())["recordings"]
    with np.load(folder / f"rsl-{split}.npz") as z:
        if labels is None:
            post = z["post__raw"]
            forced = post[:, :37].argmax(1)
            raw = post.argmax(1)
        else:
            forced, raw = labels.T
        ids = z["rec_index"]
        truth = z["truth_deg"]
        vad = z["webrtc_counts"][:, 0] >= 17
    assert len(set(r["member"] for r in meta)) == len(meta)
    np.testing.assert_array_equal(np.bincount(ids), [r["frames"] for r in meta])
    np.testing.assert_array_equal(truth, np.array([r["azimuth_deg"] for r in meta])[ids])
    error = np.abs((forced.astype(int) * 10 - 180 - truth + 180) % 360 - 180)
    weights = {
        "gi_known_count_250ms": vad,
        "emitted_and_webrtc": vad & (raw != 37),
        "model_emitted": raw != 37,
    }
    if hop_counts is not None:
        weights["gi_native_active_hops_with_held_250ms_direction"] = hop_counts
    return {k: aggregate(error, ids, v, len(meta)) for k, v in weights.items()}


def locata():
    d = json.loads((HERE / "locata-failure.json").read_bytes())
    rows = d["frames"]
    index = {}
    for row in rows:
        index.setdefault(row["rec"], []).append(row)
    gain_predictions = {}
    with np.load(HERE / "locata-heads.npz") as heads:
        for name, rs in index.items():
            tag = name.replace("/", "-")
            probs = heads[tag + "__azimuth"]
            truth = heads[tag + "__truth_degrees"]
            activity = heads[tag + "__source_vad_fraction"] >= 2 / 3
            with np.load(replay.ARCHIVE / "locata" / (tag + ".npz")) as z:
                gain = z["post__gain"]
            gain_predictions[tag] = gain
            for mode, post in [("binary_raw", probs), ("binary_gain", gain)]:
                counts = presence_counts(post)
                pred = post[:, :37].argmax(1) * 10 - 180
                for i, r in enumerate(rs):
                    error = (
                        float(np.abs((pred[i] - truth[i, activity[i]] + 180) % 360 - 180).min())
                        if counts[i] and r["eligible"]
                        else None
                    )
                    r[mode] = dict(
                        n=int(counts[i]), error=error, hits=int(error is not None and error <= 10)
                    )
    np.savez_compressed(HERE / "locata-gain.npz", **gain_predictions)
    groups = {
        "all": rows,
        "task1": [r for r in rows if r["task"] == "task1"],
        "task2": [r for r in rows if r["task"] == "task2"],
        "one_active": [r for r in rows if r["count"] == 1],
        "two_active": [r for r in rows if r["count"] == 2],
        "three_or_more_active": [r for r in rows if r["count"] >= 3],
    }
    modes = ("raw", "gain", "binary_raw", "binary_gain", "external_count")
    result = {}
    for key, rs in groups.items():
        g = summarize(rs)
        scores = g["scores"]
        for mode in ("binary_raw", "binary_gain"):
            aliased = [dict(r, raw=r[mode]) for r in rs]
            scores[mode] = summarize(aliased)["scores"]["raw"]
        result[key] = scores

    def macro(ns):
        per = {}
        for n in ns:
            rs = [r for r in index[n] if r["eligible"]]
            per[n] = {}
            for m in modes:
                e = [r[m]["error"] for r in rs if r[m]["error"] is not None]
                per[n][m] = [float(np.mean(e)), float(100 * np.mean(np.array(e) <= 10))] if e else None
        by_split = {
            s: {
                m: np.mean(
                    [v[m] for n, v in per.items() if n.startswith(s + "/") and v[m] is not None], axis=0
                ).tolist()
                for m in modes
            }
            for s in ("dev", "eval")
        }
        return {m: np.mean([v[m] for v in by_split.values()], axis=0).tolist() for m in modes}, by_split

    equal, splits = macro(index)
    omissions = {
        name: macro([n for n in index if n != name])[0]["external_count"]
        for name in index
        if "/task2/" in name
    }
    return dict(
        pooled=result,
        equal_split_macro=equal,
        splits=splits,
        oracle_leave_one_out=omissions,
        binary_rule="P(speech)=sum of all directional classes. Equal-cost binary MAP; no fitted threshold. External K uses reference activity. Per-frame average error after circular Hungarian matching, inclusive 10 degrees, then recording and split means.",
    )


def moving_locata():
    """Score the paper's supplementary moving-speaker MAE from retained Task 3 predictions."""
    folder = replay.ARCHIVE / "locata"
    recs = json.loads((folder / "recordings.json").read_bytes())["recordings"]
    scores = {}
    for rec in recs:
        name = rec["recording"]
        if "/task3/" not in name:
            continue
        with np.load(folder / (name.replace("/", "-") + ".npz")) as saved:
            truth = saved["truth"]
            assert truth.shape[1] == 1
            active = (saved["vad_fraction"][:, 0] >= 2 / 3) & np.isfinite(truth[:, 0])
            posterior = saved["post__raw"]
            forced = 10 * posterior[:, :37].argmax(1) - 180
            errors = np.abs((forced - truth[:, 0] + 180) % 360 - 180)
            emitted = active & (posterior.argmax(1) != 37)
            scores[name] = dict(
                active=int(active.sum()),
                emitted=int(emitted.sum()),
                all_active_mae=float(errors[active].mean()),
                emitted_mae=float(errors[emitted].mean()),
            )
    assert len(scores) == 8 and sum(r["active"] for r in scores.values()) == 439
    by_split = {
        s: np.mean([r["all_active_mae"] for name, r in scores.items() if name.startswith(s + "/")])
        for s in ("dev", "eval")
    }
    return dict(
        records=scores, split_mae=by_split, equal_split_macro_mae=float(np.mean(list(by_split.values())))
    )


def export_rsl(split, hop_counts):
    root = replay.ARCHIVE / "rsl"
    recs = json.loads((root / f"rsl-{split}.json").read_bytes())["recordings"]
    with np.load(root / f"rsl-{split}.npz") as z:
        post = z["post__raw"]
        np.savez_compressed(
            HERE / f"rsl-{split}-scoring.npz",
            recording_names=np.array([r["member"] for r in recs], dtype="S"),
            wav_sha256=np.array([r["raw_sha256"] for r in recs], dtype="S64"),
            recording_frames=np.array([r["frames"] for r in recs], dtype=np.uint32),
            azimuth_deg=np.array([r["azimuth_deg"] for r in recs], dtype=np.int16),
            active_packets=z["webrtc_counts"][:, 0].astype(np.uint8),
            active_native_hops=hop_counts,
            classes=np.column_stack((post[:, :37].argmax(1), post.argmax(1))).astype(np.uint8),
        )


def main(cache):
    prior = replay.BASE / ".artifacts/outputs/phasecoder-1p5m-retrain-20261202/eval/A/rsl"
    report = {}
    for split in ("dev", "test"):
        h = None
        if cache:
            with np.load(cache / "native-hops.npz") as z:
                h = z[split]
            export_rsl(split, h)
        report[split] = {
            "6M": rsl(replay.ARCHIVE / "rsl", split, hop_counts=h),
            "small_original_103433": rsl(prior, split, hop_counts=h),
        }
        predictions = HERE / f"small-{split}-classes.npz"
        if predictions.is_file():
            with np.load(predictions) as z:
                report[split]["small_107727"] = rsl(replay.ARCHIVE / "rsl", split, z["classes"], h)
    report["locata"] = locata()
    report["moving_task3"] = moving_locata()
    (HERE / "metric-recovery.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    main(p.parse_args().cache)
