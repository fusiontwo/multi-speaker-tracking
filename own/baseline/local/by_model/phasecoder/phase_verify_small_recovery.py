"""Recompute paper-comparison metrics from committed rows and check the matched comparisons."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

BASE = Path(__file__).resolve().parents[3]
OUT = BASE / "audit/small-recovery-20261211"
OLD = BASE / "audit/protocol-recovery-20261211"
WEIGHTS = BASE / "local/by_model/phasecoder/training_runs/recovery-20261211"
PAPER = {"dev": (22.12, 28.03), "test": (27.77, 45.73), "locata": (12.87, 40.0)}


def read(where):
    return json.loads(where.read_bytes())


def digest(where):
    with where.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rsl(folder, split, sha):
    with (
        np.load(folder / f"small-{split}-classes.npz") as pred,
        np.load(OLD / f"rsl-{split}-scoring.npz") as refs,
    ):
        if sha:
            assert pred["checkpoint_sha256"].item() == sha
        direction, raw = pred["classes"].astype(int).T
        offset = pred["direction_offset_deg"].item() if "direction_offset_deg" in pred else 0.0
        counts = refs["recording_frames"]
        truth = np.repeat(refs["azimuth_deg"], counts.astype(int))
        assert sum(counts) == len(direction) == len(truth)
        error = np.abs((direction * 10 - 180 + offset - truth + 180) % 360 - 180)
        vad = refs["active_packets"] >= 17
        quiet = refs["active_packets"] == 0
        emitted = raw != 37
        np.testing.assert_array_equal(direction[emitted], raw[emitted])
        # Equal weight per recording with at least one externally active frame.
        indices = np.repeat(np.arange(len(counts)), counts.astype(int))
        denom = np.bincount(indices, weights=vad, minlength=len(counts))
        ok = denom > 0

        def macro(value):
            return float(
                np.mean(np.bincount(indices, weights=value * vad, minlength=len(counts))[ok] / denom[ok])
            )

        return dict(
            macro=[macro(error), 100 * macro(error <= 10)],
            frames=int(len(raw)),
            active=int(vad.sum()),
            emitted=int((vad & emitted).sum()),
            emitted_all=int(emitted.sum()),
            hits=int(((error <= 10) & vad & emitted).sum()),
            quiet=int(quiet.sum()),
            quiet_fp=int((emitted & quiet).sum()),
            offset_deg=offset,
        )


def locata(folder, sha):
    data = read(folder / "small-locata.json")
    if sha:
        assert data["checkpoint_sha256"] == sha
    rows = data["recordings"]
    active = sum(v["active"] for v in rows.values())
    assert active == 522 and len(rows) == 31
    group = []
    for split in ("dev", "eval"):
        vals = [
            np.asarray(v["oracle_frame_errors"])
            for k, v in rows.items()
            if k.startswith(split + "/") and v["active"]
        ]
        group.append(np.mean([[x.mean(), 100 * (x <= 10).mean()] for x in vals], axis=0))
    macro = np.mean(group, axis=0)
    np.testing.assert_allclose(macro, data["equal_split_macro"])
    e = [v for r in rows.values() for v in r["native_emitted_errors"]]
    return dict(macro=macro.tolist(), active=active, emitted=len(e), hits=int(np.sum(np.array(e) <= 10)))


def run():
    probes = read(OUT / "probe.json")
    with np.load(OUT / "probe-frames.npz") as z:
        for key in z.files:
            if not key.endswith("_logits"):
                continue
            name = key[:-7]
            m, panel = name.split("_", 1)
            logits = z[key]
            np.testing.assert_allclose(softmax(logits, axis=1), z[name + "_prob"], atol=2e-7)
            mask = z[name + "_active"]
            np.testing.assert_array_equal(mask, z[name + "_targets"][:, 0] != 37)
            h = np.bincount(logits[mask].argmax(1), minlength=38)
            np.testing.assert_array_equal(h, probes["models"][m][panel]["hist_full"])
    for fname, count in [
        ("training-curve.json", 5120),
        ("channel-curve.json", 6144),
        ("spatial-curve.json", 5120),
    ]:
        curve = read(OUT / fname)["history"]
        assert curve[0]["update"] == 0 and curve[-1]["update"] == count
        assert np.all(np.diff([r["update"] for r in curve]) > 0)
    for k, v in read(OUT / "training-endpoints.json").items():
        assert digest(WEIGHTS / (k + "-5120.npz")) == v
    historical = read(OUT / "early-validation.json")
    assert historical["max_parameter_difference"] == 0 and not any(
        historical["training_decision_differences"].values()
    )
    assert all(len(set(v.values())) == 1 for v in historical["milestones"].values())
    assert read(OUT / "transition-objective.json")["max_control_acc_difference_pp"] == 0
    assert digest(WEIGHTS / "redrawn-99168.npz") == probes["checkpoint_sha256"]["redrawn99168"]
    for n in (107360, 107616):
        assert digest(WEIGHTS / f"adam-{n}.npz") == probes["checkpoint_sha256"][str(n)]
    noise = read(OUT / "noisy-intervention.json")
    assert noise["mix"]["total"] == 367 * 512 and noise["mix"]["active_zero"] == 0
    bg = read(OUT / "noisy-holdout.json")
    assert all(v["n"] == 2048 for v in bg["models"].values())
    for name, filename in [
        ("clean_parent", "adam-107360.npz"),
        ("original", "original-noisy-endpoint.npz"),
        ("zero_distractor_when_no_target", "zero_distractor_when_no_target-noisy-endpoint.npz"),
    ]:
        assert digest(WEIGHTS / filename) == bg["checkpoints"][name]
    for split in ("config", "holdout"):
        d = read(OUT / "decoder.json")[split]
        for section in ("single", "overlay", "distinct_speakers"):
            scores = d[section]
            assert set(scores) == {"official", "gain", "binary", "gain_binary"}
            assert len({v["all"]["active"] for v in scores.values()}) == 1
            for s in scores.values():
                assert s["all"]["hits"] <= s["all"]["emitted"] <= s["all"]["active"]
                assert s["all"]["hits"] == s["one"]["hits"] + s["multiple"]["hits"]
                if section == "distinct_speakers":
                    assert s["all"]["active"] == s["multiple"]["active"] > 0
    dense = read(OUT / "noisy-steps.json")
    assert (
        dense["retained_sha256"]
        == dense["replay_sha256"]
        == digest(WEIGHTS.parent / "independent-107727/small-107727.npz")
    )
    assert [row["step"] for row in dense["rows"]] == list(range(107360, 107728))
    original = [r["arms"]["original"] for r in dense["rows"]]

    def first(pred):
        return 107360 + next(i for i, v in enumerate(original) if pred(v))

    assert first(lambda r: r["no_source"] > 0) == 107403
    assert first(lambda r: r["minus20"] > r["active"] / 2) == 107418
    assert all(r["minus20"] > r["active"] / 2 for r in original[58:])
    assert first(lambda r: r["no_source"] == r["active"]) == 107719
    for name, archive in [
        ("decoder", "decoder-stream-rows"),
        ("small-matched-streams", "small-stream-rows"),
    ]:
        recorded = read(OUT / (name + ".json"))
        with np.load(OUT / (archive + ".npz")) as frames:
            for split in ("config", "holdout"):

                def data(key):
                    return frames[split + "_" + key]

                overlay = data("overlay")
                sections = {
                    "single": ~overlay,
                    "overlay": overlay,
                    "distinct_speakers": overlay & data("distinct_speakers"),
                }
                sections.update(
                    {k: overlay & (data("geometry") == k) for k in np.unique(data("geometry"))}
                )
                for section, select in sections.items():
                    summary = (
                        recorded[split].get(section) or recorded[split]["overlay_by_geometry"][section]
                    )
                    truth = data("truth")[select]
                    active = np.isfinite(truth).any(1)
                    quiet = data("quiet")[select]
                    for variant, prob_name, binary in [
                        ("official", "raw", False),
                        ("gain", "gain", False),
                        ("binary", "raw", True),
                        ("gain_binary", "gain", True),
                    ]:
                        pr = data(prob_name)[select]
                        np.testing.assert_allclose(pr.sum(1), 1, atol=2e-6)
                        emit = pr[:, :37].sum(1) > pr[:, 37] if binary else pr.argmax(1) != 37
                        angle = pr[:, :37].argmax(1) * 10 - 180
                        hit = (np.abs((angle[:, None] - truth + 180) % 360 - 180) <= 10).any(1) & emit
                        target = summary[variant]
                        assert (
                            target["all"]["active"],
                            target["all"]["emitted"],
                            target["all"]["hits"],
                            target["false_alarms"],
                        ) == (active.sum(), (emit & active).sum(), hit.sum(), (emit & quiet).sum())
    report = {}
    for key, folder, file in [
        ("retained_107727", OLD, None),
        ("compact_distill", OUT / "real", "compact_distill-5120.npz"),
        ("native_curriculum", OUT / "native-real", "native-curriculum-6144.npz"),
        ("microphone_frame", OUT / "frame-real", "microphone_frame-curriculum-6144.npz"),
        ("spatial_feature", OUT / "spatial-real", "spatial-feature-5120.npz"),
        ("spatial_readout", OUT / "readout-real", "yaw_ce-5120.npz"),
    ]:
        sha = digest(WEIGHTS / file) if file else None
        res = {s: rsl(folder, s, sha) for s in ("dev", "test")}
        res["locata"] = locata(folder, sha)
        for k, record in res.items():
            delta = np.abs(np.array(record["macro"]) - PAPER[k])
            record["abs_delta"] = delta.tolist()
            record["within_numeric_tolerance"] = (delta <= [1.0, 2.0]).tolist()
        report[key] = res
    (OUT / "real-comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps({k: {s: r["macro"] for s, r in rows.items()} for k, rows in report.items()}, indent=2)
    )


if __name__ == "__main__":
    run()
