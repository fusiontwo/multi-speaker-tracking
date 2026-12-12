"""Check published frame decisions and paper counts without source audio, a GPU or archived runs."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "audit/protocol-recovery-20261211"
RUN = Path(__file__).resolve().parent / "training_runs/independent-107727"


def read(path):
    return json.loads(path.read_bytes())


def verify_rsl(report, split, digest):
    with (
        np.load(AUDIT / f"rsl-{split}-scoring.npz") as data,
        np.load(AUDIT / f"small-{split}-classes.npz") as small,
    ):
        assert str(small["checkpoint_sha256"]) == digest
        sizes = data["recording_frames"].astype(int)
        assert len(set(data["recording_names"])) == len(sizes) == (25919 if split == "dev" else 80)
        expected = np.repeat(data["azimuth_deg"], sizes)
        boundaries = np.r_[0, sizes.cumsum()[:-1]]
        mask = data["active_packets"] >= 17
        assert mask.sum() == (160746 if split == "dev" else 13135)
        for model, classes in [("6M", data["classes"]), ("small_107727", small["classes"])]:
            direction, native = classes.T.astype(int)
            assert len(direction) == len(expected) and ((direction >= 0) & (direction <= 36)).all()
            error = np.abs((10 * direction - 180 - expected + 180) % 360 - 180)
            for key, weight in [
                ("gi_known_count_250ms", mask),
                ("model_emitted", native != 37),
                ("emitted_and_webrtc", mask & (native != 37)),
                ("gi_native_active_hops_with_held_250ms_direction", data["active_native_hops"]),
            ]:
                reference = report[split][model][key]
                counts = np.add.reduceat(weight.astype(int), boundaries)
                nonempty = counts > 0
                assert reference["units"] == counts.sum() and reference["recordings"] == nonempty.sum()
                for metric, values in [("mae", error), ("acc10", 100 * (error <= 10))]:
                    if not nonempty.any():
                        assert (
                            reference["macro_" + metric] is None
                            and reference["pooled_" + metric] is None
                        )
                        continue
                    by_record = np.add.reduceat(weight * values, boundaries)
                    np.testing.assert_allclose(
                        reference["macro_" + metric],
                        np.mean(by_record[nonempty] / counts[nonempty]),
                        atol=1e-10,
                    )
                    np.testing.assert_allclose(
                        reference["pooled_" + metric], by_record.sum() / counts.sum(), atol=1e-10
                    )


def verify_locata(report):
    frames = read(AUDIT / "locata-failure.json")
    rejected = near = 0
    totals = {
        mode: dict(active=0, emitted=0, hits=0, sources=0, source_hits=0, directions=0, quiet_fp=0)
        for mode in ("raw", "binary_gain", "external_count")
    }
    with np.load(AUDIT / "locata-heads.npz") as heads, np.load(AUDIT / "locata-gain.npz") as gains:
        for name in frames["files"]:
            tag = name.replace("/", "-")
            raw = heads[tag + "__azimuth"]
            for head in ("azimuth", "distance", "elevation"):
                np.testing.assert_allclose(
                    softmax(heads[tag + "__" + head + "_logits"], axis=1),
                    heads[tag + "__" + head],
                    rtol=2e-5,
                    atol=2e-6,
                )
            fraction = heads[tag + "__source_vad_fraction"]
            truths = heads[tag + "__truth_degrees"]
            gain = gains[tag]
            for i in range(len(raw)):
                truth = truths[i, fraction[i] >= 2 / 3]
                active = len(truth) > 0 and np.isfinite(truth).all()

                def distances(angles):
                    return np.abs((np.asarray(angles)[:, None] - truth[None, :] + 180) % 360 - 180)

                forced = 10 * int(raw[i, :37].argmax()) - 180
                if active and raw[i].argmax() == 37:
                    rejected += 1
                    near += int(distances([forced]).min() <= 10)
                # Sort all distinct directional bins and greedily keep circularly separated peaks.
                pool = {}
                for j, score in enumerate(raw[i, :37]):
                    angle = (10 * j) % 360 - 180
                    pool[angle] = max(score, pool.get(angle, -np.inf))
                external = []
                if active:
                    for angle in sorted(pool, key=lambda x: (-pool[x], x)):
                        if all(abs((angle - p + 180) % 360 - 180) > 10 for p in external):
                            external.append(angle)
                            if len(external) == len(truth):
                                break
                for mode, angles in [
                    ("raw", [forced] if raw[i].argmax() != 37 else []),
                    (
                        "binary_gain",
                        [10 * int(gain[i, :37].argmax()) - 180]
                        if gain[i, :37].sum() > gain[i, 37]
                        else [],
                    ),
                    ("external_count", external),
                ]:
                    t = totals[mode]
                    if not fraction[i].any():
                        t["quiet_fp"] += len(angles)
                    if not active:
                        continue
                    t["active"] += 1
                    t["sources"] += len(truth)
                    t["directions"] += len(angles)
                    if angles:
                        distance = distances(angles)
                        selected = distance[linear_sum_assignment(distance)]
                        t["emitted"] += 1
                        t["hits"] += int(selected.mean() <= 10)
                        t["source_hits"] += int((selected <= 10).sum())
    assert (rejected, near) == (448, 345)
    for mode, t in totals.items():
        s = report["locata"]["pooled"]["all"][mode]
        assert t["active"] == s["active"] == 522 and t["sources"] == s["reference_sources"] == 835
        np.testing.assert_allclose(
            [s["coverage_pct"], s["all_active_acc10"]],
            100 * np.array([t["emitted"], t["hits"]]) / t["active"],
        )
        assert s["missed_sources_at10"] == t["sources"] - t["source_hits"]
        assert s["false_positive_sources_at10"] == t["directions"] + t["quiet_fp"] - t["source_hits"]


def main():
    training = read(RUN / "training.json")
    report = read(AUDIT / "metric-recovery.json")
    assert training["parent_steps"] + training["step"] == 107727
    for file, key in [
        ("small-107727.npz", "parameters_sha256"),
        (training["checkpoint"], "checkpoint_sha256"),
    ]:
        assert hashlib.sha256((RUN / file).read_bytes()).hexdigest() == training[key]
    for split in ("dev", "test"):
        verify_rsl(report, split, training["parameters_sha256"])
    verify_locata(report)
    nemo = read(AUDIT / "nemotron-protocol.json")
    cells = nemo["rows"]
    assert len({(c["dataset"], c["latency"]) for c in cells}) == 24
    assert sum(c["numerical"] is True for c in cells) == 18 and sum(c["verified"] for c in cells) == 12
    with (ROOT / "evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv").open() as f:
        ledger = list(csv.DictReader(f))
    assert len(ledger) == 126 and sum(r["practical_status"] == "PRACTICAL PASS" for r in ledger) == 69
    assert sum(r["strict_status"] == "PASS" for r in ledger) == 35
    assert (
        sum(r["model"] == "nemotron" and r["practical_status"] == "PRACTICAL PASS" for r in ledger) == 16
    )
    print(
        "Verified RSL frame and recording metrics, LOCATA outcomes, Small weights, Nemotron cells and frozen ledgers."
    )


if __name__ == "__main__":
    main()
