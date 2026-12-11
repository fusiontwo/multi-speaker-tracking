"""Replay recorded frame decisions, validate calibration, and optionally test the audio-only CLI on real PCM."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reference import BASE, OUT, WEIGHTS, save
from phase_acoustic_study import fit
from phase_real_system import OLD, recordings, report


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def smoke():
    wav, xyz, *_ = next(recordings("test"))
    n = min(len(wav), 193)
    with tempfile.TemporaryDirectory() as folder:
        p = Path(folder)
        wavfile.write(p / "input.wav", 16000, wav[:n].reshape(-1, 4))
        (p / "xyz.json").write_text(json.dumps(xyz.tolist()))
        matches = {}
        for model in ("small_physics", "physics", "release_physics"):
            subprocess.run(
                [
                    sys.executable,
                    "-IB",
                    Path(__file__).with_name("phase_system.py"),
                    p / "input.wav",
                    p / "xyz.json",
                    p / "out.json",
                    "--model",
                    model,
                ],
                check=True,
            )
            rows = json.loads((p / "out.json").read_bytes())["frames"]
            with np.load(OUT / "system-test.npz") as f:
                expected = [
                    (10 * a[:k].astype(int)).tolist()
                    for a, k in zip(f[model + "_angles"][:n], f["estimated"][:n], strict=True)
                ]
            assert [r["directions_deg"] for r in rows] == expected
            matches[model] = n
    return dict(
        frames=n,
        counts=np.bincount([r["count"] for r in rows], minlength=3).tolist(),
        exact_matches=matches,
    )


def input_hashes():
    ring = BASE / ".artifacts/outputs/phasecoder-1p5m-retrain-20261202"
    stored = {
        row["shard"]: row["sha256"]
        for row in (json.loads(line) for line in (ring / "ring-shards.jsonl").read_text().splitlines())
        if "sha256" in row
    }
    shards = {}
    for path in sorted((ring / "rirring").glob("shard-*.npz")):
        h = digest(path)
        assert h == stored[int(path.stem.split("-")[-1])]
        shards[path.name] = h
    return dict(
        rir_shards=shards,
        holdout_rir_sha256=digest(ring / "rir-val.npz"),
        esc50_sha256=digest(ring / "esc50-16k.npz"),
    )


def replay():
    cal = json.loads((OUT / "calibration.json").read_bytes())
    real = json.loads((OUT / "real.json").read_bytes())
    with np.load(OUT / "acoustics-config.npz") as f:
        cfg = fit(dict(f))
        for k in ("presence_threshold", "overlap_threshold"):
            np.testing.assert_allclose(cal[k], cfg[k], atol=1e-7)
        np.testing.assert_allclose(cal["count"]["weights"], cfg["count"]["weights"], atol=1e-5)
    test = {}
    for split in ("dev", "test", "locata"):
        with np.load(OUT / f"system-{split}.npz") as f:
            if split != "locata":
                with np.load(OLD / f"rsl-{split}-scoring.npz") as v:
                    np.testing.assert_array_equal(
                        f["rec"],
                        np.repeat(
                            np.arange(len(v["recording_frames"])), v["recording_frames"].astype(int)
                        ),
                    )
                    np.testing.assert_array_equal(f["quiet"], v["active_packets"] == 0)
                    np.testing.assert_allclose(
                        f["truth"][:, 0],
                        np.where(
                            v["active_packets"] >= 17,
                            np.repeat(v["azimuth_deg"], v["recording_frames"].astype(int)),
                            np.nan,
                        ),
                    )
            pred = f["small_physics_angles"].astype(float) * 10
            if split != "locata":
                tr = f["truth"][:, 0]
                pos = np.isfinite(tr)
                gate = f["estimated"] > 0
                err = abs((pred[:, 0] - tr + 180) % 360 - 180)
                rec = f["rec"]
                records = np.unique(rec[pos])
                sums = np.bincount(rec[pos], weights=err[pos])
                sizes = np.bincount(rec[pos])
                hits = np.bincount(rec[pos], weights=(err[pos] <= 10))
                macro = [
                    np.mean(sums[records] / sizes[records]),
                    100 * np.mean(hits[records] / sizes[records]),
                ]
                np.testing.assert_allclose(macro, real[split]["small_physics"]["gated"]["macro"])
                assert (
                    int((f["quiet"] & gate).sum())
                    == real[split]["small_physics"]["gated"]["false_active"]
                )
            for model in (
                "physics",
                "small",
                "small_physics",
                "release",
                "release_physics",
                "release_gain",
            ):
                result = report(dict(f), f["estimated"], f[model + "_angles"])
                assert result == real[split][model]["gated"]
            test[split] = len(f["rec"])
    ledger = BASE / "evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv"
    with ledger.open() as fp:
        rows = list(csv.DictReader(fp))
    nem = [r for r in rows if "nemotron" in r["model"].lower()]
    frozen = [
        len(rows),
        sum(r["practical_status"] == "PRACTICAL PASS" for r in rows),
        sum(r["strict_status"] == "PASS" for r in rows),
        len(nem),
        sum(r["practical_status"] == "PRACTICAL PASS" for r in nem),
    ]
    assert frozen == [126, 69, 35, 32, 16], frozen
    ordered = json.loads((OUT / "ordered-curve.json").read_bytes())
    scratch = json.loads((OUT / "scratch-curve.json").read_bytes())
    assert (
        ordered["history"][0]["arms"]["ordered"]["panels"]
        == scratch["history"][0]["arms"]["reference"]["panels"]
    )
    fresh = json.loads((OUT / "fresh-rooms.json").read_bytes())
    assert fresh["calibration_sha256"] == digest(OUT / "calibration.json")
    assert not (set(fresh["speakers"]) & set(fresh["excluded_stream_speakers"]))
    with np.load(OUT / "acoustics-fresh.npz") as raw:
        assert sorted(np.unique(raw["rec"]).tolist()) == fresh["room_ids"] and len(raw["rec"]) == 1344
    return dict(
        frames=test,
        frozen_ledger_counts=frozen,
        ledger_sha256=digest(ledger),
        weights={p.name: digest(p) for p in sorted(WEIGHTS.glob("*.npz"))},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--write", action="store_true", help="Refresh the verified receipt after a full waveform check"
    )
    p.add_argument(
        "--verify-inputs",
        action="store_true",
        help="Also hash the installed training RIRs and ESC corpus",
    )
    a = p.parse_args()
    if a.write and not a.smoke:
        p.error("--write requires --smoke")
    check = replay()
    if a.write or a.verify_inputs:
        check.update(input_hashes())
    if a.smoke:
        check["waveform_cli"] = smoke()
    if a.write:
        save("verification.json", check)
    else:
        expected = json.loads((OUT / "verification.json").read_bytes())
        for key, value in check.items():
            assert expected[key] == value, key
    print(
        "Verified",
        check["frames"],
        "and",
        len(check["weights"]),
        "checkpoints.",
        check.get("waveform_cli", ""),
    )
