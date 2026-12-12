"""Rebuild the RSL VAD-by-emission contingency table and recording-macro scores from saved predictions."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "audit"


def replay(output):
    result = {}
    for split in ("dev", "test"):
        latest = ROOT / "ivan-20261212"
        public = json.loads((latest / f"phase-rsl-{split}.json").read_bytes())
        with np.load(
            ROOT / "protocol-recovery-20261211" / f"rsl-{split}-scoring.npz"
        ) as z:
            names = z["recording_names"].astype(str)
            sizes, angles, packets = (
                z["recording_frames"],
                z["azimuth_deg"],
                z["active_packets"],
            )
            pc = (
                np.load(latest / "phase-rsl-dev-decisions.npy")
                if split == "dev"
                else z["classes"][:, 1]
            )
        off = 0
        counts = Counter()
        scores = defaultdict(list)
        path = output / f"rsl-{split}-frames.csv.gz"
        with (
            path.open("wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz,
            io.TextIOWrapper(gz, newline="") as f,
        ):
            writer = csv.writer(f)
            writer.writerow(
                (
                    "recording",
                    "frame_start_ms",
                    "vad_active_packets_of_25",
                    "class",
                    "azimuth_reference",
                    "angular_error_if_emitted",
                )
            )
            for name, n, angle in zip(names, sizes, angles, strict=True):
                cls = pc[off : off + n]
                vad = packets[off : off + n] >= 17
                emit = cls != 37
                if split == "test":
                    receipt = public["recordings"][Path(name).name]
                    if (
                        hashlib.sha256(cls.astype("u1").tobytes()).hexdigest()
                        != receipt["prediction_classes_sha256"]
                    ):
                        raise ValueError(f"Saved predictions differ for {name}")
                err = np.abs((cls.astype(int) * 10 - 180 - angle + 180) % 360 - 180)
                for mask, key in ((emit, "model"), (vad & emit, "intersection")):
                    if mask.any():
                        scores[key].append(
                            (err[mask].mean(), 100 * (err[mask] <= 10).mean())
                        )
                for i in range(n):
                    counts[f"vad_{int(vad[i])}_emit_{int(emit[i])}"] += 1
                    writer.writerow(
                        (
                            name,
                            250 * i,
                            packets[off + i],
                            cls[i],
                            angle,
                            err[i] if emit[i] else "",
                        )
                    )
                off += n
        assert off == len(pc) == len(packets)
        macro = {k: np.mean(v, axis=0).tolist() for k, v in scores.items()}
        expected = public if split == "dev" else public["summary"]["model"]
        np.testing.assert_allclose(
            macro["model"], [expected["macro_mae"], expected["macro_acc10"]]
        )
        if split == "test":
            expected = public["summary"]["webRTC_and_model"]
            np.testing.assert_allclose(
                macro["intersection"], [expected["macro_mae"], expected["macro_acc10"]]
            )
        result[split] = dict(counts=dict(counts), local_macro=macro)
    (output / "rsl-masks.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    replay(p.parse_args().output)
