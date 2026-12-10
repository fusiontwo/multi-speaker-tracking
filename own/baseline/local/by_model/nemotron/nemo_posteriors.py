"""Find sustained changes of the leading speaker in two cached AMI posterior sequences."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[3]
RESULTS = BASE / "audit/protocol-recovery-20261211"


def main():
    uid = "TS3003c"
    comparison = json.loads((RESULTS / "nemotron-protocol.json").read_bytes())["ami_divergence"]
    predictions, receipts = [], []
    for directory, mapping in zip(comparison["comparison"], comparison["speaker_maps"], strict=True):
        root = BASE / ".artifacts/outputs" / directory
        source = root / "predictions.pt"
        with source.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        saved = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        meta = saved["metadata"]
        assert meta["chunk_len"] == 3 and meta["chunk_right_context"] == 1
        index = meta["recording_ids"].index(uid)
        manifest = list(map(json.loads, (root / "audio.jsonl").read_bytes().splitlines()))
        row = next(r for r in manifest if Path(r["audio_filepath"]).stem == uid)
        hop = int(meta["output_subsampling_factor"]) / 100
        frames = int(np.ceil(row["duration"] / hop))
        raw = saved["predictions"][index][0, :frames].float().numpy()
        assert len(raw) == frames and np.isfinite(raw).all() and raw.min() >= 0 and raw.max() <= 1
        labels = [mapping.get(f"speaker_{i}", f"unmapped_{i}") for i in range(raw.shape[1])]
        order = np.argsort(labels)
        ordered = [labels[i] for i in order]
        predictions.append(raw[:, order])
        receipts.append(
            dict(
                run=directory,
                sha256=digest,
                output_hop_s=hop,
                duration_s=row["duration"],
                frame_labels=ordered,
                real_frames=frames,
            )
        )
    left, right = predictions
    assert left.shape == right.shape and receipts[0]["frame_labels"] == receipts[1]["frame_labels"]
    assert receipts[0]["output_hop_s"] == receipts[1]["output_hop_s"]
    hop = receipts[0]["output_hop_s"]
    mask = (left.max(1) >= 0.5) & (right.max(1) >= 0.5) & (left.argmax(1) != right.argmax(1))
    intervals = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)
    labels = receipts[0]["frame_labels"]

    def event(start, stop):
        return dict(
            start_s=float(start * hop),
            end_s=float(stop * hop),
            leaders=[labels[int(p[start].argmax())] for p in predictions],
            max_posteriors=[float(p[start].max()) for p in predictions],
        )

    sustained = [event(a, b) for a, b in intervals if (b - a) * hop >= 1]
    out = dict(
        recording=uid,
        receipts=receipts,
        first=event(*intervals[0]) if len(intervals) else None,
        first_sustained=sustained[0] if sustained else None,
        total_disagreement_s=float(mask.sum() * hop),
        decision="Different leading reference-mapped slots while both runs' maximum posterior is at least 0.5. Interval uses raw network posteriors prior to RTTM postprocessing; duration excludes batch padding.",
    )
    (RESULTS / "nemotron-ami-posterior.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
