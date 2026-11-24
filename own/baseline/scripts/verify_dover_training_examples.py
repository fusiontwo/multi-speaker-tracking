"""Check the native AMI overlap trainer's archive roster, labels and executed example counts."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

from common.file_hash import sha256_file


def summarize(work, source):
    network = work / "exp/overlap_1a/tdnn_lstm_1a"
    egs = network / "egs"
    feature_proof = json.loads(source.read_text())
    sessions = feature_proof["sessions"]
    if not feature_proof["training_only"] or len(sessions) != 137:
        raise ValueError("Expected the complete original 137-meeting training split")
    held = (egs / "valid_uttlist").read_text().split()
    training = set(sessions).difference(held)
    if len(held) != len(set(held)) or len(training) != 125 or not set(held) <= sessions.keys():
        raise ValueError("Changed native train/diagnostic split")
    actual_frames = sum(sessions[s]["frames"] for s in training)
    copied = {"utterances": 0, "frames": 0, "examples": 0}
    logs = sorted((egs / "log").glob("get_egs.*.log"))
    for log in logs:
        raw = log.read_text()
        if "# Ended (code 0)" not in raw:
            raise ValueError(f"Unfinished native Kaldi job {log}")
        chunks = re.search(r"Split (\d+) utts, with total length (\d+) frames .* into (\d+) chunks", raw)
        writes = re.search(r"Read (\d+) neural-network training examples, wrote (\d+), (\d+) examples had errors", raw)
        if not chunks or not writes or writes.groups() != (chunks[3], chunks[3], "0"):
            raise ValueError(f"Native example packing failed in {log}")
        for key, value in zip(copied, chunks.groups(), strict=True):
            copied[key] += int(value)
    if (copied["utterances"], copied["frames"]) != (len(training), actual_frames):
        raise ValueError("Native training examples do not cover the 125 retained meetings")
    info = {p.name: p.read_text().strip() for p in (egs / "info").iterdir()}
    durations = (work / "data/train_ovl_whole/utt2dur").read_text().splitlines()
    total_seconds = sum(Decimal(row.split()[1]) for row in durations)
    if abs(total_seconds * 100 - int(info["num_frames"])) > Decimal("0.5"):
        raise ValueError("Native planning estimate differs from the original audio duration")
    archives = sorted(egs.glob("egs.*.ark"))
    if {a.name for a in archives} != {f"egs.{i}.ark" for i in range(1, int(info["num_archives"]) + 1)}:
        raise ValueError("Incomplete native example archives")
    files = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in archives}
    proof = [network / f for f in ("0.raw", "configs/network.xconfig", "configs/vars", "lda.mat", "post_output.vec")]
    return dict(feature_receipt_sha256=sha256_file(source), source_meetings=len(sessions),
                diagnostic_meetings=sorted(held), train_meetings=sorted(training),
                true_feature_frames=feature_proof["frames"], packed_training=copied, archive_info=info,
                packing_logs={p.name: sha256_file(p) for p in logs}, archives=files,
                initialization={str(p.relative_to(network)): sha256_file(p) for p in proof},
                training_schedule={"epochs": 40, "iterations": 120},
                scope="The model hash identifies random initialization after LDA estimation. Example preparation alone contains no trained overlap detector.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "features", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = summarize(args.work, args.features)
    args.out.write_text(json.dumps(result, indent=2)+"\n")
