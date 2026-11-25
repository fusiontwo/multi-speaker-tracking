"""Compare estimated counts and pooled DER on the same registered development meetings."""
import argparse
import json
import math
from pathlib import Path

from common.file_hash import sha256_file
from scripts.score_beyond_joint_dev import count_group, score


def compare(inputs):
    reference = None
    out = {}
    for label, folder, epoch in inputs:
        if label in out:
            raise ValueError(f"Duplicate checkpoint label {label}")
        epoch = int(epoch)
        folder = Path(folder)
        report = score(folder, count_groups=True, epoch=epoch)
        path = folder / f"validation_{epoch:03}.json"
        rows = json.loads(path.read_text())
        by_id = {(r["dataset"], r["session"]): r for r in rows}
        if reference is None:
            reference = {uid: by_id[uid] for uid in by_id if uid[0] in {"voxconverse", "ami-mix"}}
            if len(reference) != 59:
                raise ValueError("Expected the registered 18 AMI and 41 VoxConverse development meetings")
        common = []
        for uid, gold in reference.items():
            row = by_id[uid]
            # Hypothesis boundaries subdivide the same reference speaker-time before summation.
            if not math.isclose(row["reference_speaker_seconds"], gold["reference_speaker_seconds"],
                                rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Changed scored reference duration {label}/{uid}")
            for key in ("reference_count", "scored_uem", "collar_seconds", "skip_overlap"):
                if row[key] != gold[key]:
                    raise ValueError(f"Changed development reference {label}/{uid}/{key}")
            common.append(row)
        crowded = [r for r in common if 5 <= r["reference_count"] <= 8]
        out[label] = dict(all_development=report["all_domains"], common_dev=count_group(common),
                          common_crowded=count_group(crowded), epoch=epoch, updates=report["updates"],
                          weights_sha256=report["files_sha256"][f"epoch_{epoch:03}.pt"],
                          validation_sha256=sha256_file(path), provenance_sha256=sha256_file(folder / "provenance.json"),
                          validation_path=str(path), initialization_sha256=report["initialization_sha256"])
    return dict(common_meetings=sorted("/".join(uid) for uid in reference), checkpoints=out,
                scope="Development only. Fixed references and UEM across checkpoints. Counts are estimated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", nargs=3, action="append", required=True, metavar=("LABEL","DIR","EPOCH"))
    args = parser.parse_args()
    result = compare(args.checkpoint)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    for key, val in result["checkpoints"].items():
        print(key, val["common_dev"]["DER_percent"], val["common_crowded"]["estimated_counts"])
