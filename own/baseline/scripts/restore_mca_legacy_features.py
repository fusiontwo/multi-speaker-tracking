"""Restore one original LibriCSS MCA feature cache without modifying its historical receipts."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from baselines.mca_dcf_ds.adaptation_session_features import prepare_recording
from evaluation.io import digest, read_jsonl

ROOT = Path("results/metrics")
FEATURES = ROOT / "mca_session_enrolled_features"


def restore(split, label, verify_only=False):
    folder = FEATURES / split / label
    summary = json.loads((folder / "summary.json").read_text())
    protocol = folder / "protocol.json"
    manifest = folder / "mixtures.jsonl"
    if digest(protocol) != summary["protocol_sha256"] or digest(manifest) != summary["manifest_sha256"]:
        raise ValueError(f"Changed setup or mixture ledger in {folder}")
    expected = {f"{r['mixture_id']:05d}": r["features_sha256"] for r in read_jsonl(manifest) if r["status"] == "completed"}
    if len(expected) != summary["expected_mixtures"]:
        raise ValueError(f"Incomplete original feature manifest in {folder}")
    for path, sha in json.loads(protocol.read_text())["source_hashes"].items():
        if digest(path) != sha:
            raise ValueError(f"Changed reconstruction input: {path}")
    with TemporaryDirectory(dir=FEATURES) as tmp:
        temp = Path(tmp) / "session"
        prepare_recording(ROOT / "mca_adaptation_synthesis" / split / label,
                          ROOT / "nsd_full_cohort" / split / label / "frontend", temp)
        for key, sha in expected.items():
            src = temp / key / "features.npz"
            if digest(src) != sha:
                raise ValueError(f"Restoration differs from original: {src}")
        if not verify_only:
            for key, sha in expected.items():
                dest = folder / key / "features.npz"
                if dest.exists():
                    if digest(dest) != sha:
                        raise ValueError(f"Unexpected existing features in {dest}")
                else:
                    os.link(temp / key / "features.npz", dest)
    return len(expected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("index", help="Three-digit original recording directory")
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    if not (len(a.index) == 3 and a.index.isascii() and a.index.isdigit()):
        p.error("Use a three-digit recording index")
    print("Verified feature bundles:", restore(a.split, a.index, a.verify_only))
