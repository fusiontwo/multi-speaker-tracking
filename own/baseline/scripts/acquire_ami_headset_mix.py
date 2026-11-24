"""Fetch the pinned public AMI test headset mixtures and verify their lossless storage."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf

from scripts.acquire_aishell4_test import acquire

REPO = "diarizers-community/ami"
REVISION = "8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "manifest", type=Path, help="Verified AMI headset receipt from docs/rebuild"
    )
    a = p.parse_args()
    expected = {r["session"]: r for r in json.loads(a.manifest.read_text())}
    a.out.mkdir(exist_ok=True, parents=True)
    missing = set()
    for sid, r in expected.items():
        target = a.out / (sid + ".flac")
        if target.exists():
            with target.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != r["flac_sha256"]:
                    raise ValueError(f"Existing local file differs: {target}")
        else:
            missing.add(sid)
    if not missing:
        return
    response = requests.get(
        f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}",
        params={"blobs": "true"},
        timeout=30,
    )
    response.raise_for_status()
    metadata = response.json()
    shards = [m for m in metadata["siblings"] if m["rfilename"].startswith("ihm/test-")]
    if metadata["sha"] != REVISION or len(shards) != 3:
        raise ValueError("Unexpected publisher revision or split")
    if shutil.disk_usage(a.out).free < max(r["size"] for r in shards) + sum(
        expected[s]["frames"] * 2 for s in missing
    ):
        raise OSError(
            "Insufficient space for one compressed shard and decoded test recordings"
        )
    for part in shards:
        with tempfile.TemporaryDirectory(dir=a.out) as scratch:
            scratch = Path(scratch)
            acquire(part, scratch, repo=REPO, revision=REVISION)
            for batch in pq.ParquetFile(scratch / part["rfilename"]).iter_batches(
                batch_size=1, columns=["audio"]
            ):
                data = batch.to_pylist()[0]["audio"]
                name = Path(data["path"]).name
                if not name.endswith(".Mix-Headset.wav"):
                    raise ValueError(name)
                sid = name.split(".")[0]
                if sid not in missing:
                    continue
                raw = data["bytes"]
                if hashlib.sha256(raw).hexdigest() != expected[sid]["wav_sha256"]:
                    raise ValueError(name)
                samples, sr = sf.read(io.BytesIO(raw), dtype="int16")
                temp = scratch / "recording.flac"
                sf.write(temp, samples, sr, subtype="PCM_16")
                decoded, rate = sf.read(temp, dtype="int16")
                if rate != 16000 or sr != rate or not np.array_equal(decoded, samples):
                    raise ValueError(sid)
                dest = a.out / (sid + ".flac")
                os.link(temp, dest)
                temp.unlink()
                missing.remove(sid)
    if missing:
        raise ValueError(f"Missing sessions: {sorted(missing)}")


if __name__ == "__main__":
    main()
