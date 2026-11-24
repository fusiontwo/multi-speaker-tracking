"""Acquire both AMI reference conventions and the independent official headset development split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf

from evaluation.io import digest
from scripts.acquire_aishell4_test import acquire
from scripts.acquire_ami_headset_mix import REPO, REVISION
from scripts.audit_ami_references import REPOSITORY, REVISION as REFERENCE_REV


def annotations(directory):
    url = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{REFERENCE_REV}"
    response = requests.get(url, params={"recursive": 1}, timeout=30)
    response.raise_for_status()
    tree = response.json()
    if tree["truncated"] or tree["sha"] != REFERENCE_REV:
        # The endpoint can also return the underlying tree SHA for a commit.
        commit = requests.get(f"https://api.github.com/repos/{REPOSITORY}/git/commits/{REFERENCE_REV}", timeout=30)
        commit.raise_for_status()
        if tree["truncated"] or tree["sha"] != commit.json()["tree"]["sha"]:
            raise ValueError("Incomplete annotation tree")
    entries = {r["path"]: r["sha"] for r in tree["tree"] if r["type"] == "blob"}

    def download(name):
        result = requests.get(f"https://raw.githubusercontent.com/{REPOSITORY}/{REFERENCE_REV}/{name}", timeout=30)
        result.raise_for_status()
        data = result.content
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != entries[name]:
            raise ValueError(name)
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Local reference changed: {path}")
        path.write_bytes(data)
        return name, digest(path)

    rosters = {}
    sources = {}
    for split, count in [("dev", 18), ("test", 16)]:
        names = []
        for prefix, suffix in [("only_words/rttms", ".rttm"), ("word_and_vocalsounds/rttms", ".rttm"), ("uems", ".uem")]:
            subset = sorted(k for k in entries if k.startswith(f"{prefix}/{split}/") and k.endswith(suffix))
            sessions = sorted(Path(k).stem for k in subset)
            if len(sessions) != count or sessions != rosters.setdefault(split, sessions):
                raise ValueError(f"AMI {split} reference rosters differ")
            names.extend(subset)
        with ThreadPoolExecutor(4) as pool:
            sources.update(dict(pool.map(download, names)))
        (directory / f"{split}.json").write_text(json.dumps({"sessions": rosters[split]}, indent=2))
    return rosters, sources


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("receipt", type=Path)
    a = p.parse_args()
    a.directory.mkdir(parents=True, exist_ok=True)
    rosters, refs = annotations(a.directory)
    result = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}", params={"blobs": "true"}, timeout=30)
    result.raise_for_status()
    snapshot = result.json()
    parts = [s for s in snapshot["siblings"] if s["rfilename"].startswith("ihm/validation-")]
    if snapshot["sha"] != REVISION or len(parts) != 3:
        raise ValueError("Incorrect development audio snapshot")
    folder = a.directory / "audio"
    folder.mkdir(exist_ok=True)
    receipts = {}
    audio = {}
    for part in parts:
        with TemporaryDirectory(dir=a.directory) as temporary:
            scratch = Path(temporary)
            receipts[part["rfilename"]] = acquire(part, scratch, repo=REPO, revision=REVISION)
            for batch in pq.ParquetFile(scratch / part["rfilename"]).iter_batches(batch_size=1, columns=["audio"]):
                row = batch.to_pylist()[0]["audio"]
                name = Path(row["path"]).name
                sid = name.removesuffix(".Mix-Headset.wav")
                if sid == name or sid in audio or sid not in rosters["dev"] or sid in rosters["test"]:
                    raise ValueError(f"Unexpected microphone or session: {name}")
                wav = row["bytes"]
                samples, rate = sf.read(io.BytesIO(wav), dtype="int16")
                dest = folder / f"{sid}.flac"
                if samples.ndim != 1 or rate != 16000:
                    raise ValueError(name)
                if not dest.exists():
                    tmp = scratch / f"{sid}.flac"
                    sf.write(tmp, samples, rate, subtype="PCM_16")
                    tmp.replace(dest)
                recovered, rate = sf.read(dest, dtype="int16")
                if rate != 16000 or not np.array_equal(samples, recovered):
                    raise ValueError("Headset FLAC did not preserve PCM")
                audio[sid] = dict(frames=len(samples), path=str(dest), wav_sha256=hashlib.sha256(wav).hexdigest(),
                                  flac_sha256=digest(dest), shard=part["rfilename"])
                print(sid, flush=True)
    if set(audio) != set(rosters["dev"]):
        raise ValueError("Incomplete original AMI development split")
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(dict(rosters=rosters, reference_revision=REFERENCE_REV, reference_sha256=refs,
        audio_revision=REVISION, shards=receipts, audio=audio), indent=2) + "\n")


if __name__ == "__main__":
    main()
