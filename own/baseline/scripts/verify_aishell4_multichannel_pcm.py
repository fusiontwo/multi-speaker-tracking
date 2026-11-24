"""Decode all eight missing publisher-repository files and hash native and downmixed samples."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import requests
import soundfile as sf

from evaluation.io import digest
from scripts.verify_aishell4_archive_members import streaminfo


def verify_wave(directory, sid, row):
    folder = directory / "train_M"
    previous = json.loads((folder / (sid + ".json")).read_text())
    if previous["original_sha256"] != row["sha256"] or previous["mono_sha256"] != digest(folder / (sid + ".flac")):
        raise ValueError(f"Unverified stored training input for {sid}")
    with tempfile.TemporaryFile(dir=folder) as source, requests.get(row["url"], stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        compressed = hashlib.sha256()
        for chunk in response.iter_content(1024 ** 2):
            source.write(chunk)
            compressed.update(chunk)
        if source.tell() != row["bytes"] or compressed.hexdigest() != row["sha256"]:
            raise ValueError(f"Incomplete compressed recording: {sid}")
        source.seek(0)
        info = streaminfo(source.read(42))
        source.seek(0)
        native_md5, native_sha, mix = hashlib.md5(), hashlib.sha256(), hashlib.sha256()
        with sf.SoundFile(source) as wave:
            if len(wave) != info["samples"] or len(wave) != previous["frames"]:
                raise ValueError(f"Unexpected sample length: {sid}")
            for block in wave.blocks(blocksize=65536, dtype="int16", always_2d=True):
                data = block.astype("<i2", copy=False).tobytes()
                native_md5.update(data)
                native_sha.update(data)
                mix.update((block.sum(axis=1, dtype=np.int32) * 8192).astype("<i4", copy=False).tobytes())
    if native_md5.hexdigest() != info["pcm_md5"] or mix.hexdigest() != previous["mono_int32le_sha256"]:
        raise ValueError(f"Decoded PCM integrity failure: {sid}")
    print(sid, info["samples"], flush=True)
    return dict(original_flac_sha256=compressed.hexdigest(), flac_streaminfo=info, native_pcm_sha256=native_sha.hexdigest(),
                mono_pcm_sha256=mix.hexdigest(), mono_file_sha256=previous["mono_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "directory", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text())
    ids = sorted(s for s, entry in catalog.items() if not entry["author_lfs"])
    if len(ids) != 8 or any(not catalog[s]["path"].startswith("train_M/wav/") for s in ids):
        raise ValueError("Unexpected supplementary training roster")
    with ThreadPoolExecutor(2) as pool:
        rows = dict(zip(ids, pool.map(lambda s: verify_wave(args.directory, s, catalog[s]), ids), strict=True))
    with args.output.open("x") as f:
        json.dump(dict(catalog_sha256=digest(args.catalog), recordings=rows), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
