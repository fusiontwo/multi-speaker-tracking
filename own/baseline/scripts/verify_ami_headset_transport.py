"""Verify the 16 headset mixes sample-for-sample via a separately published WAV distribution."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

from common.file_hash import sha256_file
from scripts.acquire_aishell4_test import acquire

REPO = "FluidInference/ami-corpus-mirror"
REV = "722d8891643e1e4dc62cfd0d198fa05a1646c3cc"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    response = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}",
                            params={"blobs": "true"}, timeout=30)
    response.raise_for_status()
    metadata = response.json()
    assets = {item["rfilename"]:item for item in metadata["siblings"] if item["rfilename"].endswith(".Mix-Headset.wav")}
    roster = json.loads(args.manifest.read_text())
    expected = {name+letter for name in ("EN2002","ES2004","IS1009","TS3003") for letter in "abcd"}
    if (metadata["sha"] != REV or {r["session"] for r in roster} != expected or len(roster) != 16
            or set(assets) != {f"sdm/{s}.Mix-Headset.wav" for s in expected}):
        raise ValueError("Headset distribution or AMI evaluation roster differs")
    rows = {}
    for item in roster:
        sid = item["session"]
        source = assets[f"sdm/{sid}.Mix-Headset.wav"]
        local = Path(item["file"])
        if source["lfs"]["sha256"] != item["wav_sha256"] or sha256_file(local) != item["flac_sha256"]:
            raise ValueError(f"Local or remote release changed: {sid}")
        with tempfile.TemporaryDirectory(dir=".runtime") as tmp:
            wav = Path(tmp) / "mix.wav"
            acquired = acquire(source, Path(tmp), repo=REPO, revision=REV, local_name=wav.name)
            with sf.SoundFile(wav) as upstream, sf.SoundFile(local) as lossless:
                if (upstream.samplerate, upstream.channels, len(upstream)) != (16000,1,item["frames"]) or (
                    lossless.samplerate, lossless.channels, len(lossless)) != (16000,1,item["frames"]):
                    raise ValueError(f"Unmatched headset mix clock: {sid}")
                pcm = hashlib.sha256()
                for audio in upstream.blocks(blocksize=1<<20, dtype="int16"):
                    if not np.array_equal(audio, lossless.read(len(audio), dtype="int16")):
                        raise ValueError(f"Changed samples: {sid}")
                    pcm.update(audio.astype("<i2",copy=False).tobytes())
        rows[sid] = dict(frames=item["frames"], canonical_url=item["official"], local_flac_sha256=item["flac_sha256"],
                         mirror_path=source["rfilename"], wav_sha256=acquired["sha256"], pcm_int16_le_sha256=pcm.hexdigest())
        print(sid, item["frames"], pcm.hexdigest(), flush=True)
    obj = dict(repository=REPO, revision=REV, registration_sha256=sha256_file(args.manifest), sources=rows,
               recordings=len(rows), samples=sum(x["frames"] for x in rows.values()), samplerate=16000)
    with args.output.open("x") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
