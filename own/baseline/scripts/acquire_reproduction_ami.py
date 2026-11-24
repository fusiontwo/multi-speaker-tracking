"""Fetch all 16 AMI original microphone WAVs and compare their PCM to registered lossless copies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import requests
import soundfile as sf
import numpy as np
from evaluation.io import digest
from evaluation.rebuild.benchmark import registered_ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("--microphone", choices=["sdm","mix-headset"], default="sdm")
    a = p.parse_args()
    if a.microphone == "mix-headset":
        originals = json.loads(Path("docs/rebuild/ami_ihm.json").read_text())
        receipts = [dict(session=r["session"],source=r["official"],original_sha256=r["wav_sha256"],
                         local=str(Path("data_external/ami_ihm")/(r["session"]+".flac")),local_sha256=r["flac_sha256"]) for r in originals]
    else:
        receipts = json.loads(Path("docs/rebuild/ami_sdm.json").read_text())
    if {r["session"] for r in receipts} != registered_ids("ami"):
        raise ValueError("Wrong roster")
    a.output.mkdir(parents=True, exist_ok=True)

    def acquire(row):
        sid = row["session"]
        path = a.output / (sid + ".wav")
        if not path.exists():
            temp = path.with_suffix(".partial")
            with requests.get(row["source"], stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                with temp.open("wb") as out:
                    for block in response.iter_content(1 << 20):
                        out.write(block)
            if digest(temp) != row["original_sha256"]:
                raise ValueError(f"{sid} original WAV hash mismatch")
            temp.replace(path)
        if digest(path) != row["original_sha256"]:
            raise ValueError(path)
        local = Path(row["local"])
        same = None
        if local.exists():
            if digest(local) != row["local_sha256"]:
                raise ValueError(local)
            with sf.SoundFile(path) as original, sf.SoundFile(local) as copy:
                same = (
                    original.samplerate == copy.samplerate
                    and original.frames == copy.frames
                    and all(
                        np.array_equal(block, copy.read(len(block), dtype="int16"))
                        for block in original.blocks(blocksize=1 << 18, dtype="int16")
                    )
                )
            if not same:
                raise ValueError(f"{sid}: different decoded samples")
        return sid, dict(
            url=row["source"],
            sha256=row["original_sha256"],
            lossless_samples_match=same,
        )

    with ThreadPoolExecutor(3) as pool:
        rows = dict(pool.map(acquire, receipts))
    a.audit.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
