"""Check the storage-saving training downmix against the Beyond DER arithmetic mean on every original test sample."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from evaluation.io import digest
from scripts.acquire_aishell4_training import mix


def check(directory):
    receipt = directory / "receipt.json"
    original = json.loads(receipt.read_text())
    files = [r for r in original["files"] if r["file"].startswith("test/wav/")]
    if len(files)!=20:
        raise ValueError("Expected complete original AISHELL-4 test roster")
    rows = {}
    for r in files:
        source = directory / r["file"]
        with tempfile.TemporaryDirectory() as tmp, source.open("rb") as raw:
            meta = mix(SimpleNamespace(name=r["file"],size=source.stat().st_size),raw,Path(tmp),r)
            pcm = hashlib.sha256()
            with sf.SoundFile(source) as eight, sf.SoundFile(Path(tmp)/source.name) as mono:
                for block in eight.blocks(blocksize=131072,dtype="float32",always_2d=True):
                    expected = torch.as_tensor(block).mean(dim=1).numpy()
                    restored = mono.read(len(block),dtype="float32")
                    if not np.array_equal(expected,restored):
                        raise ValueError(f"Native tensor mean and decoded downmix differ in {source.name}")
                    pcm.update(restored.astype("<f4",copy=False).tobytes())
            if meta["frames"]!=r["frames"] or meta["original_sha256"]!=r["sha256"]:
                raise ValueError(f"Original recording clock changed: {source.name}")
            rows[source.stem]=dict(**meta,float32le_pcm_sha256=pcm.hexdigest())
            print(source.stem,meta["frames"],flush=True)
    return dict(official_test_receipt_sha256=digest(receipt), input_channels=8, torch_version=str(torch.__version__),
                frames_total=sum(r["frames"] for r in rows.values()),frames_with_different_downmix=0,meetings=rows,
                scope="Preprocessing comparison only. Test recordings stayed outside the training directory.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    result=check(a.directory)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
