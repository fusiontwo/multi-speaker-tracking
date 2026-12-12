"""Prepare a requested range of compact RIR blocks and independently verify all consumed bytes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_shuffle_train import read_block
from phase_room_cache import content_hash, cached_block, unpack

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("first", type=int)
    p.add_argument("count", type=int)
    p.add_argument("--receipt", type=Path, required=True)
    a = p.parse_args()
    if a.count < 1 or a.first < 0 or a.first + a.count > 23438:
        p.error("Expected blocks in the first full RIR cycle")
    sys.path[:] = [v for v in sys.path if "followup-20261205" not in v]
    rows = []
    with ProcessPoolExecutor(
        4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i in range(a.first, a.first + a.count):
            t = time.monotonic()
            data, proof = cached_block(i, a.cache, lambda: read_block(i, pool))
            path = a.cache / f"block-{i}.npz"
            restored = unpack(path)
            assert content_hash(data) == content_hash(restored)
            rows.append(
                dict(
                    block=i,
                    rooms=len(data),
                    bytes=path.stat().st_size,
                    content_sha256=content_hash(data),
                    elapsed_s=time.monotonic() - t,
                    **{k: v for k, v in proof.items() if k not in ("block", "bytes")},
                )
            )
    a.receipt.write_text(json.dumps(rows, indent=1) + "\n")
