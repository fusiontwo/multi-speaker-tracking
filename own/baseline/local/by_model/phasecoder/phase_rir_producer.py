"""Feed upcoming B512 scenes through the existing atomic compact-cache protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_compact_ism import fast_room
from phase_room_cache import cached_block, content_hash, unpack
from phase_shuffle_train import ROOM_ORDER, WINDOW, block_at, R


def generate(pool, block):
    ids = ROOM_ORDER[block*32:(block+1)*32].tolist()
    started = time.monotonic()
    scenes = []
    for rid, rec in pool.map(fast_room, ids):
        channels = 3 + rid % 6
        scenes.append((rid, rec["mics"][:channels], rec["srcs"],
                       [rir[:channels] for rir in rec["rirs"]]))
    return scenes, {"generation_s": time.monotonic()-started}


def produce(a):
    os.environ["PHASE_SHOEBOX_LIB"] = str(a.kernel.resolve(strict=True))
    # Old archives contain a CLI queue.py; spawned interpreters need stdlib queue.
    sys.path[:] = [p for p in sys.path if "followup-20261205" not in p]
    a.cache.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        guard = stack.enter_context((a.cache / ".fast-producer.lock").open("a"))
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pool = stack.enter_context(ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")))
        # Compare complete independent blocks, including every consumed mic and calibration result.
        for index in a.check:
            expected = unpack(a.cache / f"block-{index}.npz")
            scenes, timing = generate(pool, index)
            expected_hash = content_hash(expected)
            actual = content_hash(scenes)
            print(json.dumps(dict(reference_block=index, expected=expected_hash, actual=actual, **timing)), flush=True)
            if actual != expected_hash:
                raise ValueError(f"Calibrated RIR differs for block {index}")
        if a.verify_only:
            return
        owned = {}
        last = block_at(a.until - 1) + WINDOW
        for index in range(a.first_block, last):
            while True:
                receipts = a.run.glob("step-*.json")
                step = max((int(p.stem.split("-")[1]) for p in receipts), default=a.start)
                active = block_at(step)
                for k in list(owned):
                    if k < active:
                        # Only evict files created by this invocation, past the
                        # sequential consumer. Replay can regenerate them by seed.
                        owned.pop(k).unlink(missing_ok=True)
                if step >= a.until:
                    return
                if index < active:
                    break
                if index < active + WINDOW + a.ahead and shutil.disk_usage(a.cache).free > 256_000_000:
                    path = a.cache / f"block-{index}.npz"
                    if not path.exists():
                        scenes, proof = cached_block(index, a.cache, lambda: generate(pool, index))
                        if "cache_write_s" in proof:
                            owned[index] = path
                            print(json.dumps(dict(block=index, rooms=len(scenes), sha256=content_hash(scenes),
                                                  **proof)), flush=True)
                    break
                time.sleep(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("kernel", type=Path)
    p.add_argument("--check", type=int, nargs="+", required=True)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--first-block", type=int, required=True)
    p.add_argument("--start", type=int, default=2560)
    p.add_argument("--until", required=True, type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ahead", type=int, default=24)
    args = p.parse_args()
    if not (0 <= args.start < args.until <= 670000 and args.workers > 0 and args.ahead > 0):
        p.error("invalid run limits")
    produce(args)
