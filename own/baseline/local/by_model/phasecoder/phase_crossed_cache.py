"""Build a bounded temporary lookahead for the crossed clean sampler."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_crossed_rooms import BLOCKS, read_block, UPDATES_PER_BLOCK, WINDOW
from phase_room_cache import cached_block


def prepare(run, cache, start, end, workers, prefill):
    cache.mkdir(parents=True, exist_ok=True)
    sys.path[:] = [p for p in sys.path if "followup-20261205" not in p]
    with (
        (cache / ".producer.lock").open("a") as lock,
        ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        first = max((int(p.stem[5:]) for p in run.glob("step-*.json")), default=start)
        block = max(0, (first - start) // UPDATES_PER_BLOCK)
        owned = {}
        last = (end - 1 - start) // UPDATES_PER_BLOCK + WINDOW
        if prefill:
            last = min(last, block + prefill)
        while block < last:
            progress = max(
                (int(p.stem[5:]) for p in run.glob("step-*.json")), default=start
            )
            active = max(0, (progress - start) // UPDATES_PER_BLOCK)
            for old in list(owned):
                if old < active:
                    owned.pop(old).unlink(missing_ok=True)
            if progress >= end:
                return
            # After the first update the trainer already holds its full window
            # and has three additional blocks in flight. Spend producer time
            # beyond those blocks, even when a cold room delayed this process.
            needed = active + WINDOW + 3 if progress > start else active
            if block < needed:
                block = min(needed, last)
                continue
            if (
                block >= active + WINDOW + 12
                or shutil.disk_usage(cache).free < 512_000_000
            ):
                time.sleep(2)
                continue
            index = block % BLOCKS
            path = cache / f"block-{index}.npz"
            _, proof = cached_block(index, cache, lambda: read_block(index, pool))
            if "cache_write_s" in proof:
                owned[block] = path
                print(block, proof, flush=True)
            block += 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--prefill", type=int)
    a = p.parse_args()
    prepare(a.run, a.cache, a.start, a.until, a.workers, a.prefill)
