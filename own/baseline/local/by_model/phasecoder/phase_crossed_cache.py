"""Build a bounded temporary lookahead for the crossed clean sampler."""

import argparse
import ast
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
import fcntl
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_crossed_rooms import BLOCKS, read_block, UPDATES_PER_BLOCK, WINDOW
from phase_room_cache import cached_block, content_hash, unpack


def restore_ownership(cache, markers, logs, active, ahead):
    # Import only legacy files whose published source, geometry and RIR digest
    # still match. New producers leave inode markers across pauses.
    receipts = {}
    for log in logs:
        with log.open() as stream:
            for line in stream:
                serial, _, payload = line.partition(" ")
                if serial.isdecimal() and payload.endswith("}\n"):
                    row = ast.literal_eval(payload)
                    if (
                        row.get("content_sha256")
                        and row["block"] == int(serial) % BLOCKS
                    ):
                        receipts[row["block"]] = row["content_sha256"]
    for index, digest in receipts.items():
        path = cache / f"block-{index}.npz"
        marker = markers / path.name
        if path.is_file() and not marker.exists():
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if path.is_file() and content_hash(unpack(path)) == digest:
                    os.link(path, marker)
    owned = {}
    for marker in markers.glob("block-*.npz"):
        index = int(marker.stem[6:])
        # Keep the current window even when the physical cache ID wraps.
        serial = active + (index - active) % BLOCKS
        if serial >= active + WINDOW + ahead:
            serial -= BLOCKS
        owned[serial] = marker
    return owned


def evict(marker):
    path = marker.parent.parent / marker.name
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists() and marker.samefile(path):
            path.unlink()
        marker.unlink()


def prepare(run, cache, start, end, workers, prefill, pipeline=1, previous_logs=()):
    cache.mkdir(parents=True, exist_ok=True)
    sys.path[:] = [p for p in sys.path if "followup-20261205" not in p]
    with (
        (cache / ".producer.lock").open("a") as lock,
        ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
        ThreadPoolExecutor(pipeline) as writers,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from phase_resume_when_available import stored_step

        initial = (
            stored_step(run / "resume.npz") if (run / "resume.npz").exists() else start
        )
        first = max((int(p.stem[5:]) for p in run.glob("step-*.json")), default=initial)
        block = max(0, (first - start) // UPDATES_PER_BLOCK)
        ahead = max(12, 4 * pipeline)
        markers = cache / ".phase-crossed-owned"
        markers.mkdir(exist_ok=True)
        owned = restore_ownership(cache, markers, previous_logs, block, ahead)
        last = (end - 1 - start) // UPDATES_PER_BLOCK + WINDOW
        if prefill:
            last = min(last, block + prefill)

        def build(serial):
            index = serial % BLOCKS
            rooms, proof = cached_block(index, cache, lambda: read_block(index, pool))
            if "cache_write_s" in proof:
                proof["content_sha256"] = content_hash(rooms)
            return proof

        pending = {}
        while block < last or pending:
            progress = max(
                (int(p.stem[5:]) for p in run.glob("step-*.json")), default=initial
            )
            active = max(0, (progress - start) // UPDATES_PER_BLOCK)
            for old in list(owned):
                if old < active:
                    evict(owned.pop(old))
            if progress >= end:
                block = last
            needed = active + WINDOW + 3 if progress > start else active
            block = min(last, max(block, needed))
            limit = min(last, active + WINDOW + ahead)
            while (
                len(pending) < pipeline
                and block < limit
                and shutil.disk_usage(cache).free >= 1_000_000_000
            ):
                pending[writers.submit(build, block)] = block
                block += 1
            if pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for job in done:
                    serial = pending.pop(job)
                    proof = job.result()
                    if "cache_write_s" in proof:
                        path = cache / f"block-{serial % BLOCKS}.npz"
                        marker = markers / path.name
                        marker.unlink(missing_ok=True)
                        os.link(path, marker)
                        owned[serial] = marker
                        print(serial, proof, flush=True)
            elif block < last:
                time.sleep(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--prefill", type=int)
    p.add_argument("--pipeline", type=int, default=1)
    p.add_argument(
        "--previous-log",
        type=Path,
        action="append",
        default=[],
        help="Adopt matching temporary shards from a legacy producer's output log.",
    )
    a = p.parse_args()
    if a.workers < 1 or a.pipeline < 1:
        p.error("workers and pipeline must be positive")
    prepare(
        a.run,
        a.cache,
        a.start,
        a.until,
        a.workers,
        a.prefill,
        a.pipeline,
        a.previous_log,
    )
