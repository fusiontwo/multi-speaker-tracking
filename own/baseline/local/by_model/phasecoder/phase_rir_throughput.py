"""Benchmark the same new calibrated rooms with two and four workers; verify identical RIR bytes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_stream import room
from phase_fixed_fit import resources


def simulate(i):
    start = time.monotonic()
    _, scene = room(i)
    h = hashlib.sha256()
    for x in scene["rirs"]:
        h.update(x.tobytes())
    return dict(
        room=i,
        sha256=h.hexdigest(),
        seconds=time.monotonic() - start,
        bytes=sum(x.nbytes for x in scene["rirs"]),
        attempts=scene["generation_attempts"],
    )


def run(output):
    results = {}
    for workers in (2, 4):
        resources("cpu", start=True)
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            list(pool.map(simulate, range(440000, 440000 + workers)))
            start = time.monotonic()
            rows = list(pool.map(simulate, range(440010, 440042)))
            seconds = time.monotonic() - start
        results[workers] = dict(
            workers=workers, rooms=rows, wall_s=seconds, rooms_s=len(rows) / seconds
        )
    if [r["sha256"] for r in results[2]["rooms"]] != [
        r["sha256"] for r in results[4]["rooms"]
    ]:
        raise ValueError("Worker counts changed physical inputs")
    output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
