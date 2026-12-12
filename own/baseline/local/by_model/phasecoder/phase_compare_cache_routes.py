"""Replay one real B512 block transition from an immutable optimizer state for the three cache modes."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np


def run(source, cache, out):
    script = Path(__file__).with_name("phase_shuffle_train.py")
    if not (cache / "block-32.npz").is_file():
        raise FileNotFoundError(cache / "block-32.npz")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as temp:
        root = Path(temp)
        states = []
        results = {}
        for mode in ("online", "hybrid", "precomputed"):
            data = root / mode
            data.mkdir()
            local_cache = data / "rir"
            local_cache.mkdir()
            for i in range(16, 33 if mode == "precomputed" else 32):
                os.link(cache / f"block-{i}.npz", local_cache / f"block-{i}.npz")
            for name in ("resume.npz", "config.json"):
                shutil.copyfile(source / name, data / name)
            start = time.monotonic()
            subprocess.run(
                [
                    sys.executable,
                    "-IB",
                    script,
                    data,
                    "--until",
                    "286",
                    "--mode",
                    mode,
                    "--cache",
                    local_cache,
                ],
                check=True,
            )
            elapsed = time.monotonic() - start
            report = [
                json.loads((data / f"step-{n}.json").read_text()) for n in (285, 286)
            ]
            fields = (
                "update_s",
                "cold_wait_s",
                "cache_fill_s",
                "host_wait_s",
                "grad_and_h2d_s",
                "optimizer_s",
                "checkpoint_s",
            )
            results[mode] = dict(
                updates=30,
                samples=15360,
                process_s=elapsed,
                components={k: sum(r[k] for r in report) for k in fields},
                peak_bytes=max(r["peak_device_bytes"] for r in report),
                transition=json.loads((data / "block-32.json").read_text())["origin"],
            )
            states.append(data)
        for name in ("resume.npz", "weights-286.npz", "draws-285.npz", "draws-286.npz"):
            with np.load(states[0] / name) as a:
                for other in states[1:]:
                    with np.load(other / name) as b:
                        assert a.files == b.files
                        for k in a.files:
                            if (
                                name == "resume.npz"
                                and k == sorted(i for i in a if i.isnumeric())[-1]
                            ):
                                continue  # wall clock
                            np.testing.assert_array_equal(a[k], b[k])
        out.write_text(
            json.dumps(
                dict(routes=results, weights_optimizer_draws_identical=True), indent=1
            )
            + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.source, a.cache, a.output)
