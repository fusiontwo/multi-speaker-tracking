"""Resume one B512 optimizer trajectory after a shared-host resource interruption."""

import argparse
import json
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np


def stored_step(path):
    with np.load(path) as state:
        leaves = dict(
            zip(
                state["__names__"],
                sorted(k for k in state.files if k != "__names__"),
                strict=True,
            )
        )
        step = int(state[leaves["[2]"]])
        (count,) = (key for name, key in leaves.items() if name.endswith(".count"))
        if int(state[count]) != step:
            raise ValueError("Adam count differs from stored update")
        return step


def run(a):
    if float(os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "1")) > 0.15:
        raise ValueError("Set the authorized GPU memory fraction before resuming")
    py = Path(__file__).resolve().parent
    cmd = [
        "flock",
        str(a.lock_root / "large-gpu.lock"),
        "flock",
        str(a.lock_root / "dicow-second-gpu.lock"),
        sys.executable,
        "-IBu",
        str(py / "phase_continue_b512.py"),
        str(a.output),
        "--crossed-start",
        "10000",
        "--exact-null-from",
        "19216",
        "--until",
        str(a.until),
        "--cache",
        str(a.cache),
        "--workers",
        str(a.workers),
    ]
    if a.canonical_nyquist_from is not None:
        cmd.extend(["--canonical-nyquist-from", str(a.canonical_nyquist_from)])
    pause = 15
    while (step := stored_step(a.output / "resume.npz")) < a.until:
        with a.log.open("ab") as f:
            begin = f.tell()
            started_ns = time.time_ns()
            child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
            trace = None
            if a.trace:
                # flock keeps the lease while the Python child runs in the same process group.
                while child.poll() is None:
                    p = subprocess.run(
                        [
                            "pgrep",
                            "-g",
                            str(os.getpgid(child.pid)),
                            "-f",
                            "^" + sys.executable + r" -IBu .*phase_continue_b512.py",
                        ],
                        text=True,
                        capture_output=True,
                    )
                    if p.stdout.strip():
                        trainer = int(p.stdout.split()[0])
                        trace = subprocess.Popen(
                            [
                                sys.executable,
                                "-IBu",
                                str(py / "phase_training_trace.py"),
                                str(trainer),
                                str(a.output),
                                str(a.trace),
                                "--until",
                                str(a.until),
                            ]
                        )
                        break
                    time.sleep(1)
            ret = child.wait()
            if trace:
                trace.wait()
        if ret == 0:
            assert stored_step(a.output / "resume.npz") == a.until
            return
        with a.log.open("rb") as f:
            f.seek(begin)
            lines = f.read().decode(errors="replace").splitlines()
        reason = lines[-1] if lines else f"terminated ({ret})"
        resource = reason.startswith(
            (
                "GUARD phase-pipeline: MemAvailable",
                "GUARD phase-pipeline: disk free",
                "Awaiting 25 GB on root",
                "Storage or host memory floor reached",
                "Small GPU lease unavailable",
            )
        )
        current = stored_step(a.output / "resume.npz")
        last_receipt = max(
            (
                int(p.stem[5:])
                for p in a.output.glob("step-*.json")
                if p.stat().st_mtime_ns >= started_ns
            ),
            default=step,
        )
        with a.events.open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        epoch=time.time(),
                        start=step,
                        saved=current,
                        last_written_receipt=last_receipt,
                        discarded_presentations=max(0, last_receipt - current) * 512,
                        reason=reason,
                        exit_status=ret,
                        resource_retry=resource,
                    )
                )
                + "\n"
            )
        if not resource:
            raise RuntimeError(reason)
        # Avoid repeatedly cold-starting while another workload is acquiring memory.
        pause = min(60, 2 * pause) if current == step else 15
        time.sleep(pause)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "cache", "log", "events", "lock_root"):
        p.add_argument(key, type=Path)
    p.add_argument("--until", required=True, type=int)
    p.add_argument("--trace", type=Path)
    p.add_argument("--canonical-nyquist-from", type=int)
    p.add_argument("--workers", type=int, default=6)
    run(p.parse_args())
