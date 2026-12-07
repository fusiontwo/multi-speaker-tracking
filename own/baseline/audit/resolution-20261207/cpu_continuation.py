"""Continue the two admitted CPU workloads in their original limited services."""
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import time

here = Path(__file__).resolve().parent
root = here.parents[1]
events = root/"audit/completion-20261203/resources/bounded-events.jsonl"


def active(name):
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet",
                           f"baseline-dec05-{name}.service"]).returncode == 0


def last_after(name, offset):
    with events.open("rb") as stream:
        stream.seek(offset)
        rows = [json.loads(line) for line in stream if line.endswith(b"\n")]
    return next((r for r in reversed(rows) if r["name"] == name), {})


def continue_job(name, receipt, command, minutes):
    while not receipt.is_file():
        offset = events.stat().st_size
        if not active(name):
            cutoff = datetime.now().astimezone() + timedelta(minutes=minutes, seconds=10)
            env = dict(os.environ, BASELINE_SINGLE_WINDOW="1", BASELINE_CUTOFF=cutoff.isoformat())
            subprocess.run(command, cwd=root, env=env, check=True)
        while active(name):
            time.sleep(15)
        last = last_after(name, offset)
        if last.get("event") == "exit" and last.get("rc") not in (0, 75):
            raise RuntimeError(f"{name} failed with exit {last['rc']}")
        if receipt.exists():
            break
        if last.get("event") == "exit" and last.get("rc") == 0:
            raise RuntimeError(f"{name} exited successfully without {receipt}")


if __name__ == "__main__":
    continue_job("c1", root/"audit/diarizen-v2-followup/full-meeting/complete.json",
                 ["python3","-IB","audit/final-20261206/resume.py","c1","--minutes","180"],180)
    report = here/"lseend-long-cli.json"
    continue_job("c2", report,
        ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","5400","cpu",
         "taskset","-c","6,7","env","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1",
         ".artifacts/env/lseend/bin/python","-IB",str(here/"lseend_long_cli.py")],90)
    if not json.loads(report.read_bytes())["byte_equal"]:
        raise RuntimeError("Long-form CLI differed from native inference")
