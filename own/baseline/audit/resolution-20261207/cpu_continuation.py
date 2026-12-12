"""Continue the two admitted CPU workloads in their original limited services."""
from concurrent.futures import ThreadPoolExecutor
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
    # --collect transient units keep their names until the last cgroup child is gone.
    state = subprocess.run(["systemctl","--user","show",f"baseline-dec05-{name}.service",
                            "-p","LoadState","--value"],capture_output=True,text=True,check=True)
    return state.stdout.strip() == "loaded"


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
    jobs = [
        ("c2", here/"spatex-mirror-cues/complete.json",
         ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","5400","cpu",
          "taskset","-c","8,9","env","CUDA_VISIBLE_DEVICES=","TORIO_USE_FFMPEG_VERSION=5","PRA_NUM_THREADS=2",
          "OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=2",
          ".artifacts/env/spatex-train-gpu/bin/python","-IB",str(here/"spatex_mirror_cues.py")],90),
        ("c2", here/"lseend-long-cli.json",
         ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","5400","cpu",
          "taskset","-c","6,7","env","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1",
          ".artifacts/env/lseend/bin/python","-IB",str(here/"lseend_long_cli.py")],90),
        ("c1", root/"audit/diarizen-v2-followup/full-meeting/complete.json",
         ["python3","-IB","audit/final-20261206/resume.py","c1","--minutes","180"],180),
        ("c2", here/"phase-silent-inputs.json",
         ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","1200","cpu",
          "taskset","-c","8,9","env","CUDA_VISIBLE_DEVICES=","JAX_PLATFORMS=cpu","OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1",
          ".artifacts/env/phasecoder-gpu/bin/python","-IB",str(here/"phase_silent_inputs.py")],20),
        ("c2", here/"phase-rir-support.json",
         ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","1200","cpu",
          "taskset","-c","8,9","env","CUDA_VISIBLE_DEVICES=","JAX_PLATFORMS=cpu","OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1",
          ".artifacts/env/phasecoder-gpu/bin/python","-IB",str(here/"phase_rir_support.py")],20),
        ("c2", here/"dicow-mask-dev.json",
         ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","1200","cpu",
          "taskset","-c","8,9","env","CUDA_VISIBLE_DEVICES=","OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1",
          ".artifacts/env/dicow-independent/bin/python","-IB",str(here/"dicow_mask_dev.py")],20),
        ("c2", here/"dicow-mask-recording.json",
         ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","1200","cpu",
          "taskset","-c","8,9","env","CUDA_VISIBLE_DEVICES=","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1",
          "python3","-IB",str(here/"dicow_mask_recording.py")],20),
        ("c2", here/"lseend-s5-cli.json",
         ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","1200","cpu",
          "taskset","-c","6,7","env","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1",
          ".artifacts/env/lseend/bin/python","-IB",str(here/"lseend_s5_cli.py")],20),
        ("c2", here/"lseend-frontends/complete.json",
         ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","5400","cpu",
          "taskset","-c","6,7","env","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1",
          ".artifacts/env/lseend/bin/python","-IB",str(here/"lseend_frontends.py")],90),
        ("c2", here/"community-cross/complete.json",
         ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","7200","cpu",
          "taskset","-c","8,9","env","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1",
          "CUDA_VISIBLE_DEVICES=","PYANNOTE_METRICS_ENABLED=0","HF_HUB_OFFLINE=1",
          ".artifacts/env/community/bin/python","-IB",str(here.parent/"final-20261206/community.py"),
          "--changed-partitions"],120),
        ("c2", here/"diarization-rttm-cli.json",
         ["python3","-IB","audit/run-20261205/start_worker.py","c2","4","7","6","36","36","1200","cpu",
          "taskset","-c","8,9","env","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1",
          ".artifacts/env/dixtral/bin/python","-IB",str(here/"diarization_rttm_bounds.py"),"cli"],20)]
    def sequence(queue):
        failures = []
        for name,receipt,command,minutes in queue:
            try:
                continue_job(name,receipt,command,minutes)
                subprocess.run(["python3","-IB",str(here/"refresh_report.py")],check=True)
                if receipt.name == "lseend-long-cli.json" and not json.loads(receipt.read_bytes())["byte_equal"]:
                    raise RuntimeError("Long-form CLI differed from native inference")
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                print(f"{receipt}: {error}",flush=True)
                failures.append(str(error))
        return failures

    # The registered CPU guard arbitrates a shared exclusive lease and gives c1 priority
    # when its 46 GiB threshold is met. Let c2 use its own admitted windows in between.
    with ThreadPoolExecutor(max_workers=2) as pool:
        queues = [[job for job in jobs if job[0] == name] for name in ("c1", "c2")]
        failures = [error for result in pool.map(sequence, queues) for error in result]
    if failures:
        raise RuntimeError("\n".join(failures))
