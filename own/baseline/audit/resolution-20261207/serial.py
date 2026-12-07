"""Resume committed spatial comparisons and T1-first training under the original GPU resource guard."""
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(here.parent / "final-20261206"))
import dispatch


def wait(name):
    while dispatch.active(name):
        time.sleep(10)


def run(name, minutes, command):
    wait(name)
    _, high, limit, stop, floor, _ = dispatch.spec[name]
    seconds = minutes * 60
    cutoff = datetime.now().astimezone() + timedelta(seconds=seconds + 10)
    env = dict(os.environ, BASELINE_SINGLE_WINDOW="1", BASELINE_CUTOFF=cutoff.isoformat())
    subprocess.run(["python3", "-IB", "audit/run-20261205/start_worker.py", name,
                    *map(str, [high, limit, stop, 36, floor, seconds]), "gpu", *command],
                   cwd=root, env=env, check=True)
    wait(name)


def gemma_step():
    log = here.parent / "final-20261206/gemma/commits.jsonl"
    return json.loads(log.read_text().splitlines()[-1])["step"]


def replay_gemma():
    before = gemma_step()
    run("gemma6", 180, ["env", "GEMMA_COMPARE_INPUT_STEP=1071", *dispatch.SH("gemma")])
    return gemma_step() > before


def run_cross(full=False):
    folders = [here/"diarizen-cross"/model/side for model in ("diarizen","diarizen-v2") for side in ("A","B")]
    done = lambda: sum(len(list(f.glob("*.json"))) for f in folders)
    target = 80 if full else 4
    if full or not all((f/"L_R004S02C01.json").exists() for f in folders):
        command = [*dispatch.LOCK, "taskset", "-c", "6,7", "env", "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=1",
                   "TORIO_USE_FFMPEG_VERSION=5", "HF_HUB_OFFLINE=1", "PYANNOTE_METRICS_ENABLED=0",
                   ".artifacts/env/diarizen-gpu/bin/python", "-IB", str(here/"diarizen_cross.py")]
        while done() < target:
            before = done()
            run("tail6", 45, command + (["--all"] if full else []))
            if done() == before:
                break


def main():
    # Adopt all submitted workers before making another GPU reservation.
    for name in ("spx6","tail6","nemo6","stft6","gemma6"):
        wait(name)
    if not (here/"nemo-full/B/score.json").exists():
        run("nemo6", 90, ["bash", str(here/"nemo_full.sh")])
    run_cross()
    gpu = [*dispatch.LOCK, "env", "TORIO_USE_FFMPEG_VERSION=5", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
           "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", ".artifacts/env/spatex-gpu/bin/python",
           "-IB", str(here/"spatex_inverse.py"), "cuda"]
    for precision, total, opts in (("cuda-amp",7,["--amp","--groups","1"]), ("cuda-fp32",441,[])):
        folder = here/"spatex-inverse"/precision
        count = lambda: len(list(folder.glob("*.json")))
        while count() < total:
            before = count()
            run("stft6", 20, [*gpu,*opts])
            if count() == before:
                break
    # Give the T1 milestone first access before the multi-hour full AISHELL-4 replay.
    while gemma_step() < 2000 and replay_gemma():
        pass
    run_cross(full=True)
    while gemma_step() < 11000 and replay_gemma():
        pass


if __name__ == "__main__":
    with (root/".artifacts/resolution-gpu-coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
