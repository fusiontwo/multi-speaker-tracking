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
    # The guard counts admission time against RuntimeMaxSec. Adopt existing GPU leases
    # before reserving a fresh window, including workers published outside this process.
    for existing in dispatch.spec:
        wait(existing)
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


def inverse(precision):
    options = ["--amp","--release-scorer"] if precision == "cuda-amp" else []
    gpu = [*dispatch.LOCK, "env", "TORIO_USE_FFMPEG_VERSION=5", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
           "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", ".artifacts/env/spatex-gpu/bin/python",
           "-IB", str(here/"spatex_inverse.py"), "cuda", *options]
    folder = here/"spatex-inverse"/precision
    count = lambda: len(list(folder.glob("*.json")))
    while count() < 441:
        before = count()
        run("stft6", 20, gpu)
        if count() == before:
            break
    # Publication is atomic even when a lease ends partway through a subset.
    temp = here/"spatex-inverse-scores.pending"
    with temp.open("w") as stream:
        subprocess.run([sys.executable,"-IB",str(here/"spatex_score.py")],stdout=stream,check=True)
    temp.replace(here/"spatex-inverse-scores.json")


def run_speech_control():
    progress = here/"spatex-speech-resampling/progress.json"
    done = here/"spatex-speech-resampling/dev-304.json"
    command = [*dispatch.LOCK,"taskset","-c","4,5","env","PRA_NUM_THREADS=2","OMP_NUM_THREADS=2",
        "OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=2","TORIO_USE_FFMPEG_VERSION=5",
        ".artifacts/env/spatex-train-gpu/bin/python","-IB",str(here/"spatex_speech_resample.py")]
    def updates():
        return json.loads(progress.read_bytes())["updates"] if progress.is_file() else 0
    while not done.is_file():
        before = updates()
        run("spx6",60,command)
        if updates() == before:
            break


def main():
    for name in dispatch.spec:
        wait(name)
    def nemo_position():
        scores = sum((here/"nemo-full"/s/"score.json").exists() for s in ("A","B"))
        return scores, sum(json.loads(p.read_bytes())["committed"] for p in (here/"nemo-full").glob("*/progress.json"))
    while nemo_position()[0] < 2:
        before = nemo_position()
        run("nemo6", 90, ["bash", str(here/"nemo_full.sh")])
        if nemo_position() == before:
            break
    if nemo_position()[0] == 2:
        subprocess.run([sys.executable,"-IB",str(here/"nemo_full_compare.py")],check=True)
    run_cross()
    inverse("cuda-fp32")
    while gemma_step() < 2000 and replay_gemma():
        pass
    run_speech_control()
    inverse("cuda-amp")
    run_cross(full=True)
    while gemma_step() < 11000 and replay_gemma():
        pass


if __name__ == "__main__":
    with (root/".artifacts/resolution-gpu-coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
