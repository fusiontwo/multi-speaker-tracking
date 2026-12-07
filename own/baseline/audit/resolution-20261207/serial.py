"""Resume committed spatial comparisons and T1-first training under the original GPU resource guard."""
from datetime import datetime, timedelta
import fcntl
import hashlib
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
from gemma_journal import read_commits
sys.path.insert(0, str(here))
from cpu_continuation import active, last_after, events


def wait(name):
    while active(name):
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
    offset = events.stat().st_size
    started = time.monotonic()
    subprocess.run(["python3", "-IB", "audit/run-20261205/start_worker.py", name,
                    *map(str, [high, limit, stop, 36, floor, seconds]), "gpu", *command],
                   cwd=root, env=env, check=True)
    wait(name)
    last = last_after(name, offset)
    interrupted = (last.get("event") == "guard-stop" or last.get("rc") == 75
                   or (last.get("event") in (None,"start") and time.monotonic()-started >= seconds-10))
    if interrupted:
        print(f"{name} resource window interrupted, retaining its saved state", flush=True)
    elif last.get("event") != "exit" or last.get("rc") != 0:
        raise RuntimeError(f"{name} did not finish its worker: {last}")
    return interrupted


def resume_receipt(name, minutes, command, receipt):
    while not receipt.is_file():
        interrupted = run(name, minutes, command)
        if not interrupted and not receipt.is_file():
            raise RuntimeError(f"{name} returned without {receipt}")


def gemma_step():
    log = here.parent / "final-20261206/gemma/commits.jsonl"
    rows, _, _ = read_commits(log)
    return rows[-1]["step"] if rows else 0


def replay_gemma(target):
    before = gemma_step()
    interrupted = run("gemma6", 180, ["env", "GEMMA_COMPARE_INPUT_STEP=1071", f"GEMMA_STOP_AT_STAGE_END={target}", *dispatch.SH("gemma")])
    if gemma_step() <= before and not interrupted:
        raise RuntimeError(f"Gemma exited without advancing step {before}")


def run_cross(full=False):
    folders = [here/"diarizen-cross"/model/side for model in ("diarizen","diarizen-v2") for side in ("A","B")]
    done = lambda: sum(len(list(f.glob("*.json"))) for f in folders)
    target = 80 if full else 4
    def position():
        return done(), sum((folder/"dscore.txt").is_file() for folder in folders)

    if full or not all((f/"L_R004S02C01.json").exists() for f in folders):
        command = [*dispatch.LOCK, "taskset", "-c", "6,7", "env", "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=1",
                   "TORIO_USE_FFMPEG_VERSION=5", "HF_HUB_OFFLINE=1", "PYANNOTE_METRICS_ENABLED=0",
                   ".artifacts/env/diarizen-gpu/bin/python", "-IB", str(here/"diarizen_cross.py")]
        while done() < target or (full and position()[1] < 4):
            before = position()
            interrupted = run("tail6", 45, command + (["--all"] if full else []))
            if position() == before and not interrupted:
                raise RuntimeError("DiariZen worker produced no new meeting or full-corpus score")
    if full:
        subprocess.run([sys.executable,"-IB",str(here/"diarizen_cross_summary.py")],check=True)


def inverse(precision):
    options = ["--amp","--release-scorer"] if precision == "cuda-amp" else []
    gpu = [*dispatch.LOCK, "env", "TORIO_USE_FFMPEG_VERSION=5", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
           "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", ".artifacts/env/spatex-gpu/bin/python",
           "-IB", str(here/"spatex_inverse.py"), "cuda", *options]
    folder = here/"spatex-inverse"/precision
    def count():
        groups = list(folder.glob("*.json"))
        if not options:
            return len(groups)
        return sum("release_ditd_us" in json.loads(p.read_bytes())["scenes"][0]["b1"]["native"] for p in groups)
    while count() < 441:
        before = count()
        interrupted = run("stft6", 20, gpu)
        if count() == before and not interrupted:
            raise RuntimeError(f"Missing {precision} dITD groups after worker exit")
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
        interrupted = run("spx6",60,command)
        if updates() == before and not interrupted and not done.exists():
            raise RuntimeError("SPATEX worker produced no new checkpoint")


def main():
    for name in dispatch.spec:
        wait(name)
    def nemo_position(folder):
        scores = sum((folder/s/"score.json").exists() for s in ("A","B"))
        return scores, sum(json.loads(p.read_bytes())["committed"] for p in folder.glob("*/progress.json"))
    def nemo_full(stable=False):
        folder = here / ("nemo-stable-full" if stable else "nemo-full")
        while nemo_position(folder)[0] < 2:
            before = nemo_position(folder)
            interrupted = run("nemo6", 90, ["bash", str(here/"nemo_full.sh"), *(["stable"] if stable else [])])
            if nemo_position(folder) == before and not interrupted:
                raise RuntimeError("No new Nemotron updates")
        subprocess.run([sys.executable,"-IB",str(here/"nemo_full_compare.py"), *(["--stable"] if stable else [])],check=True)

    def gemma(target):
        while gemma_step() < target:
            replay_gemma(target)
        if gemma_step()==target:
            resume_receipt("gemma6",90,["env",f"GEMMA_EVALUATE_SAVED_STEP={target}",*dispatch.SH("gemma")],
                           here.parent/f"final-20261206/gemma/original-g3-{target}/g3-verdict.json")

    def package_acceptance():
        # The frozen checker hashes multi-GB shards in RAM. Running it next to
        # Gemma triggered the existing host PSI guard in both jobs.
        result = here / "package-acceptance.json"
        if result.exists():
            prior = json.loads(result.read_bytes())
            if not prior["failures_approved"]:
                return
            repair = here / "diarizen-canonical-resume.json"
            if not repair.exists() or hashlib.sha256(repair.read_bytes()).hexdigest() == prior.get("diarizen_canonical_resume_sha256"):
                raise RuntimeError("The frozen checker has an unresolved approved-scope regression")
        wait("acceptance")
        cutoff = datetime.now().astimezone() + timedelta(minutes=60, seconds=10)
        env = dict(os.environ, BASELINE_SINGLE_WINDOW="1", BASELINE_CUTOFF=cutoff.isoformat())
        subprocess.run(["python3", "-IB", "audit/run-20261205/start_worker.py", "acceptance", "7", "11",
                        "9.5", "36", "36", "3600", "cpu", "taskset", "-c", "8,9", "env",
                        "CUDA_VISIBLE_DEVICES=", "HF_HUB_OFFLINE=1", "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=1",
                        "MKL_NUM_THREADS=2", "python3", "-IB", str(here / "package_acceptance.py")],
                       check=True, cwd=root, env=env)
        wait("acceptance")
        if not result.exists():
            raise RuntimeError("The registered resource guard ended the frozen acceptance window before publication")
        if json.loads(result.read_bytes())["failures_approved"]:
            raise RuntimeError("The frozen checker found approved-scope regressions")

    def score_gemma():
        result=here.parent/"final-20261206/gemma/original-g3-11000/g3-verdict.json"
        verdict=json.loads(result.read_bytes())
        if not verdict["all_eight_expected_changes"]:
            print("Gemma final G3 unsatisfied; registered full held-out evaluation stays closed",flush=True)
            return
        resume_receipt("gemma6",180,["env","GEMMA_SCORE_LOCAL_11000=1",*dispatch.SH("gemma")],
                       here/"gemma-local-final.json")

    def evaluate_saved_gemma():
        if gemma_step() == 1071:
            resume_receipt("gemma6",45,["env","GEMMA_EVALUATE_SAVED_STEP=1071",*dispatch.SH("gemma")],
                           here.parent/"final-20261206/gemma/t1-controls-1071/bearings-summary.json")

    def dix_chunks():
        if not dispatch.eligible_dix():
            raise RuntimeError("The approved read-only Dixtral weights mount is absent")
        cmd = [*dispatch.LOCK, "env","DIXTRAL_PROBE_CHUNKS=1","OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1",
               ".artifacts/env/dixtral/bin/python","-IB",str(here/"dixtral_exchange.py")]
        resume_receipt("dix6",20,cmd,here/"dixtral-chunks.json")

    def ls_device():
        source = here.parent/"lseend-background-followup/block3-attribution/device-pair"
        outcome = source/"outcome.json"
        name = "lseenddev"
        # Keep the matched-device registration's 4 GiB max, single CPU and GPU fraction.
        # The current small GPU worker guard also enforces its original host and disk limits.
        while not outcome.exists():
            if not active(name):
                subprocess.run(["bash", str(here/"lseend_device.sh")], cwd=root, check=True)
            wait(name)
            if (source/"claim.json").exists() and not outcome.exists():
                if (source/"result.json").exists():
                    continue
                raise RuntimeError("LS-EEND worker interrupted after its one permitted device dispatch")
            if not outcome.exists() and last_after(name,0).get("rc") not in (None,75):
                raise RuntimeError("LS-EEND device worker failed before dispatch")
        if json.loads(outcome.read_bytes())["phase"] != "complete":
            raise RuntimeError(str(outcome))

    tasks = [
        (ls_device,()),
        (nemo_full, ()), (resume_receipt, ("nemo6",25,["bash",str(here/"nemo_second.sh")],here/"nemo-second/comparison.json")),
        (resume_receipt, ("nemo6",35,["bash",str(here/"nemo_projection.sh")],here/"nemo-second/projection-comparison.json")),
        (resume_receipt, ("tail6",25,["bash",str(here/"dicow_decoder.sh")],here/"dicow-decoder/cross_and_linear/pair/forced-window.json")),
        (resume_receipt, ("stft6",20,[*dispatch.LOCK,"env","TORIO_USE_FFMPEG_VERSION=5","OMP_NUM_THREADS=1",
          "OPENBLAS_NUM_THREADS=1","PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",".artifacts/env/spatex-gpu/bin/python",
          "-IB",str(here/"spatex_inverse_patch.py"),"cuda"],here/"spatex-inverse-patch-cuda.json")),
        (dix_chunks, ()),
        (resume_receipt, ("tail6",45,["bash",str(here/"dicow_full.sh")],here/"dicow-full/comparison.json")),
        (run_cross,()), (inverse,("cuda-fp32",)), (evaluate_saved_gemma,()),
        (resume_receipt, ("nemo6",35,["bash",str(here/"nemo_cache_precision.sh")],
                          here/"nemo-linear-cache/comparison.json")),
        (run_speech_control,()),
        (resume_receipt, ("tail6",45,["bash",str(here/"dicow_full.sh"),"all_decoder_attention_and_linear"],
                          here/"dicow-full/all_decoder_attention_and_linear-comparison.json")),
        (resume_receipt, ("nemo6",35,["bash",str(here/"nemo_cache_precision.sh"),"conv"],
                          here/"nemo-conv-cache/comparison.json")),
        (resume_receipt, ("tail6",35,["env","DICOW_RESIDUAL_WINDOW=1","bash",str(here/"dicow_full.sh")],
                          here/"dicow-residual/comparison.json")),
        (resume_receipt, ("tail6",35,["env","DICOW_RESIDUAL_WINDOW=1","DICOW_RESPECT_FRAME_MASK=1",
                          "bash",str(here/"dicow_full.sh")],here/"dicow-mask/comparison.json")),
        (resume_receipt, ("tail6",45,["bash",str(here/"dicow_mask_singletons.sh")],here/"dicow-mask-corpus.json")),
        (inverse,("cuda-amp",)),
        (resume_receipt, ("stft6",25,[*dispatch.LOCK,"env","TORIO_USE_FFMPEG_VERSION=5","OMP_NUM_THREADS=1",
                          "OPENBLAS_NUM_THREADS=1","PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                          ".artifacts/env/spatex-gpu/bin/python","-IB",str(here/"spatex_inverse.py"),
                          "cuda","--amp","--cross-residuals"],here/"spatex-amp-cross/complete.json")),
        (resume_receipt, ("gemma6",60,["env","GEMMA_REPLAY_1071_DECODE=1",*dispatch.SH("gemma")],
                          here/"gemma-decode-1071/complete.json")),
        (resume_receipt, ("phase6",45,[*dispatch.LOCK,"taskset","-c","4-7","env","CUDA_VISIBLE_DEVICES=0",
                          "JAX_PLATFORMS=cuda","XLA_PYTHON_CLIENT_MEM_FRACTION=0.16",
                          "XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0",
                          "P15_3D_C=4","OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1",
                          ".artifacts/env/phasecoder-gpu/bin/python","-IB",str(here/"phase_carry_silence.py")],
                          here/"phase-carry-silence.json")),
        (resume_receipt, ("tail6",60,["bash",str(here/"diarizen_repeatable.sh")],here/"diarizen-repeatable.json")),
        (resume_receipt, ("spx6",90,[*dispatch.LOCK,"taskset","-c","4,5","env","PRA_NUM_THREADS=2",
                           "OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=2",
                           "TORIO_USE_FFMPEG_VERSION=5",".artifacts/env/spatex-train-gpu/bin/python","-IB",
                           str(here/"spatex_room_resample.py")],here/"spatex-room-resampling/dev-304.json")),
        (package_acceptance,()), (gemma,(2000,)),
        (resume_receipt, ("spx6",90,[*dispatch.LOCK,"taskset","-c","4,5","env","PRA_NUM_THREADS=2",
                           "OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=2",
                           "TORIO_USE_FFMPEG_VERSION=5",".artifacts/env/spatex-train-gpu/bin/python","-IB",
                           str(here/"spatex_room_resample.py"),"--new-directions"],here/"spatex-direction-resampling/dev-304.json")),
        (run_cross,(True,)), (nemo_full,(True,)), (gemma,(11000,)), (score_gemma,())]
    errors = []
    for fn, args in tasks:
        try:
            fn(*args)
            subprocess.run([sys.executable,"-IB",str(here/"refresh_report.py")],check=True)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
            errors.append(f"{fn.__name__}{args}: {error}")
            print(errors[-1], file=sys.stderr, flush=True)
    if errors:
        raise RuntimeError("\n".join(errors))


if __name__ == "__main__":
    with (root/".artifacts/resolution-gpu-coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
