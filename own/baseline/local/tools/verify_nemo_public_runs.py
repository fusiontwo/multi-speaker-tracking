"""Recheck each completed public NeMo condition and losslessly archive its full posteriors."""
import argparse
import fcntl
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import time

base = Path(__file__).resolve().parents[1]
root = (base / ".artifacts").resolve()
evidence = base / "evidence/inputs"
tools = base / "tools"
parser = argparse.ArgumentParser()
parser.add_argument("--wait", action="store_true", help="Process the remaining runs as their raw inference and scoring finish.")
parser.add_argument("--publish-results", action="store_true", help="Update the comparison table after newly verified runs.")
args = parser.parse_args()
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")


def names(channel, latency):
    first = f"nemo-{channel}-{latency}"
    repeat = f"nemo-independent-{channel}-{latency}"
    if first == "nemo-sdm-30.4":
        first = "nemo-sdm-tiled"
    if repeat == "nemo-independent-nsf-mhm-30.4":
        repeat += "-tiled"
    return first, repeat


def check(name, independent):
    folder = root / "outputs" / name
    if not (folder / "score.json").is_file():
        return False
    python = root / "env" / ("nemotron-independent" if independent else "nemotron") / "bin/python"
    proof = evidence / (name + "-native-score.json")
    if not proof.is_file():
        temp = proof.with_suffix(".json.partial")
        subprocess.run([python, tools / "verify_nemo_native_scores.py", name, temp], env=env, check=True)
        temp.replace(proof)
    tensor = folder / "predictions.pt"
    if tensor.is_file():
        subprocess.run([sys.executable, tools / "compress_intermediate.py", tensor], env=env, check=True)
    return True


channels = ("sdm", "ihm", "ali-far", "ali-near", "nsf-mhm", "nsf-sc")
latencies = ("30.4", "1.04", "0.64", "0.32")
pairs = [names(channel, latency) for channel, latency in product(channels, latencies)]
with (root / "nemo-audit.lock").open("a") as guard:
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    published = None
    while pairs:
        pending = []
        for first, repeat in pairs:
            primary_ready = check(first, False)
            repeat_ready = check(repeat, True)
            if not (primary_ready and repeat_ready):
                pending.append((first, repeat))
                continue
            if not (evidence / (first + "-repeat-frames.json")).is_file():
                python = root / "env/nemotron-independent/bin/python"
                subprocess.run([python, tools / "compare_nemo_repeat_tensors.py", first, repeat], env=env, check=True)
        if args.publish_results:
            proofs = {p for pattern in ("nemo-*-native-score.json", "nemo-*-repeat-frames.json")
                      for p in evidence.glob(pattern)}
            if proofs != published:
                subprocess.run([sys.executable, tools / "results.py", "--model", "nemotron"], env=env, check=True)
                published = proofs
        if not args.wait:
            break
        pairs = pending
        if pairs:
            time.sleep(45)
