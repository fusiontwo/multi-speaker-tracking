"""Start a local quantized checkpoint and persist each completed intervention."""

import argparse
import glob
import json
import os
import subprocess
import time
import urllib.request
from language import Llama, RESULTS, run, run_reference
from manifest import HERE, PROPOSAL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen30b", "qwen35b"])
    ap.add_argument("--secondary", action="store_true")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--cpu-experts", type=int, default=34)
    a = ap.parse_args()
    base = PROPOSAL / "llm-only/comparison-30b"
    weights = (
        next((base / "checkpoint").glob("*30B*.gguf"))
        if a.model == "qwen30b"
        else HERE / "assets/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    )
    if a.model == "qwen35b" and weights.stat().st_size != 22134528992:
        raise ValueError("Incomplete checkpoint")
    binary = HERE / "assets/llama-b12939/llama-server"
    port = 18432
    libs = glob.glob(str(PROPOSAL / "llm-only/.venv/lib/python*/site-packages/nvidia/*/lib"))
    env = dict(os.environ, LD_LIBRARY_PATH=":".join([str(binary.parent), *libs]))
    cmd = [
        str(binary),
        "-m",
        str(weights),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-t",
        "6",
        "-c",
        str(8192 * a.slots),
        "-ngl",
        "99",
        "--n-cpu-moe",
        str(a.cpu_experts),
        "-np",
        str(a.slots),
        "--alias",
        "local",
        "--jinja",
        "--no-warmup",
    ]
    with (RESULTS / (a.model + "-server.log")).open("a") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError("Server failed to start; see log")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as res:
                        if res.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            runner = Llama(port)
            with urllib.request.urlopen(runner.url + "/props", timeout=5) as response:
                props = json.load(response)
            if props["model_path"] != str(weights) or props["total_slots"] != a.slots:
                raise RuntimeError("Local server is serving a different checkpoint or slot count")
            run_reference(a.model, runner, a.slots)
            if a.model == "qwen35b":
                from language_sets import main as decode_active_sets

                decode_active_sets(a.slots)
            if a.secondary:
                for text, history in [("ref", "predicted"), ("asr", "oracle"), ("asr", "predicted")]:
                    run(a.model, runner, history, text, ("ordered10",))
        finally:
            proc.terminate()
            proc.wait()


if __name__ == "__main__":
    main()
