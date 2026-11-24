"""Apply all five fixed trials to all five recoverable publisher examples."""
import argparse
from pathlib import Path
import json
import subprocess

import numpy as np
import soundfile as sf
from common.file_hash import sha256_file
from scripts.audit_array_separation import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render = json.loads(args.render.read_text())
    if len(render["examples"]) != 5 or sha256_file(args.manifest) != render["manifest_sha256"]:
        raise ValueError("Wrong recovered public examples")
    args.output.mkdir(parents=True, exist_ok=True)
    detail = {}
    for row in render["examples"]:
        key, files = row["id"], row["generated"]
        if any(sha256_file(f["path"]) != f["sha256"] for f in files.values()):
            raise ValueError(f"Signal differs from synthesis receipt for {key}")
        mix, sr = sf.read(files["observation"]["path"], always_2d=True)
        if mix.shape != (row["samples"], 6) or sr != 8000:
            raise ValueError("Wrong physical array")
        refs = [sf.read(files[f"early_{i}"]["path"])[0][:, 0] + sf.read(files[f"tail_{i}"]["path"])[0][:, 0] for i in range(2)]
        tests = []
        folder = args.output / key
        folder.mkdir(exist_ok=True)
        marker = folder / "run.json"
        if not marker.exists():
            command = ["bash", "scripts/run_rebuild_guarded.sh", "--gpu", "env",
                       "PYTHONPATH=.runtime/arraydps_training:.venv/lib/python3.11/site-packages",
                       "CUBLAS_WORKSPACE_CONFIG=:4096:8", ".venv-gpu/bin/python", "-m", "baselines.arraydps.run",
                       "--manifest", str(args.manifest), "--dataset", "arraydps-demo", "--session", key,
                       "--recording", "array", "--start", "0", "--duration", str(len(mix) / sr), "--channels", "0", "2", "4",
                       "--speakers", "2", "--speaker-count-source", "oracle", "--recipe", "official_code",
                       "--steps", "400", "--trials", "5", "--deterministic-backend", "--seed", "2026", "--output", str(folder)]
            with (folder / "inference.log").open("a") as f:
                subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
        config = json.loads(marker.read_text())
        if (config["session"], config["trials"], config["steps"], config["recipe"]) != (key,5,400,"official_code"):
            raise ValueError("Wrong sampler run")
        for trial in range(5):
            estimates = [folder / f"trial{trial}_reference_s{i}.wav" for i in range(2)]
            streams = [sf.read(p)[0] for p in estimates]
            tests.append(dict(**score(refs, mix[:,0], streams), trial=trial, predictions=[sha256_file(p) for p in estimates]))
        detail[key] = dict(trials=tests, run_sha256=sha256_file(marker), checkpoint_sha256=config["checkpoint_sha256"])
        print(key, [t["mean_db"] for t in tests], flush=True)
    per_trial = np.array([[t["mean_db"] for t in d["trials"]] for d in detail.values()])
    result = dict(render_sha256=sha256_file(args.render), samples=5, trials_per_sample=5,
                  trials=detail, mean_si_sdr_db=float(per_trial.mean()), dataset_mean_by_trial=per_trial.mean(axis=0).tolist(),
                  original_table_samples=1332, selection="All published demos, fixed five trials, no reference-based stopping.")
    (args.output / "scores.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
