"""Replay the released four-channel diarizer with no reference turns in its database."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from evaluation.rebuild.benchmark import registered_ids


def run_guarded(command, log):
    while True:
        result = subprocess.run(["bash", "scripts/run_rebuild_guarded.sh", *command], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != 75:
            result.check_returncode()
            return
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    manifest = "results/manifests/sessions.jsonl"
    root = args.output / "blind_diarization"
    root.mkdir(parents=True, exist_ok=True)
    recordings = sorted(registered_ids("libricss"))
    if len(recordings) != 60 or args.workers < 1:
        raise ValueError("Expected complete LibriCSS roster and positive workers")

    def process(sid):
        folder = root / sid
        receipt = folder / "receipt.json"
        if not receipt.exists():
            with (root / (sid + ".log")).open("a") as log:
                run_guarded(["env", "PYTHONPATH=.runtime/spatiospectral", "CUDA_VISIBLE_DEVICES=",
                             ".venv/bin/python", "-m", "baselines.spatiospectral_diarization.paper_libricss",
                             manifest, sid, str(folder), "--resume-interrupted"], log)
        database = json.loads((folder / "database.json").read_text())["datasets"]["libricss"][sid]
        if database["speaker_id"] or database["onset"]["original_source"] or database["num_samples"]["original_source"]:
            raise ValueError(f"Found reference information in {sid}")
        if json.loads(receipt.read_text())["reference_provided_to_evaluator"] is not False:
            raise ValueError(f"Incorrect evaluation mode in {sid}")
        print(sid, flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(process, recordings))
    with (args.output / "blind_diarization_score.log").open("a") as log:
        run_guarded([".venv/bin/python", "-m", "evaluation.rebuild.libricss_paper_score", manifest,
                     str(root), str(args.output / "blind_diarization_score.json"), "--complete",
                     "--repeats", "results/rebuild/spatial_paper_libricss"], log)


if __name__ == "__main__":
    main()
