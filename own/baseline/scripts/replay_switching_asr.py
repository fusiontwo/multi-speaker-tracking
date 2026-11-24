"""Consume completed seven-channel GSS recordings and score the entire fixed LibriCSS roster."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gss", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--initialization", choices=["time", "estimated-tf"], default="time")
    parser.add_argument("--beamformer", choices=["segment","switching"], default="switching")
    parser.add_argument("--activity-framing", choices=["center","upstream-majority"], default="center")
    args = parser.parse_args()
    ids = set(json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"])
    name = args.beamformer + ("_tf" if args.initialization == "estimated-tf" else "")
    if args.activity_framing != "center":
        name += "_majority"
    predictions = args.output / (name + "_asr")
    predictions.mkdir(parents=True, exist_ok=True)
    model = ".runtime/repro16_espnet/from_officials.zip"
    cache = ".runtime/repro16_espnet/cache"
    manifest = "results/manifests/sessions.jsonl"
    bootstrap = (
        'import runpy,sys;sys.path.append(".venv/lib/python3.11/site-packages");'
        'runpy.run_module("evaluation.rebuild.libricss_gss_asr",run_name="__main__")'
    )
    while missing := ids - {p.stem for p in predictions.glob("*.json")}:
        ready = sorted(s for s in missing if (args.gss / s / "receipt.json").is_file())
        if not ready:
            time.sleep(20)
            continue
        sid = ready[0]
        receipt = json.loads((args.gss/sid/"receipt.json").read_text())
        if (receipt.get("beamformer", "segment") != args.beamformer or
                receipt.get("initialization", "time") != args.initialization or
                receipt.get("activity_framing", "center") != args.activity_framing):
            raise ValueError(f"Different separation condition at {sid}")
        with tempfile.TemporaryDirectory(dir=predictions) as tmp:
            stage = Path(tmp) / "prediction.json"
            command = [
                "bash", "scripts/run_rebuild_guarded.sh", "--gpu", "env",
                "SLURM_STEP_NUM_TASKS=1", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1",
                "PYTHONPATH=.runtime/repro16_espnet_deps:.runtime/spatiospectral",
                ".venv-gpu/bin/python", "-c", bootstrap, model, str(args.gss / sid),
                manifest, cache, str(stage), "--gpu",
            ]
            with (predictions / (sid + ".log")).open("a") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode == 75:
                time.sleep(20)
                continue
            result.check_returncode()
            stage.rename(predictions / (sid + ".json"))
        print(sid, flush=True)
    subprocess.run([
        ".venv/bin/python", "-m", "scripts.reproduce_libricss_gss", "score",
        manifest, "results/rebuild/spatial_paper_libricss", str(args.gss), str(predictions),
        "--recognition-device", "cuda", "--beamformer", args.beamformer, "--activity-framing", args.activity_framing,
        "--initialization", args.initialization, "--output", str(args.output / (name + "_score.json")),
    ], check=True)


if __name__ == "__main__":
    main()
