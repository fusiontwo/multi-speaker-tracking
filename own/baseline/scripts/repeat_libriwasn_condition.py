"""Re-decode a fully scored LibriWASN Table 1 condition, then compare all three blind estimation stages."""
import argparse
import fcntl
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from common.file_hash import sha256_file
from scripts.score_libriwasn_diarization import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "primary_predictions", "primary_score", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    primary = json.loads(args.primary_score.read_text())
    room, setup = primary["room"], primary["setup"]
    published = primary["published_condition"]
    order = sorted(primary["prediction_receipts"], reverse=True)
    if (len(order) != 10 or published["meetings"] != 10 or set(order) != set(primary["verified_inputs"])
            or args.primary_predictions.parts[-2:] != (room, setup)
            or (args.output/room/setup).resolve() == args.primary_predictions.resolve()):
        raise ValueError("Require a complete reference condition and a new or registered replay directory")
    from baselines.spatiospectral_diarization.paper_libricss import local_paths
    from baselines.spatiospectral_diarization.run import WEIGHT_SHA
    local_paths()
    registration = dict(room=room, setup=setup, condition=published["condition"], order=order,
                        primary_score_sha256=sha256_file(args.primary_score),
                        python_executable=sys.executable, python_version=platform.python_version(), torch=metadata.version("torch"),
                        torch_path=util.find_spec("torch").origin, pythonpath=os.environ.get("PYTHONPATH"),
                        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                        python_hash_seed=os.environ.get("PYTHONHASHSEED"),
                        embedding_sha256=WEIGHT_SHA, source_sha256={p:sha256_file(p) for p in (
                            "baselines/spatiospectral_diarization/paper_libriwasn.py",
                            "vendor/spatiospectral_diarization/spatiospectral_diarization/interspeech_25_final.py")})
    args.output.mkdir(exist_ok=True, parents=True)
    lock = (args.output/".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    contract = args.output/"registration.json"
    if contract.exists():
        if json.loads(contract.read_text()) != registration:
            raise ValueError("Replay source, model, environment or roster changed")
    else:
        if any(p.name not in {".lock", "registration.tmp"} for p in args.output.iterdir()):
            raise ValueError("Cannot reuse outputs without a recording registration")
        temporary = contract.with_suffix(".tmp")
        temporary.write_text(json.dumps(registration, indent=2)+"\n")
        temporary.replace(contract)
    base = args.output/room/setup
    for sid in order:
        log = args.output/(sid+".log")
        command = ["bash", "scripts/run_rebuild_guarded.sh", "env",
                   *(f"{key}={os.environ[key]}" for key in ("PYTHONPATH", "CUDA_VISIBLE_DEVICES", "PYTHONHASHSEED", "SLURM_STEP_NUM_TASKS")),
                   sys.executable, "-u", "-m", "baselines.spatiospectral_diarization.paper_libriwasn",
                   str(args.audio/room/sid), str(base/sid), "--setup", setup]
        with log.open("a") as stream:
            while True:
                status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
                if status != 75:
                    break
                time.sleep(30)
        if status or not (base/sid/"complete.json").is_file():
            raise RuntimeError(f"Acoustic run failed for {sid}, see {log}")
    result = score(args.audio, base, args.output/"scoring", False, published["condition"])
    if result["verified_inputs"] != primary["verified_inputs"]:
        raise ValueError("Replay used different audio, annotations or inference database")
    changes = {}
    for sid in order:
        prev = args.primary_predictions/sid/"complete.json"
        if sha256_file(prev) != primary["prediction_receipts"][sid]:
            raise ValueError(f"Changed primary receipt for {sid}")
        first = json.loads(prev.read_text())["outputs"]
        second = json.loads((base/sid/"complete.json").read_text())["outputs"]
        changes[sid] = [stage for stage, digest in first.items() if second[stage] != digest]
    target = args.output/"comparison.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(registration_sha256=sha256_file(contract), primary_sha256=sha256_file(args.primary_score),
                                         repeat_sha256=sha256_file(args.output/"scoring/score.json"),
                                         DER_percent=[p["results"]["all"]["full"]["DER_percent"] for p in (primary, result)],
                                         changed_files=changes), indent=2)+"\n")
    temporary.replace(target)


if __name__ == "__main__":
    main()
