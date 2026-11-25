"""Replay first-stop estimates on complete registered NOTSOFAR or VoxConverse tests."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from baselines.beyond_der.train import select_recording
from evaluation.io import digest, iter_jsonl, read_jsonl, write_jsonl
from evaluation.metrics import diarization
from scripts.archive_beyond_predictions import open_predictions

TEST_COUNTS = {"notsofar": 129, "voxconverse": 232, "aishell4": 20, "ami-sdm": 16, "ami-mix": 16,
               "alimeeting-near": 20, "alimeeting-far": 20, "magicdata-ramc": 43}


def isolated(command, rows, predictions, contract):
    parts = predictions.parent/"recordings"
    parts.mkdir(exist_ok=True)
    with (parts/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        registration = parts/"inputs.json"
        if registration.exists() and json.loads(registration.read_text()) != contract:
            raise ValueError("Different input, checkpoint, implementation or environment in resumed inference")
        if not registration.exists():
            if any(parts.glob("*.jsonl")):
                raise ValueError("Existing isolated predictions without a run registration")
            temporary = registration.with_suffix(".tmp")
            temporary.write_text(json.dumps(contract))
            temporary.replace(registration)
        with tempfile.TemporaryDirectory(dir=parts) as name:
            stage = Path(name)
            with (stage/"joined").open("wb") as joined:
                for row in rows:
                    sid = row["session"]
                    part = parts/(sid+".jsonl")
                    fingerprint = part.with_suffix(".sha256")
                    if not fingerprint.exists():
                        scratch = stage/(sid+".jsonl")
                        subprocess.run([*command,"--session",sid,"--output",str(scratch)],check=True)
                        expected = digest(scratch)
                        scratch.replace(part)
                        scratch_hash = stage/fingerprint.name
                        scratch_hash.write_text(expected+"\n")
                        scratch_hash.replace(fingerprint)
                    if digest(part) != fingerprint.read_text().strip():
                        raise ValueError(f"Changed saved prediction bytes for {sid}")
                    output, = read_jsonl(part)
                    if (output["session"] != sid or output["dataset"] != row["dataset"] or
                            output["checkpoint_sha256"] != contract["checkpoint"] or
                            output["recording"] != row["recordings"][0]["recording"]):
                        raise ValueError(f"Changed isolated inference for {sid}")
                    with part.open("rb") as stream:
                        shutil.copyfileobj(stream,joined)
            (stage/"joined").replace(predictions)


def summarize(rows):
    if not rows:
        return dict(recordings=0, estimated_count_histogram={}, DER=None, exact=None, within_one=None, signed_count_bias=None)
    denom = sum(r["reference_speaker_seconds"] for r in rows)
    errors = sum(r["miss_seconds"] + r["confusion_seconds"] + r["false_alarm_seconds"] for r in rows)
    distance = [abs(r["estimated"] - r["reference"]) for r in rows]
    return dict(recordings=len(rows), estimated_count_histogram=Counter(r["estimated"] for r in rows),
                DER=errors/denom, exact=sum(d==0 for d in distance)/len(rows),
                within_one=sum(d<=1 for d in distance)/len(rows),
                signed_count_bias=sum(r["estimated"] - r["reference"] for r in rows)/len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--manifest", type=Path, default=Path("results/manifests/sessions.jsonl"))
    parser.add_argument("--dataset", choices=TEST_COUNTS, default="notsofar")
    parser.add_argument("--split", choices=("test","dev"), default="test",
                        help="Development partitions are registered for VoxConverse, RAMC and AliMeeting far.")
    parser.add_argument("--rescore-to", type=Path, help="Independently score saved predictions in output and write a separate report")
    parser.add_argument("--memory-efficient-attention", action="store_true")
    parser.add_argument("--reverse", action="store_true", help="Process the same registered recordings in reverse order")
    parser.add_argument("--isolate-recordings", action="store_true", help="Release the CPU process and all audio buffers between complete recordings")
    parser.add_argument("--resume",action="store_true",help="Reuse complete registered isolated recordings")
    args = parser.parse_args()
    if args.resume and (not args.isolate_recordings or args.rescore_to):
        parser.error("--resume requires isolated inference")
    manifest = args.manifest
    dev_counts = {"voxconverse":41,"magicdata-ramc":19,"alimeeting-far":8}
    if args.split == "dev" and args.dataset not in dev_counts:
        parser.error("No registered development set for this dataset")
    cohort = [s for s in iter_jsonl(manifest) if s["dataset"] == args.dataset and s["split"] == args.split]
    sessions = {s["session"]: s for s in cohort}
    if args.dataset == "alimeeting-far":
        receipts = Path("results/audit_16/confirm_20261125")
        receipt = receipts / ("ali_original_dev.json" if args.split == "dev" else "ali_far_test_native_refs.json")
        release = json.loads(receipt.read_text())
        if (release["split"] != args.split or digest(manifest) != release["manifest_sha256"]
                or sessions.keys() != release["recordings"].keys() or sessions.keys() != release["annotations"].keys()):
            raise ValueError("Different original AliMeeting partition or labels")
        for sid, row in sessions.items():
            mic, = row["recordings"]
            path, = mic["audio_paths"]
            audio = release["recordings"][sid]
            if path != audio["path"] or mic["channels"] != 1 or digest(path) != audio["mono_sha256"]:
                raise ValueError(f"Changed AliMeeting eight-channel mean in {sid}")
    if args.split == "dev" and args.dataset == "voxconverse":
        release = json.loads(Path("results/audit_16/web/beyond_voxconverse.json").read_text())
        original = release["sources"]["dev"]
        registered = {sid for sid, r in original["files"].items() if r["fold"]=="dev" and sid not in original["exclusions"]}
        if digest(manifest) != release["manifest_sha256"] or sessions.keys() != registered:
            raise ValueError("VoxConverse development draw differs from the fixed 80:20 split")
    if args.split == "dev" and args.dataset == "magicdata-ramc":
        release = json.loads(Path("results/audit_16/confirm_20261125/ramc_all_partitions.json").read_text())
        if (sessions.keys() != set(release["splits"]["dev"])
                or digest(manifest) != release["partition_sha256"]["dev"]["manifest"]):
            raise ValueError("RAMC development references differ from the verified original population")
    expected_count = dev_counts[args.dataset] if args.split == "dev" else TEST_COUNTS[args.dataset]
    if len(sessions) != len(cohort) or len(sessions) != expected_count:
        raise ValueError("Changed registered split")
    inputs = args.output / "inputs.jsonl"
    predictions = args.output / "predictions.jsonl"
    rows = []
    for sid, session in sorted(sessions.items(), reverse=args.reverse):
        recording = select_recording(session)
        rows.append(dict(dataset=args.dataset, session=sid, split=args.split, recordings=[recording]))
    if args.rescore_to:
        if read_jsonl(inputs) != rows:
            raise ValueError("Saved inference inputs differ from the registered roster")
        if args.rescore_to.exists():
            raise FileExistsError(args.rescore_to)
    else:
        args.output.mkdir(parents=True, exist_ok=args.resume)
        if inputs.exists():
            if read_jsonl(inputs) != rows:
                raise ValueError("Different registered acoustic input order")
        else:
            with tempfile.TemporaryDirectory(dir=args.output) as folder:
                temp_inputs = Path(folder)/inputs.name
                write_jsonl(temp_inputs,rows)
                temp_inputs.replace(inputs)
        command = [
            sys.executable, "-m", "baselines.beyond_der.run", "infer", "--manifest", str(inputs),
            "--checkpoint", str(args.checkpoint), "--dataset", args.dataset, "--split", args.split,
            "--device", args.device, "--run-id", "count-transfer",
            *(["--memory-efficient-attention"] if args.memory_efficient_attention else []),
        ]
        if args.isolate_recordings:
            import torch
            contract = dict(inputs=digest(inputs),manifest=digest(manifest),checkpoint=digest(args.checkpoint),
                            python=sys.executable,torch=str(torch.__version__),device=args.device,
                            memory_efficient_attention=args.memory_efficient_attention,
                            code={name:digest(Path("baselines/beyond_der")/name)
                                  for name in ("model.py","data.py","losses.py","run.py")})
            isolated(command,rows,predictions,contract)
        else:
            subprocess.run([*command, "--output", str(predictions)], check=True)
    scores = {}
    weights = digest(args.checkpoint)
    expected_backend = "pytorch_full_context_flash_sdpa" if args.memory_efficient_attention else "pytorch_native"
    source_hash = hashlib.sha256()
    with open_predictions(args.output) as stream:
        for line in stream:
            source_hash.update(line)
            if not line.strip():
                continue
            r = json.loads(line)
            sid = r["session"]
            if r.get("attention_backend", "pytorch_native") != expected_backend:
                raise ValueError(f"Saved attention backend differs from requested configuration: {sid}")
            if sid in scores or r["checkpoint_sha256"] != weights or r["recording"] != select_recording(sessions[sid])["recording"]:
                raise ValueError("Inconsistent prediction identity")
            truth = sessions[sid]["utterances"]
            metric = diarization(truth, r["segments"], sessions[sid]["uem"], 0., False)
            scores[sid] = dict(estimated=r["estimated_count"], reference=len({u["speaker"] for u in truth}),
                               existence_probabilities=r["existence_probabilities"], **metric)
    previous = args.output / "score.json"
    if args.rescore_to and (previous.exists() or not predictions.exists()):
        if source_hash.hexdigest() != json.loads(previous.read_text())["predictions_sha256"]:
            raise ValueError("Scored predictions differ from the original execution")
    if set(scores) != set(sessions):
        raise ValueError("Incomplete recording set")
    crowded = [r for r in scores.values() if 5 <= r["reference"] <= 8]
    report = dict(scope=f"All {len(sessions)} {args.dataset} {args.split} recordings, first-stop threshold 0.5",
                  checkpoint_sha256=weights, manifest_sha256=digest(manifest), inputs_sha256=digest(inputs),
                  predictions_sha256=source_hash.hexdigest(), **summarize(list(scores.values())),
                  at_most_eight=summarize([r for r in scores.values() if r["reference"] <= 8]),
                  crowded=summarize(crowded), sessions=scores)
    if args.split != "test":
        report["split"] = args.split
    if args.memory_efficient_attention:
        report["attention_backend"] = expected_backend
    report_path = args.rescore_to or args.output / "score.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
