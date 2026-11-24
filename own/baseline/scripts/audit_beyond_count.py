"""Replay first-stop estimates on complete registered NOTSOFAR or VoxConverse tests."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

from baselines.beyond_der.train import select_recording
from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.metrics import diarization

TEST_COUNTS = {"notsofar": 129, "voxconverse": 232, "aishell4": 20, "ami-sdm": 16, "ami-mix": 16, "alimeeting-near": 20, "magicdata-ramc": 43}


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
                        help="The registered VoxConverse development draw is available for validation.")
    parser.add_argument("--rescore-to", type=Path, help="Independently score saved predictions in output and write a separate report")
    parser.add_argument("--memory-efficient-attention", action="store_true")
    parser.add_argument("--reverse", action="store_true", help="Process the same registered recordings in reverse order")
    parser.add_argument("--isolate-recordings", action="store_true", help="Release the CPU process and all audio buffers between complete recordings")
    args = parser.parse_args()
    manifest = args.manifest
    if args.split == "dev" and args.dataset != "voxconverse":
        parser.error("Only VoxConverse has a registered development draw in this runner")
    cohort = [s for s in read_jsonl(manifest) if s["dataset"] == args.dataset and s["split"] == args.split]
    sessions = {s["session"]: s for s in cohort}
    if args.split == "dev":
        release = json.loads(Path("results/audit_16/web/beyond_voxconverse.json").read_text())
        original = release["sources"]["dev"]
        registered = {sid for sid, r in original["files"].items() if r["fold"]=="dev" and sid not in original["exclusions"]}
        if digest(manifest) != release["manifest_sha256"] or sessions.keys() != registered:
            raise ValueError("VoxConverse development draw differs from the fixed 80:20 split")
    expected_count = 41 if args.split == "dev" else TEST_COUNTS[args.dataset]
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
        args.output.mkdir(parents=True, exist_ok=False)
        write_jsonl(inputs, rows)
        command = [
            sys.executable, "-m", "baselines.beyond_der.run", "infer", "--manifest", str(inputs),
            "--checkpoint", str(args.checkpoint), "--dataset", args.dataset, "--split", args.split,
            "--device", args.device, "--run-id", "count-transfer",
            *(["--memory-efficient-attention"] if args.memory_efficient_attention else []),
        ]
        if args.isolate_recordings:
            with predictions.with_suffix(".partial").open("xb") as joined:
                for row in rows:
                    part = args.output / (row["session"] + ".jsonl")
                    subprocess.run([*command, "--session", row["session"], "--output", str(part)], check=True)
                    output, = read_jsonl(part)
                    if output["session"] != row["session"]:
                        raise ValueError("Unexpected session in isolated inference")
                    with part.open("rb") as stream:
                        shutil.copyfileobj(stream, joined)
                    joined.flush()
                    part.unlink()
            predictions.with_suffix(".partial").replace(predictions)
        else:
            subprocess.run([*command, "--output", str(predictions)], check=True)
    scores = {}
    weights = digest(args.checkpoint)
    expected_backend = "pytorch_full_context_flash_sdpa" if args.memory_efficient_attention else "pytorch_native"
    for r in read_jsonl(predictions):
        sid = r["session"]
        if r.get("attention_backend", "pytorch_native") != expected_backend:
            raise ValueError(f"Saved attention backend differs from requested configuration: {sid}")
        if sid in scores or r["checkpoint_sha256"] != weights or r["recording"] != select_recording(sessions[sid])["recording"]:
            raise ValueError("Inconsistent prediction identity")
        truth = sessions[sid]["utterances"]
        metric = diarization(truth, r["segments"], sessions[sid]["uem"], 0., False)
        scores[sid] = dict(estimated=r["estimated_count"], reference=len({u["speaker"] for u in truth}),
                           existence_probabilities=r["existence_probabilities"], **metric)
    if set(scores) != set(sessions):
        raise ValueError("Incomplete recording set")
    crowded = [r for r in scores.values() if 5 <= r["reference"] <= 8]
    report = dict(scope=f"All {len(sessions)} {args.dataset} {args.split} recordings, first-stop threshold 0.5",
                  checkpoint_sha256=weights, manifest_sha256=digest(manifest), inputs_sha256=digest(inputs),
                  predictions_sha256=digest(predictions), **summarize(list(scores.values())),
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
