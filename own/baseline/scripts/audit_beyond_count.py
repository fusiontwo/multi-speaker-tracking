"""Replay count estimates on all 129 registered NOTSOFAR test meetings with one fixed device each."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from baselines.beyond_der.train import select_recording
from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.metrics import diarization


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    manifest = Path("results/manifests/sessions.jsonl")
    sessions = {s["session"]: s for s in read_jsonl(manifest) if s["dataset"] == "notsofar" and s["split"] == "test"}
    if len(sessions) != 129:
        raise ValueError("Changed NOTSOFAR transfer split")
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = args.output / "inputs.jsonl"
    predictions = args.output / "predictions.jsonl"
    rows = []
    for sid, session in sorted(sessions.items()):
        recording = select_recording(session)
        rows.append(dict(dataset="notsofar", session=sid, split="test", recordings=[recording]))
    write_jsonl(inputs, rows)
    subprocess.run([
        sys.executable, "-m", "baselines.beyond_der.run", "infer", "--manifest", str(inputs),
        "--checkpoint", str(args.checkpoint), "--dataset", "notsofar", "--split", "test",
        "--output", str(predictions), "--device", args.device, "--run-id", "count-transfer",
    ], check=True)
    scores = {}
    weights = digest(args.checkpoint)
    for r in read_jsonl(predictions):
        sid = r["session"]
        if sid in scores or r["checkpoint_sha256"] != weights or r["recording"] != select_recording(sessions[sid])["recording"]:
            raise ValueError("Inconsistent prediction identity")
        truth = sessions[sid]["utterances"]
        metric = diarization(truth, r["segments"], sessions[sid]["uem"], 0., False)
        scores[sid] = dict(estimated=r["estimated_count"], reference=len({u["speaker"] for u in truth}),
                           existence_probabilities=r["existence_probabilities"], **metric)
    if set(scores) != set(sessions):
        raise ValueError("Incomplete recording set")
    denom = sum(r["reference_speaker_seconds"] for r in scores.values())
    errors = sum(r["miss_seconds"] + r["confusion_seconds"] + r["false_alarm_seconds"] for r in scores.values())
    distance = [abs(r["estimated"] - r["reference"]) for r in scores.values()]
    report = dict(scope="Local 129-meeting transfer, first-stop threshold 0.5, one estimated count per meeting",
                  checkpoint_sha256=weights, manifest_sha256=digest(manifest), inputs_sha256=digest(inputs),
                  predictions_sha256=digest(predictions), estimated_count_histogram=Counter(r["estimated"] for r in scores.values()),
                  DER=errors / denom, exact=sum(d == 0 for d in distance)/len(distance),
                  within_one=sum(d <= 1 for d in distance)/len(distance), sessions=scores)
    (args.output / "score.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
