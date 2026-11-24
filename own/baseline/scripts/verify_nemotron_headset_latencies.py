"""Recompute AMI headset DER and speaker counts from every original emitted RTTM at the three paper latencies."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from evaluation.io import digest, read_jsonl, read_rttm_recording
from evaluation.metrics import diarization

# Latency order here follows Table 1, not the scores in the local runs.
LATENCIES = ("30.4", "1.04", "0.32")
EXPECTED = {g+l for g in ("EN2002", "ES2004", "IS1009", "TS3003") for l in "abcd"}


def evaluate(inputs, folder, paper):
    text = subprocess.check_output(["pdftotext", "-layout", str(paper), "-"], text=True)
    targets = {}
    for line in text.splitlines():
        match = re.match(r"\s*Nemotron 3 Diarization\s+(30\.4|1\.04|0\.32) s\s+((?:\d+\.\d+\s+){7}\d+\.\d+)\s*$", line)
        if match:
            values = match[2].split()
            targets[match[1]] = float(values[4])
    if set(targets) != set(LATENCIES):
        raise ValueError("Expected the three published AMI MHM cells")
    roster = json.loads((inputs/"input_receipt.json").read_text())
    if set(roster["recordings"]) != EXPECTED or digest(inputs/"manifest.jsonl") != roster["manifest_sha256"]:
        raise ValueError("Changed headset roster or manifest")
    items = read_jsonl(inputs/"manifest.jsonl")
    if len(items) != 16:
        raise ValueError("Incomplete AMI MHM input")
    refs = {}
    for row in items:
        sid = Path(row["rttm_filepath"]).stem
        if sid in refs or any(digest(row[key])!=roster["recordings"][sid][key]
                              for key in ("audio_filepath","rttm_filepath","uem_filepath")):
            raise ValueError("Duplicate input or a modified original")
        regions = [line.split() for line in Path(row["uem_filepath"]).read_text().splitlines()]
        if any(r[:2] != [sid,"1"] for r in regions):
            raise ValueError("Unexpected scored region ID")
        refs[sid] = (read_rttm_recording(Path(row["rttm_filepath"]),sid),
                     [[float(r[2]),float(r[3])] for r in regions])
    reports = {}
    terms = ("reference_speaker_seconds", "miss_seconds", "false_alarm_seconds", "confusion_seconds")
    for latency in LATENCIES:
        run = folder/("ami-mhm_"+latency)
        score = json.loads((run/"score.json").read_text())
        if set(score["hypothesis_sha256"]) != {s+".rttm" for s in EXPECTED}:
            raise ValueError("Incomplete NeMo hypotheses")
        by_recording = {}
        for sid,(ref,uem) in refs.items():
            hyp = run/"rttm"/(sid+".rttm")
            if digest(hyp)!=score["hypothesis_sha256"][hyp.name]:
                raise ValueError("Changed native RTTM")
            m = diarization(ref,read_rttm_recording(hyp,sid),uem)
            by_recording[sid]={key:m[key] for key in (*terms,"exact_count","count_absolute_error","DER")}
        values = [sum(r[key] for r in by_recording.values()) for key in terms]
        der = 100*sum(values[1:])/values[0]
        sca = sum(r["exact_count"] for r in by_recording.values())/16
        mae = sum(r["count_absolute_error"] for r in by_recording.values())/16
        reports[latency] = dict(published_DER_percent=targets[latency], independent_DER_percent=der,
                 native_DER_percent=100*score["native_der"], dscore_DER_percent=score["dscore_DER_percent"],
                 independent_SCA_percent=100*sca, independent_count_MAE=mae,
                 native_count_metrics_match=(sca,mae)==(score["speaker_count_accuracy"],score["speaker_count_mae"]),
                 independent_minus_dscore_pp=der-score["dscore_DER_percent"],
                 native_score_sha256=digest(run/"score.json"), author_log_sha256=digest(run/"author.log"), sessions=by_recording)
    return dict(paper_sha256=digest(paper),input_receipt_sha256=digest(inputs/"input_receipt.json"),
                source_sha256=digest(__file__),meetings=sorted(EXPECTED),results=reports)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","folder","paper","output"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    result=evaluate(a.inputs,a.folder,a.paper)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print({k:{n:v for n,v in r.items() if n!="sessions"} for k,r in result["results"].items()})
