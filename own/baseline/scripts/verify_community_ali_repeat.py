"""Compare full original-wave Community-1 repeats and their per-meeting score components."""
import argparse
import json
from pathlib import Path
import re

from common.file_hash import sha256_file


def verify(proof, dataset="ali"):
    if dataset == "ali":
        folders = [proof/"community_ali_far", proof/"community_ali_repeat"]
        paths = [proof/"community_ali_score.json", proof/"community_ali_repeat_score.json"]
    elif dataset == "aishell":
        folders = [proof/"community_aishell", proof/"community_aishell_reverse"]
        paths = [proof/(folder.name+"_score.json") for folder in folders]
    else:
        raise ValueError(f"Unknown corpus {dataset}")
    scores = [json.loads(path.read_text()) for path in paths]
    roster = set(scores[0]["meetings"])
    if len(roster) != 20 or any(set(s["meetings"]) != roster for s in scores):
        raise ValueError(f"Incorrect {dataset} test splits")
    orders, logs = [], []
    for folder in folders:
        path = folder.with_suffix(".log")
        log = path.read_text().splitlines()
        order = [line.split()[0] for line in log if line.split() and line.split()[0] in roster]
        if (len(order) != len(roster) or set(order) != roster
                or {p.stem for p in folder.glob("*.json")} != roster):
            raise ValueError(f"Incomplete acoustic inference in {folder}")
        orders.append(order)
        logs.append(sha256_file(path))
    if orders[0] != orders[1][::-1]:
        raise ValueError("Expected reversed execution order")
    meetings = {}
    for sid in sorted(roster):
        raw = [folder/(sid+".json") for folder in folders]
        predictions = [json.loads(path.read_text()) for path in raw]
        rows = [s["meetings"][sid] for s in scores]
        for path, pred, row in zip(raw, predictions, rows, strict=True):
            if (sha256_file(path) != row["prediction_sha256"] or pred["audio_sha256"] != row["source_sha256"]
                    or pred["input_seconds"] != row["seconds"]):
                raise ValueError(f"Scored a different waveform or output for {sid}")
        if (predictions[0]["audio_sha256"] != predictions[1]["audio_sha256"] or
                rows[0]["references"] != rows[1]["references"] or
                predictions[0]["segments"] != predictions[1]["segments"]):
            raise ValueError(f"Acoustic segments or scoring components changed for {sid}")
        meetings[sid] = dict(audio_sha256=predictions[0]["audio_sha256"], segments=len(predictions[0]["segments"]),
                             output_sha256=[row["prediction_sha256"] for row in rows])
    if (scores[0]["DER_percent"] != scores[1]["DER_percent"] or
            scores[0]["release_receipt_sha256"] != scores[1]["release_receipt_sha256"]):
        raise ValueError("Different release or aggregate scores")
    result = dict(meetings=meetings, equal_meetings=len(meetings), orders=orders, inference_logs_sha256=logs,
                  score_sha256=[sha256_file(p) for p in paths], DER_percent=scores[0]["DER_percent"])
    if dataset == "aishell":
        runs = []
        for folder, score_path in zip(folders, paths, strict=True):
            nist = proof/(folder.name+"_nist.json")
            verified = json.loads(nist.read_text())
            if (set(verified["sessions"]) != roster or verified["score_sha256"] != sha256_file(score_path)
                    or verified["native_log_sha256"] != sha256_file(nist.with_suffix(".log.gz"))):
                raise ValueError(f"Incomplete NIST verification for {folder}")
            match = re.search(r"^(/[^\n]+?)/lib/python[0-9.]+/site-packages/pyannote/",
                              folder.with_suffix(".log").read_text(), re.M)
            if not match:
                raise ValueError(f"No installation path in {folder} inference log")
            runs.append(dict(installation=match[1], nist_sha256=sha256_file(nist),
                             NIST_DER_percent=verified["NIST_DER_percent"]))
            for sid in roster:
                row = verified["sessions"][sid]
                saved_rttm = folder/(sid+".rttm")
                if row["prediction_sha256"] != sha256_file(folder/(sid+".json")):
                    raise ValueError(f"Different NIST input for {sid}")
                meetings[sid].setdefault("rttm_sha256", []).append(sha256_file(saved_rttm))
                prior = meetings[sid].setdefault("nist_seconds", row["components"])
                if prior != row["components"]:
                    raise ValueError(f"Different native error seconds for {sid}")
        if (runs[0]["installation"] == runs[1]["installation"] or
                any(len(set(row["rttm_sha256"])) != 1 for row in meetings.values())):
            raise ValueError("Missing distinct Community-1 installations or divergent actual RTTMs")
        result.update(runs=runs, total_segments=sum(r["segments"] for r in meetings.values()))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--dataset", choices=("ali","aishell"), default="ali")
    args = p.parse_args()
    result = verify(args.proof, args.dataset)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
