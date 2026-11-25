"""Verify the full forward and reversed VoxConverse acoustic runs one recording at a time."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import zlib

from common.file_hash import sha256_file
from evaluation.io import iter_jsonl


def read(path):
    return json.loads(path.read_text())


def compare(first, second, original_release, manifest):
    release = read(original_release)
    sources = release["sources"]["test"]["files"]
    roster = set(sources)
    if len(roster)!=232 or release["sources"]["test"]["exclusions"] or sha256_file(manifest)!=release["manifest_sha256"]:
        raise ValueError("Different test roster, audio or annotation source")
    reports = [read(d/"score.json") for d in (first,second)]
    native = [read(d/"nist_native.json") for d in (first,second)]
    orders = []
    for directory, report, nist in zip((first,second),reports,native,strict=True):
        path = directory/"inputs.jsonl"
        inputs = list(iter_jsonl(path))
        if (report["recordings"]!=232 or set(report["sessions"])!=roster or set(nist["sessions"])!=roster
                or nist["source_sha256"]!=report["predictions_sha256"] or not nist["all_match_printed_precision"]
                or nist["log_sha256"]!=sha256_file(directory/"nist_native.log.gz")
                or report["manifest_sha256"]!=release["manifest_sha256"] or report["inputs_sha256"]!=sha256_file(path)
                or len(inputs)!=232):
            raise ValueError("Missing or inconsistent inference or native score data")
        orders.append([r["session"] for r in inputs])
        for item in inputs:
            if set(item)!={"dataset","session","split","recordings"} or item["dataset"]!="voxconverse" or item["split"]!="test":
                raise ValueError("Reference leakage or different split in input manifest")
            mic, = item["recordings"]
            wave, = mic["audio_paths"]
            if mic["recording"]!="mono" or mic["channels"]!=1 or sha256_file(wave)!=sources[item["session"]]["audio_sha256"]:
                raise ValueError("Different original test audio")
    if orders != [sorted(roster),sorted(roster,reverse=True)] or reports[0]["checkpoint_sha256"]!=reports[1]["checkpoint_sha256"]:
        raise ValueError("Expected the same checkpoint evaluated in both full orders")
    archive = read(first/"archive.json")
    zipped = first/"predictions.jsonl.gz"
    if sha256_file(zipped)!=archive["compressed_sha256"] or archive["source_sha256"]!=reports[0]["predictions_sha256"]:
        raise ValueError("Wrong original archive")
    metadata = ("dataset","session","recording","seed","recording_seed","seed_policy","checkpoint_sha256",
                "feature_config","model_config","decision_thresholds","training_provenance","attention_backend")
    reverse_archive = read(second/"archive.json")
    reverse_zipped = second/"predictions.jsonl.gz"
    if (sha256_file(reverse_zipped)!=reverse_archive["compressed_sha256"]
            or reverse_archive["source_sha256"]!=reports[1]["predictions_sha256"]
            or list(reverse_archive["members"])!=orders[1]):
        raise ValueError("Wrong reverse-order archive")
    rows = {}
    forward_hash = hashlib.sha256()
    with gzip.open(zipped,"rb") as stream, reverse_zipped.open("rb") as backward:
        for sid,line in zip(orders[0],stream,strict=True):
            forward_hash.update(line)
            a=json.loads(line)
            offset, length=reverse_archive["members"][sid]
            backward.seek(offset)
            b=json.loads(zlib.decompress(backward.read(length),wbits=31))
            if (a["session"]!=sid or a["decision_thresholds"]!={"activity":.5,"existence":.5}
                    or any(a[k]!=b[k] for k in metadata)):
                raise ValueError(f"Incompatible source or settings: {sid}")
            segments = [Counter((s["speaker"],s["start"],s["end"]) for s in r["segments"]) for r in (a,b)]
            values = [r["existence_probabilities"] for r in (a,b)]
            counts = [next((i for i,v in enumerate(p) if v<=.5),len(p)) for p in values]
            if counts!=[a["estimated_count"],b["estimated_count"]] or counts!=[v["sessions"][sid]["estimated"] for v in reports]:
                raise ValueError(f"First-stop count differs from raw probabilities: {sid}")
            terms=("reference_speaker_seconds","miss_seconds","false_alarm_seconds","confusion_seconds")
            rows[sid]=dict(counts=counts, max_probability_change=max(abs(x-y) for x,y in zip(*values,strict=True)),
                           segments_only_in_first=(segments[0]-segments[1]).total(),
                           segments_only_in_second=(segments[1]-segments[0]).total(),
                           max_nist_component_change_seconds=max(abs(native[0]["sessions"][sid][t]-native[1]["sessions"][sid][t]) for t in terms))
    with gzip.open(reverse_zipped,"rb") as stream:
        reverse_hash=hashlib.file_digest(stream,"sha256")
    if [h.hexdigest() for h in (forward_hash,reverse_hash)] != [r["predictions_sha256"] for r in reports]:
        raise ValueError("Raw recordings or their order disagree with the scored output")
    return dict(recordings=len(rows), source_release_sha256=sha256_file(original_release),
                checkpoint_sha256=reports[0]["checkpoint_sha256"], input_sha256=[r["inputs_sha256"] for r in reports],
                prediction_sha256=[r["predictions_sha256"] for r in reports], score_sha256=[sha256_file(d/"score.json") for d in (first,second)],
                DER_percent=[100*r["DER"] for r in reports], crowded_DER_percent=[100*r["crowded"]["DER"] for r in reports],
                changed_counts=sum(len(set(v["counts"]))>1 for v in rows.values()),
                changed_interval_sets=sum(bool(v["segments_only_in_first"] or v["segments_only_in_second"]) for v in rows.values()),
                max_probability_change=max(r["max_probability_change"] for r in rows.values()), sessions=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("first","second","release","manifest","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    result=compare(a.first,a.second,a.release,a.manifest)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
