"""Score identical held-out RAMC predictions with both publisher-event and registered-participant references."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from evaluation.io import digest, read_jsonl
from experiments.beyond_der_ami_analysis import nist_score
from scripts.archive_beyond_predictions import open_predictions


def compare(replay, control, labels, output):
    score = json.loads((replay/"score.json").read_text())
    source_hash = hashlib.sha256()
    registered = json.loads((labels/"supervision.json").read_text())
    manifest = labels/"train_dev.jsonl"
    reference = {r["session"]:r for r in read_jsonl(manifest) if r["dataset"]=="magicdata-ramc" and r["split"]=="dev"}
    native = {r["session"]:r for r in read_jsonl("data_external/magicdata_ramc/train_dev/dev.jsonl")}
    if (set(native)!=set(reference) or len(native)!=19 or set(score["sessions"])!=set(native)
            or digest(manifest)!=registered["manifest_sha256"]):
        raise ValueError("Incomplete matched development cohort")
    earlier = {r["session"]:r for r in json.loads((control/"validation_001.json").read_text()) if r["dataset"]=="magicdata-ramc"}
    recorded = json.loads((control/"score.json").read_text())
    if (recorded["files_sha256"]["epoch_001.pt"]!=score["checkpoint_sha256"] or set(earlier)!=set(native)
            or digest(control/"validation_001.json")!=recorded["files_sha256"]["validation_001.json"]):
        raise ValueError("Different training checkpoint or control population")
    result = {}
    log = output.with_suffix(".log.gz")
    with gzip.open(log,"wt") as audit,tempfile.TemporaryDirectory() as folder,open_predictions(replay) as stream:
        work=Path(folder)
        for line in stream:
            source_hash.update(line)
            pred = json.loads(line)
            sid=pred["session"]
            if sid in result or pred["checkpoint_sha256"]!=score["checkpoint_sha256"]:
                raise ValueError("Changed repeated prediction")
            first=native[sid]
            if (first["recordings"]!=reference[sid]["recordings"] or first["uem"]!=reference[sid]["uem"] or
                    [u for u in first["utterances"] if u["speaker"]!="G00000000"]!=reference[sid]["utterances"]):
                raise ValueError("Different paired waveform, scoring clock or participant labels")
            uem=work/"dev.uem"
            uem.write_text("".join(f"{sid} 1 {a:.9f} {b:.9f}\n" for a,b in first["uem"]))
            row=dict(estimated=pred["estimated_count"],training_run_count=earlier[sid]["estimated_count"])
            for arm,turns in (("events_included",first["utterances"]),("participants",reference[sid]["utterances"])):
                ref=work/"reference.rttm"
                ref.write_text("".join(f"SPEAKER {sid} 1 {t['start']:.9f} {t['end']-t['start']:.9f} <NA> <NA> {t['speaker']} <NA> <NA>\n" for t in turns))
                row[arm]=nist_score(sid,pred,ref,uem,work,audit)
            result[sid]=row
    if set(result)!=set(native) or source_hash.hexdigest()!=score["predictions_sha256"]:
        raise ValueError("Missing paired results")
    summary={}
    for arm in ("events_included","participants"):
        parts={k:sum(row[arm][k] for row in result.values()) for k in ("miss_seconds","false_alarm_seconds","confusion_seconds","reference_speaker_seconds")}
        summary[arm]=dict(components=parts,DER_percent=100*(parts["miss_seconds"]+parts["false_alarm_seconds"]+parts["confusion_seconds"])/parts["reference_speaker_seconds"])
    return dict(recordings=len(result),sessions=result,summary=summary,source_sha256=source_hash.hexdigest(),
                training_validation_sha256=digest(control/"validation_001.json"),labels_sha256=digest(labels/"supervision.json"),
                checkpoint_sha256=score["checkpoint_sha256"],md_eval_sha256=digest("vendor/dscore/scorelib/md-eval-22.pl"),
                md_eval_log_sha256=digest(log))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("replay","control","labels","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    r=compare(a.replay,a.control,a.labels,a.output)
    with a.output.open("x") as stream:
        json.dump(r,stream,indent=2)
        stream.write("\n")
    print(r["summary"])
