"""Rescore paired recognition runs and bind each transcript to its original separation waveform receipt."""
import argparse
import json
from pathlib import Path

from evaluation.io import digest, read_jsonl
from scripts.reproduce_libricss_gss import independent_counts


def compare(manifest, waveforms, control, before, after):
    old, new = [json.loads(p.read_text()) for p in (before,after)]
    sid = new["session"]
    waves = json.loads(waveforms.read_text())["meetings"][sid]
    for key in ("session","asr_archive_sha256","reference_sha256","configuration","normalization"):
        if old[key] != new[key]:
            raise ValueError(f"Different ASR condition: {key}")
    if [r["gss_receipt_sha256"] for r in (old,new)] != waves["separation_receipt_sha256"]:
        raise ValueError("Transcripts refer to different separation runs")
    device = old.get("recognition_device")
    if device is None:
        paired = json.loads(control.read_text())["paired"]
        if not any(record["session"] == sid and record["cpu_result_sha256"] == digest(before) for record in paired):
            raise ValueError("Missing archived CPU inference identity")
        device = "cpu"
    if device != new["recognition_device"]:
        raise ValueError("Different recognition devices")
    source, = [r for r in read_jsonl(manifest) if r["session"] == sid and r["dataset"] == "libricss"]
    waveform, = source["recordings"][0]["audio_paths"]
    transcript = Path(waveform).parents[1]/"transcription/meeting_info.txt"
    if digest(transcript) != old["reference_sha256"]:
        raise ValueError("Different original LibriCSS reference")
    metrics = []
    words_at_start = []
    for r in (old,new):
        words, errors, _ = independent_counts(transcript,r["segments"])
        if (words,errors) != (r["words"],r["errors"]):
            raise ValueError("Independent dynamic programming disagrees with published scorer implementation")
        metrics.append(dict(errors=errors, words=words, cpWER_percent=100*errors/words))
        rows = {(s["speaker"],round(s["start"]*16000)):s["text"] for s in r["segments"]}
        if len(rows) != len(r["segments"]):
            raise ValueError("Duplicate speaker and start")
        words_at_start.append(rows)
    a,b = words_at_start
    common = a.keys() & b.keys()
    return dict(expected_corpus=60, recordings=1, session=sid, device=device,
                before=metrics[0], after=metrics[1], equal_start=len(common),
                changed_transcripts_at_equal_start=sum(a[key]!=b[key] for key in common),
                inputs_sha256={k:digest(p) for k,p in [
                    ("before",before),("after",after),("waveform_comparison",waveforms),
                    ("original_reference",transcript),("historical_device_comparison",control)]})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","waveforms","control","before","after","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    result=compare(a.manifest,a.waveforms,a.control,a.before,a.after)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result["before"],result["after"],result["changed_transcripts_at_equal_start"])
