"""Check the full AliMeeting test score using a separate TextGrid parser and NIST md-eval."""
import argparse
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import soundfile as sf
from textgrid import TextGrid

from evaluation.io import digest
from experiments.beyond_der_ami_analysis import nist_score
from scripts.score_community_corpora import corpus


def verify(predictions, score_path, output, far_mean=None):
    release, roster = corpus("ali",far_mean)
    previous = json.loads(score_path.read_text())
    if previous.get("mean_input_receipt_sha256") != (digest(far_mean) if far_mean else None):
        raise ValueError("Different microphone representation for independent scoring")
    if (len(roster) != 20 or set(previous["meetings"]) != set(roster)
            or previous["release_receipt_sha256"] != digest(release)):
        raise ValueError("Different AliMeeting original release or test roster")
    results = {}
    with tempfile.TemporaryDirectory() as temp, gzip.open(output.with_suffix(".log.gz"), "wt") as log:
        work = Path(temp)
        for sid, ((wave, wave_sha), references) in sorted(roster.items()):
            old = previous["meetings"][sid]
            path = predictions / (sid + ".json")
            ref, ref_sha = references["publisher_TextGrid"]
            if old["prediction_sha256"] != digest(path) or ref_sha != digest(ref) or wave_sha != digest(wave):
                raise ValueError(f"Changed experiment inputs at {sid}")
            pred = json.loads(path.read_text())
            grid = TextGrid.fromFile(str(ref))
            turns = [(span.minTime, span.maxTime, tier.name) for tier in grid for span in tier if span.mark.strip()]
            rttm = work / "ref.rttm"
            rttm.write_text("".join(f"SPEAKER {sid} 1 {start:.9f} {end-start:.9f} <NA> <NA> {speaker} <NA> <NA>\n"
                                    for start, end, speaker in turns))
            seconds = sf.info(wave).duration
            uem = work / "ref.uem"
            uem.write_text(f"{sid} 1 0 {seconds:.9f}\n")
            parts = nist_score(sid, pred, rttm, uem, work, log)
            reference = old["references"]["publisher_TextGrid"]
            pairs = (("reference_speaker_seconds","total"),("miss_seconds","missed detection"),
                     ("confusion_seconds","confusion"),("false_alarm_seconds","false alarm"))
            differences = {k: parts[k]-reference["components"][label] for k, label in pairs}
            if len(turns) != reference["turns"]:
                raise ValueError(f"Different original TextGrid population: {sid}")
            results[sid] = dict(turns=len(turns), components=parts, nist_minus_pyannote_seconds=differences,
                                hypothesis_sha256=digest(path), original_textgrid_sha256=ref_sha,
                                nist_reference_sha256=digest(rttm), nist_uem_sha256=digest(uem))
    totals = {key: sum(r["components"][key] for r in results.values()) for key in parts}
    metric = 100 * (totals["miss_seconds"] + totals["false_alarm_seconds"] + totals["confusion_seconds"]) / totals["reference_speaker_seconds"]
    result = dict(scope=f"OpenSLR Test_Ali_far, {previous['audio']}, original TextGrid, full recording UEM",
                  meetings=results, recordings=len(results), turns=sum(row["turns"] for row in results.values()),
                  components=totals, NIST_DER_percent=metric, pyannote_DER_percent=previous["DER_percent"]["publisher_TextGrid"],
                  parser=version("textgrid"), md_eval_sha256=digest("vendor/dscore/scorelib/md-eval-22.pl"),
                  logs_sha256=digest(output.with_suffix(".log.gz")), original_run_score_sha256=digest(score_path))
    with output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(result["recordings"], result["turns"], metric, result["pyannote_DER_percent"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("predictions", "score", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--far-mean",type=Path)
    args = parser.parse_args()
    verify(args.predictions, args.score, args.output,args.far_mean)
