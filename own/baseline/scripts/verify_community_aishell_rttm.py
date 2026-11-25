"""Score the complete AISHELL-4 trial directly with the original RTTMs and NIST md-eval."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

import soundfile as sf

from common.file_hash import sha256_file
from experiments.beyond_der_ami_analysis import nist_score
from scripts.score_community_corpora import corpus


def verify(predictions, score, out):
    receipt, roster = corpus("aishell")
    prior = json.loads(score.read_text())
    if (prior["release_receipt_sha256"] != sha256_file(receipt) or set(prior["meetings"]) != set(roster)
            or len(roster) != 20 or prior["primary_reference"] != "publisher_RTTM"
            or prior["collar"] != 0 or prior["skip_overlap"] or prior["oracle_count"]):
        raise ValueError("Incomplete original zero-collar test condition")
    checks = {}
    keys = {"reference_speaker_seconds":"total", "miss_seconds":"missed detection",
            "false_alarm_seconds":"false alarm", "confusion_seconds":"confusion"}
    log = out.with_suffix(".log.gz")
    with tempfile.TemporaryDirectory() as temp, gzip.open(log, "xt") as raw:
        work = Path(temp)
        for sid, ((wave, audio_hash), refs) in sorted(roster.items()):
            path = predictions/(sid+".json")
            reference, ref_hash = refs["publisher_RTTM"]
            old = prior["meetings"][sid]
            pred = json.loads(path.read_text())
            if (old["prediction_sha256"] != sha256_file(path) or old["source_sha256"] != audio_hash
                    or sha256_file(wave) != audio_hash or pred["audio_sha256"] != audio_hash
                    or ref_hash != sha256_file(reference) or old["references"]["publisher_RTTM"]["sha256"] != ref_hash):
                raise ValueError(f"Changed input for {sid}")
            info = sf.info(wave)
            if info.channels != 8 or old["seconds"] != info.duration:
                raise ValueError(f"Expected original eight-channel input for {sid}")
            uem = work/"test.uem"
            uem.write_text(f"{sid} 1 0 {info.duration:.9f}\n")
            raw.write(f"\nRecording {sid}\n")
            components = nist_score(sid, pred, reference, uem, work, raw)
            internal = old["references"]["publisher_RTTM"]["components"]
            checks[sid] = dict(components=components, original_rttm_sha256=ref_hash, prediction_sha256=sha256_file(path),
                               nist_minus_pyannote_seconds={k:components[k]-internal[v] for k,v in keys.items()})
    totals = {key:sum(row["components"][key] for row in checks.values()) for key in keys}
    der = 100*sum(totals[k] for k in ("miss_seconds","false_alarm_seconds","confusion_seconds"))/totals["reference_speaker_seconds"]
    result = dict(recordings=len(checks), sessions=checks, components=totals, NIST_DER_percent=der,
                  pyannote_DER_percent=prior["DER_percent"]["publisher_RTTM"], native_log_sha256=sha256_file(log),
                  score_sha256=sha256_file(score), scorer_sha256=sha256_file("vendor/dscore/scorelib/md-eval-22.pl"))
    with out.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("predictions","score","out"):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    verify(a.predictions,a.score,a.out)
