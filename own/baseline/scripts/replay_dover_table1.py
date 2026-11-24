"""Score both AMI test columns of DOVER-Lap Table 1 with the paper-era NIST tool and dscore."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from common.file_hash import sha256_file

REVISION = "81fd7b24abd17dcef07edc055c0ed3fc5d8a42c9"
# Original Table 1, test, all speakers and single-speaker regions.
TARGETS = {"vb": (21.5, 8.5), "sc": (23.6, 9.0), "rpn": (25.5, 16.4), "fusion": (20.5, 7.4)}
ROSTER = {group + letter + ".Mix-Headset" for group in ("EN2002", "ES2004", "IS1009", "TS3003") for letter in "abcd"}


def check_rttm(path):
    ids = set()
    for line in path.read_text().splitlines():
        kind, sid, channel, *_ = line.split()
        if kind != "SPEAKER" or channel != "1":
            raise ValueError("Unexpected speaker RTTM")
        ids.add(sid)
    if ids != ROSTER:
        raise ValueError(f"Incomplete test cohort in {path}")


def execute(command, path):
    with path.open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return path.read_text()


def run(source, output, local, perl_lib):
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("Wrong DOVER-Lap release")
    corpus = source/"egs/ami"
    reference = corpus/"ref_rttm_test"
    nist = source/"libs/md-eval.pl"
    tracked = [reference, nist, source/"run.py", *corpus.glob("rttm_*")]
    for path in tracked:
        original = subprocess.check_output(["git", "-C", source, "show", REVISION+":"+str(path.relative_to(source))])
        if original != path.read_bytes():
            raise ValueError(f"Changed upstream artifact: {path}")
    check_rttm(reference)
    output.mkdir(parents=True, exist_ok=False)
    systems = {key:corpus/("rttm_test_"+key) for key in ("vb", "sc", "rpn")}
    systems["fusion"] = corpus/"rttm_dl_test"
    if local:
        receipt = json.loads((local/"score.json").read_text())
        if not receipt["complete"] or len(receipt["meetings"]) != 16:
            raise ValueError("Incomplete original-wave RPN comparison")
        systems = {"rpn":local/"local_rpn.rttm", "fusion":local/"local_fusion.rttm"}
        for name, path in systems.items():
            if sha256_file(path) != receipt["scores"]["local_"+name]["rttm_sha256"]:
                raise ValueError("Local hypothesis disagrees with the original-wave receipts")
    scores = {}
    for name, prediction in systems.items():
        check_rttm(prediction)
        for index, mode in enumerate(("all_speech", "single_speaker")):
            stem = name+"_"+mode
            raw_path, secondary_path = output/(stem+"_nist.log"), output/(stem+"_dscore.log")
            raw = execute(["perl", "-I"+str(perl_lib), nist, "-c", "0", *(["-1"] if index else []),
                           "-r", reference, "-s", prediction], raw_path)
            secondary = execute([sys.executable, "vendor/dscore/score.py", "--collar", "0", "--n_digits", "6",
                                 *(["--ignore_overlaps"] if index else []), "-r", reference, "-s", prediction], secondary_path)
            direct, = re.findall(r"OVERALL SPEAKER DIARIZATION ERROR =\s*([\d.]+) percent.*?\(ALL\)", raw)
            overall, = [line for line in secondary.splitlines() if line.startswith("*** OVERALL ***")]
            source_metric = float(direct)
            verified = float(overall.split()[3])
            terms = {}
            for term in ("SCORED SPEAKER TIME", "MISSED SPEAKER TIME", "FALARM SPEAKER TIME", "SPEAKER ERROR TIME"):
                amount, = re.findall(re.escape(term)+r"\s*=\s*([\d.]+) secs", raw)
                terms[term] = float(amount)
            scores[stem] = dict(paper_DER_percent=TARGETS[name][index], native_DER_percent=source_metric,
                                dscore_DER_percent=verified, scorer_delta_pp=verified-source_metric,
                                native_seconds=terms, prediction_sha256=sha256_file(prediction),
                                native_log_sha256=sha256_file(raw_path), dscore_log_sha256=sha256_file(secondary_path))
    result = dict(paper="https://arxiv.org/pdf/2011.01997v1", table=1, roster=sorted(ROSTER),
                  revision=revision, perl_dependency_sha256=sha256_file(perl_lib/"Array/Utils.pm"), native_scorer_sha256=sha256_file(nist), reference_sha256=sha256_file(reference),
                  dscore_driver_sha256=sha256_file("vendor/dscore/score.py"),
                  dscore_nist_sha256=sha256_file("vendor/dscore/scorelib/md-eval-22.pl"),
                  mode="local two-update RPN and fixed author VB/SC fusion" if local else "author-released component RTTMs",
                  scores=scores)
    (output/"score.json").write_text(json.dumps(result, indent=2)+"\n")
    print({k:[v["native_DER_percent"],v["dscore_DER_percent"]] for k,v in scores.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--local", type=Path)
    p.add_argument("--perl-lib", type=Path, default=Path(".runtime/repro16_dover_old/perl5"))
    args = p.parse_args()
    run(args.source, args.output, args.local, args.perl_lib)
