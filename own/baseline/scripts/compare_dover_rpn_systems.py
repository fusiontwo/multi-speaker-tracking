"""Measure the isolated impact of replacing the AMI RPN in the original DOVER-Lap fusion."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from common.file_hash import sha256_file


def recording_id(line):
    columns = line.split()
    if columns[0] != "SPEAKER" or not columns[1].endswith(".Mix-Headset"):
        raise ValueError(f"Unexpected AMI RTTM identity {columns[:2]}")
    return columns[1].removesuffix(".Mix-Headset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("author_source", "python38", "local_rpn", "checkpoint", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--meetings", nargs="+", help="Explicit diagnostic subset; default requires all 16")
    args = parser.parse_args()
    corpus = args.author_source/"egs/ami"
    reference = corpus/"ref_rttm_test"
    expected = {recording_id(line) for line in reference.read_text().splitlines()}
    meetings = set(args.meetings or expected)
    if len(expected) != 16 or not meetings <= expected or (args.meetings and len(meetings) != len(args.meetings)):
        raise ValueError("Invalid AMI recording roster")
    args.out.mkdir(parents=True,exist_ok=False)
    paths = {}
    for name in ("ref_rttm_test","rttm_test_rpn","rttm_test_sc","rttm_test_vb","rttm_dl_test"):
        lines = [line for line in (corpus/name).read_text().splitlines(keepends=True) if recording_id(line) in meetings]
        if {recording_id(line) for line in lines} != meetings:
            raise ValueError(f"Missing source recordings in {name}")
        paths[name] = args.out/name
        paths[name].write_text("".join(lines))
    weights = sha256_file(args.checkpoint)
    receipt_sha = {}
    receipts = args.out / "meeting_receipts"
    receipts.mkdir()
    local = args.out/"local_rpn.rttm"
    with local.open("w") as f:
        for sid in sorted(meetings):
            folder = args.local_rpn/sid
            receipt = folder/"complete.json"
            r = json.loads(receipt.read_text())
            if (r["meeting"] != sid or r["checkpoint_sha256"] != weights or r["oracle_reference_sha256"] != sha256_file(reference)
                    or any(sha256_file(folder/name) != r[key] for name,key in
                           [("filtered.rttm","prediction_sha256"),("detections.pkl","detections_sha256"),
                            ("original_postprocess.rttm","original_postprocess_sha256")])):
                raise ValueError(f"Changed RPN result {sid}")
            text = (folder/"filtered.rttm").read_text()
            if {recording_id(line) for line in text.splitlines()} != {sid}:
                raise ValueError(f"Unexpected local output in {sid}")
            f.write(text)
            shutil.copyfile(receipt, receipts / (sid + ".json"))
            receipt_sha[sid] = sha256_file(receipt)
    scores = {}
    for label, rpn in (("author",paths["rttm_test_rpn"]),("local",local)):
        fusion = args.out/(label+"_fusion.rttm")
        with (args.out/(label+"_fusion.log")).open("w") as f:
            subprocess.run([args.python38,args.author_source/"run.py","-i",rpn,paths["rttm_test_sc"],paths["rttm_test_vb"],
                            "-o",fusion],env=dict(os.environ,PYTHONHASHSEED="17"),stdout=f,stderr=subprocess.STDOUT,check=True)
        if label == "author" and sorted(fusion.read_text().splitlines()) != sorted(paths["rttm_dl_test"].read_text().splitlines()):
            raise ValueError("Original fusion and released author recording outputs disagree")
        for kind, path in (("rpn",rpn),("fusion",fusion)):
            logfile = args.out/(label+"_"+kind+"_dscore.log")
            with logfile.open("w") as f:
                subprocess.run([".venv/bin/python", "vendor/dscore/score.py","-r",paths["ref_rttm_test"],
                                "-s",path,"--collar","0","--n_digits","6"],stdout=f,stderr=subprocess.STDOUT,check=True)
            total, = [line.split() for line in logfile.read_text().splitlines() if line.startswith("*** OVERALL ***")]
            scores[label+"_"+kind] = dict(DER_percent=float(total[3]), JER_percent=float(total[4]),
                                          rttm_sha256=sha256_file(path), scorer_log_sha256=sha256_file(logfile))
    result = dict(meetings=sorted(meetings), complete=meetings == expected, scores=scores,
                  local_checkpoint_sha256=weights, local_receipt_sha256=receipt_sha,
                  source_sha256={name:sha256_file(corpus/name) for name in paths},
                  scope="Same author SC and VB, native fusion, AMI IHM reference, zero collar and overlap scoring. "
                        "Local native RPNSD trained on AMI with oracle SAD and oracle count during postprocessing.")
    (args.out/"score.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
