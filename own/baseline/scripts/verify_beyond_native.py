"""Independently check every DER numerator with NIST md-eval, zero collar and overlap scored."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from evaluation.io import digest, read_jsonl
from experiments.beyond_der_ami_analysis import nist_score
from scripts.archive_beyond_predictions import open_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    base = args.directory
    scored = json.loads((base/"score.json").read_text())
    split = scored.get("split","test")
    if split not in ("dev","test"):
        raise ValueError("Unregistered validation partition")
    sessions = {s["session"]:s for s in read_jsonl(args.manifest) if s["split"]==split and s["dataset"]==args.dataset}
    if digest(args.manifest)!=scored["manifest_sha256"] or set(scored["sessions"])!=set(sessions):
        raise ValueError("Changed test manifest, output or roster")
    checked = {}
    log = base/"nist_native.log.gz"
    source_hash = hashlib.sha256()
    with tempfile.TemporaryDirectory() as temp, gzip.open(log.with_suffix(".partial"), "wt") as raw, open_predictions(base) as source:
        work = Path(temp)
        for line in source:
            source_hash.update(line)
            row = json.loads(line)
            sid = row["session"]
            session = sessions[sid]
            if sid in checked or row["dataset"]!=args.dataset:
                raise ValueError("Inconsistent recording identity")
            ref = work/"reference.rttm"
            ref.write_text("".join(f'SPEAKER {sid} 1 {u["start"]:.9f} {u["end"]-u["start"]:.9f} <NA> <NA> {u["speaker"]} <NA> <NA>\n'
                                   for u in session["utterances"]))
            uem = work/"test.uem"
            uem.write_text("".join(f"{sid} 1 {start:.9f} {end:.9f}\n" for start,end in session["uem"]))
            raw.write(f"\nRecording {sid}\n")
            native = nist_score(sid, row, ref, uem, work, log=raw)
            delta = max(abs(v-scored["sessions"][sid][k]) for k,v in native.items())
            checked[sid] = dict(**native, max_absolute_seconds=delta)
            if len(checked)%20==0:
                print("Scored",len(checked),"of",len(sessions),flush=True)
    if set(checked)!=set(sessions) or source_hash.hexdigest()!=scored["predictions_sha256"]:
        raise ValueError("Incomplete or changed scored predictions")
    log.with_suffix(".partial").replace(log)
    maximum = max(x["max_absolute_seconds"] for x in checked.values())
    result = dict(recordings=len(checked), dataset=args.dataset, source_sha256=source_hash.hexdigest(),
                  scorer_sha256=digest("vendor/dscore/scorelib/md-eval-22.pl"), log_sha256=digest(log),
                  max_absolute_seconds=maximum, all_match_printed_precision=maximum<=.005001, sessions=checked)
    (base/"nist_native.json").write_text(json.dumps(result,indent=2)+"\n")
    if not result["all_match_printed_precision"]:
        raise ValueError(f"Local and NIST DER components disagree by up to {maximum} s")


if __name__ == "__main__":
    main()
