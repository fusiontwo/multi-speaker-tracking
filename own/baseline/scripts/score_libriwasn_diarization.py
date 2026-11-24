"""Compute the paper's full-recording and overlapping-speech DER from blind LibriWASN predictions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

from common.file_hash import sha256_file
from evaluation.intervals import activity_segments, by_speaker, merge
from evaluation.io import read_rttm_recording

PUBLISHED = {("200","compact"):(5.16,7.00), ("800","compact"):(5.00,7.08),
             ("200","distributed"):(3.79,4.19), ("800","distributed"):(3.92,5.28)}


def scorer(folder, name, ref, hyp, regions):
    if not regions:
        return None
    paths = [folder / (name + suffix) for suffix in (".ref.rttm", ".hyp.rttm", ".uem")]
    for p, lines in zip(paths, [ref, hyp, regions], strict=True):
        p.write_text("\n".join(lines)+"\n")
    log = folder / (name+".log")
    with log.open("w") as stream:
        subprocess.run([sys.executable,"vendor/dscore/score.py","-r",str(paths[0]),"-s",str(paths[1]),"-u",str(paths[2]),
                        "--collar","0","--n_digits","6"],check=True,stdout=stream,stderr=subprocess.STDOUT)
    match = re.search(r"^\*\*\* OVERALL \*\*\*\s+([\d.]+)", log.read_text(), re.M)
    if not match:
        raise ValueError(f"Missing dscore summary for {name}")
    return dict(DER_percent=float(match[1]), sha256={p.name:sha256_file(p) for p in [*paths,log]})


def score(audio, base, dest, full):
    room, setup = base.parent.name, base.name
    paper = PUBLISHED[(room,setup)]
    roster = set(json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"])
    ready = {f.parent.name for f in base.glob("*/complete.json")}
    if not ready or not ready <= roster or (full and ready != roster):
        raise ValueError(f"Incomplete LibriWASN cohort {room}/{setup}: {len(ready)} of {len(roster)}")
    dest.mkdir(parents=True, exist_ok=True)
    blocks = defaultdict(lambda: [[],[],[],[]])
    receipts = {}
    for sid in sorted(ready):
        rd = base/sid
        rec = json.loads((rd/"complete.json").read_text())
        if (rec["dataset"],rec["meeting"],rec["setup"],rec["blind"]) != ("libriwasn"+room,sid,setup,True):
            raise ValueError(f"Wrong prediction for {sid}")
        device = rec["devices"][0]
        source = audio/room/sid
        first = json.loads((source/(device+".json")).read_text())
        vad = json.loads((source/"vad.json").read_text())
        if (rec["inputs"][device] != first["original_sha256"] or rec["annotation_sha256"] != vad["original_sha256"]
                or sha256_file(source/"vad.csv") != vad["original_sha256"]):
            raise ValueError(f"Wrong audio/annotation input for {sid}")
        end = first["frames"]/first["sample_rate"]
        tag = "recording_" + str(sorted(roster).index(sid)).zfill(3)
        files = [rd/"reference.rttm", rd/f"diarization_estimates_mm_libriwasn{room}.rttm"]
        if any(rec["outputs"][p.name]!=sha256_file(p) for p in files):
            raise ValueError(f"Changed reference or hypothesis for {sid}")
        turns = [read_rttm_recording(p,sid) for p in files]
        regions = [(0,end)]
        ov = merge([(lo,hi) for lo,hi,spks in activity_segments(by_speaker(turns[0],regions),regions) if len(spks)>=2])
        condition = sid.split("_session")[0]
        for group in ("all", condition):
            rows = blocks[group]
            for lines, speech in zip(rows[:2], turns, strict=True):
                lines.extend(f"SPEAKER {tag} 1 {r['start']:.7f} {r['end']-r['start']:.7f} <NA> <NA> {r['speaker']} <NA> <NA>" for r in speech)
            rows[2].append(f"{tag} 1 0 {end:.7f}")
            rows[3].extend(f"{tag} 1 {lo:.7f} {hi:.7f}" for lo,hi in ov)
        receipts[sid] = sha256_file(rd/"complete.json")
    result = {}
    for name,(ref,hyp,regions,ov) in blocks.items():
        full_score = scorer(dest, name, ref, hyp, regions)
        result[name] = dict(full=full_score)
        if name=="all":
            # dscore computes its own speaker assignment over the supplied overlap UEM.
            result[name]["overlap"] = scorer(dest,name+"_overlap",ref,hyp,ov)
    complete = ready == roster
    out = dict(meetings=len(ready), expected=60, complete=complete, room=room, setup=setup,
               paper_full_and_overlap=list(paper), results=result, prediction_receipts=receipts)
    if complete:
        out["difference_pp"] = [result["all"][k]["DER_percent"] - p for k,p in zip(("full","overlap"),paper,strict=True)]
    (dest/"score.json").write_text(json.dumps(out,indent=2)+"\n")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("audio","predictions","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--complete",action="store_true")
    a=p.parse_args()
    summary=score(a.audio,a.predictions,a.out,a.complete)
    print(summary["meetings"],summary["results"]["all"],flush=True)
