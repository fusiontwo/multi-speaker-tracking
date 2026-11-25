"""Rescore the first six original challenge devices before and after local recording-specific NSD adaptation."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from common.file_hash import sha256_file
from evaluation.metrics import diarization
from experiments.beyond_der_ami_analysis import nist_score
from experiments.notsofar_challenge_diarizers import official_reference


def read(path):
    return json.loads(path.read_text())


def verify(out):
    roster_dir=Path("results/audit_16/mca_roster")
    manifest=Path("results/manifests/sessions.jsonl")
    receipt=read(roster_dir/"roster_complete.json")
    roster=read(roster_dir/"roster.json")
    if (len(roster)!=160 or sha256_file(manifest)!=receipt["manifest_sha256"]
            or sha256_file(roster_dir/"roster.json")!=receipt["roster_sha256"]):
        raise ValueError("Different release or annotation")
    sessions={s["session"]:s for s in map(json.loads,manifest.open()) if s["dataset"]=="notsofar" and s["split"]=="test"}
    results={}
    totals={s:Counter() for s in ("before","after")}
    out.mkdir(exist_ok=False)
    for row in roster[:6]:
        sid,mic=row["session"],row["recording"]
        root=Path(".runtime/audit16_mca_complete/kd/test")/sid/mic/"adapted"
        complete=read(root/"complete.json")
        if (complete["status"]!="scored_five_epochs" or complete["training_examples"]!=5*complete["windows"]
                or any(sha256_file(root/k)!=v for k,v in complete["files"].items())):
            raise ValueError(f"Changed training evidence for {sid}/{mic}")
        cfg=read(root/"training_protocol.json")
        teacher=cfg["teacher_manifest"]
        if sid in teacher["training_recording_ids"] or cfg["source_recording"]!=sid:
            raise ValueError("Unexpected adaptation or teacher source")
        profiles=read(root/"profiles.json")
        original=read(root/"metrics.json")
        session=sessions[sid]
        raw=next(r for r in session["recordings"] if r["recording"]==mic)
        if [sha256_file(f) for f in raw["audio_paths"]]!=row["input_sha256"]:
            raise ValueError("Device source mismatch")
        measured={}
        with TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            ref,uem=official_reference(session,tmp)
            for name in totals:
                with (out/f"{sid}_{mic}_{name}.log").open("x") as log:
                    native=nist_score("input",dict(segments=profiles[name]),ref,uem,tmp,log)
                exact=diarization(session["utterances"],profiles[name],session["uem"],0.,False)
                if any(abs(exact[k]-v)>.005001 or abs(exact[k]-original[name][k])>1e-7 for k,v in native.items()):
                    raise ValueError("Native DER or stored totals disagree")
                secs={k:exact[k] for k in native}
                totals[name].update(secs)
                measured[name]=dict(DER_percent=100*exact["DER"],seconds=secs,nist=native)
        results[sid+"_"+mic]=dict(conditions=measured,training_epochs=read(root/"training_epochs.json"),
            model_sha256=complete["files"]["model.pt"],profiles_sha256=complete["files"]["profiles.json"],
            teacher_sha256=cfg["teacher_checkpoint_sha256"],inputs=row["input_sha256"],
            before_and_after_segments=profiles,protocol_sha256=sha256_file(root/"training_protocol.json"))
    pooled={k:100*sum(v[x] for x in ("miss_seconds","false_alarm_seconds","confusion_seconds")) /
              v["reference_speaker_seconds"] for k,v in totals.items()}
    report=dict(original_devices=160,first_devices=len(results),scorer_sha256=sha256_file("vendor/dscore/scorelib/md-eval-22.pl"),
                roster_sha256=receipt["roster_sha256"],per_device=results,pooled_DER_percent=pooled,seconds=totals,
                scope="Local device-specific student, five pseudo-supervised epochs on the evaluation recording; component DER.")
    (out/"score.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(pooled,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    verify(p.parse_args().output)
