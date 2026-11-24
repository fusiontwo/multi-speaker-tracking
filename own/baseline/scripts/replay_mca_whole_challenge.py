"""Run the reconstructed MCA components on the complete verified CHiME-8 MC device roster."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evaluation.io import digest, read_jsonl
from scripts.notsofar_challenge_roster import MANIFEST

MODEL = Path("results/metrics/baseline_qualification/mca_spatial_repair")
ACCEPTANCE = Path("results/metrics/baseline_qualification/mca_acceptance/identity_stitched/transfer/summary.json")
PRECURSOR = Path("results/metrics/notsofar_challenge_sc_nsd/test")


def read(path):
    return json.loads(path.read_text())


def save(path, row):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(row, indent=2)+"\n")
    temp.replace(path)


def inputs(directory):
    roster = read(directory/"roster.json")
    stamp = read(directory/"roster_complete.json")
    if stamp["roster_sha256"] != digest(directory/"roster.json") or stamp["channels_verified"] != 1120:
        raise ValueError("Expected fresh publisher-checked recording roster")
    rows = {r["session"]+"/"+r["recording"]:r for r in roster}
    old = read(PRECURSOR/"completion.json")["receipts"]
    if set(old) != set(rows) or len(old)!=160:
        raise ValueError("Incomplete original MC evaluation")
    return rows, old


def prepare(key, index, session, work, source, frequency_block):
    from experiments.notsofar_adaptation_synthesis import make
    from experiments.notsofar_precursor_spatial import process
    _, microphone = key.split("/")
    spatial = work/"spatial"
    process(spatial/"test", session, microphone, source, frequency_block=frequency_block)
    stamp = spatial/"test"/key/"complete.json"
    return make(key, session, digest(stamp), 2026+1_000_000*(index+3),
                spatial_root=spatial, output_root=work/"kd")


def adapt(key, session, work, teacher):
    from experiments.notsofar_device_kd import device
    base = work/"kd"
    source = base/"test"/key/"synthesis/complete.json"
    return device(key, session, digest(source), True, root=base, teacher=teacher)


def recognize(key, work, row, fused, loader_proof=None):
    sid, mic = key.split("/")
    kd = work/"kd/test"/key/"adapted"
    out = work/("recognition_fused" if fused else "recognition")/key
    result = read(kd/"complete.json")
    if result["epochs"] == 5:
        mode = "adapted_student"
        options = ["--adapted-device",str(kd)]
        if fused:
            options.append("--fuse-adapted-channels")
    elif result["status"] == "no_native_eight_second_windows" and result["epochs"] == 0:
        mode = "unadapted_joint_model_no_training_windows"
        options = []
    else:
        raise ValueError("Unknown adaptation outcome")
    if not (out/"complete.json").is_file():
        subprocess.run([sys.executable,"-m","baselines.mca_dcf_ds.infer_four_stream","--model-dir",str(MODEL),
                        "--session",sid,"--recording",mic,"--output",str(out),"--acceptance",str(ACCEPTANCE),*options],check=True)
    protocol = read(out/"protocol.json")
    if protocol["inputs"] != row["input_sha256"] or protocol["model"] != digest(MODEL/"selected.pt"):
        raise ValueError("Unverified model or recording")
    if ("channel_fusion" in protocol) != (fused and result["epochs"] == 5):
        raise ValueError("Different channel fusion condition")
    from experiments.mca_rttm_words import main as score_words
    if loader_proof:
        from scripts import mca_whisper_loader
        proof = read(loader_proof)
        if (proof["loader_sha256"] != digest(mca_whisper_loader.__file__) or
                not proof["native_transcripts_and_timestamps_equal"] or len(proof["crops"]) != 12):
            raise ValueError("Unverified organizer model loader")
        with mca_whisper_loader.organizer_loader():
            score_words(out, acceptance=ACCEPTANCE, checkpoint=MODEL/"selected.pt")
    else:
        score_words(out, acceptance=ACCEPTANCE, checkpoint=MODEL/"selected.pt")
    score = read(out/"rttm_asr/summary.json")
    return dict(mode=mode, fused_student=("channel_fusion" in protocol),
                source_sha256=row["input_sha256"], adapted_receipt=digest(kd/"complete.json"),
                result_sha256=digest(out/"rttm_asr/summary.json"), transcript_sha256=score["separated"]["words"],
                target_words=score["separated"]["reference_words"], errors=score["separated"]["errors"],
                raw_errors=score["raw"]["errors"], estimated_activity_sha256=digest(out/"activity.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["front", "adapt", "recognize", "score"])
    p.add_argument("roster", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=160)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--frequency-block", type=int)
    p.add_argument("--fuse-adapted-channels", action="store_true")
    p.add_argument("--loader-proof", type=Path)
    a = p.parse_args()
    if not 0 <= a.first < a.stop <= 160 or a.stage == "adapt" and a.teacher is None:
        p.error("Give a valid index range and the training-only teacher for adaptation")
    rows, old = inputs(a.roster)
    sessions={s["session"]:s for s in read_jsonl(MANIFEST) if s["dataset"]=="notsofar" and s["split"]=="test"}
    a.evidence.mkdir(parents=True, exist_ok=True)
    if a.stage == "score":
        from evaluation.metrics import diarization
        evidence = {}
        totals = dict(words=0, errors=0, raw_errors=0, missed=0., false_alarm=0., confusion=0., reference_seconds=0.)
        for key, r in sorted(rows.items()):
            sid, mic = key.split("/")
            d = read(a.evidence/(sid+"_"+mic+".json"))
            folder = a.work/("recognition_fused" if a.fuse_adapted_channels else "recognition")/key
            if bool(d.get("fused_student")) != (a.fuse_adapted_channels and d["mode"] == "adapted_student"):
                raise ValueError(f"Wrong scored channel fusion condition for {key}")
            if d["result_sha256"] != digest(folder/"rttm_asr/summary.json") or d["estimated_activity_sha256"] != digest(folder/"activity.json"):
                raise ValueError("Scored recording or source changed")
            turns = read(folder/"activity.json")
            s = sessions[sid]
            metric = diarization(s["utterances"], turns, s["uem"], 0., False)
            totals["words"] += d["target_words"]
            totals["errors"] += d["errors"]
            totals["raw_errors"] += d["raw_errors"]
            for target, stat in [("missed","miss_seconds"),("false_alarm","false_alarm_seconds"),
                                 ("confusion","confusion_seconds"),("reference_seconds","reference_speaker_seconds")]:
                totals[target] += metric[stat]
            evidence[key] = dict(mode=d["mode"], fused_student=bool(d.get("fused_student")), DER=metric["DER"], tcpWER=d["errors"]/d["target_words"])
        save(a.evidence/"scores.json", dict(totals=totals, tcpWER=totals["errors"]/totals["words"],
            DER=(totals["missed"]+totals["confusion"]+totals["false_alarm"])/totals["reference_seconds"], devices=evidence,
            trained_devices=sum(d["mode"]=="adapted_student" for d in evidence.values()),
            fused_devices=sum(d["fused_student"] for d in evidence.values()),
            condition="Local teacher, pseudo-supervised NSD, locally trained four-stream MC, joint-model fallback if no native training windows. DER zero collar with overlap; tcpWER with organizer normalization and 5s collar."))
        return
    for index, key in enumerate(sorted(rows)):
        if not a.first <= index < a.stop:
            continue
        sid, mic = key.split("/")
        session = sessions[sid]
        if a.stage == "front":
            outcome = prepare(key, index, session, a.work, old[key], a.frequency_block)
            print(key, outcome["eligible_windows"], flush=True)
        elif a.stage == "adapt":
            result = adapt(key, session, a.work, a.teacher)
            print(key, result["status"], result["windows"], flush=True)
        else:
            out = recognize(key, a.work, rows[key], a.fuse_adapted_channels, a.loader_proof)
            if a.loader_proof:
                out["loader_proof_sha256"] = digest(a.loader_proof)
            save(a.evidence/(sid+"_"+mic+".json"),out)
            print(key, out["mode"], out["errors"], out["target_words"], flush=True)


if __name__ == "__main__":
    main()
