"""Independently rescore the two raw and separated word timelines from a paired device experiment."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

import meeteval
import pandas as pd

from evaluation.io import digest, read_jsonl
from evaluation.metrics import diarization


def read(path):
    return json.loads(path.read_text())


def compare(before, after, paired_adaptation=False):
    upstream = Path("vendor/notsofar_challenge").resolve()
    sys.path.insert(0, str(upstream))
    from utils.scoring import df_to_seglst, get_txt_norm, normalize_segment
    left, right = [read(x/"protocol.json") for x in (before, after)]
    same = ("session","recording","inputs","model","window_samples","hop_samples","local_slots","seed","stft_frame","stft_step")
    if any(left[k] != right[k] for k in same):
        raise ValueError("Compared systems use different recordings, weights or analysis clocks")
    adaptation_sha = None
    if paired_adaptation:
        adaptation_sha = left["adapted_receipt_sha256"]
        student = read(after/"fused_student.json")
        fusion = right["channel_fusion"]
        if ("channel_fusion" in left or right["adapted_receipt_sha256"] != adaptation_sha
                or student["adaptation_sha256"] != adaptation_sha
                or fusion["checkpoint_sha256"] != student["student_sha256"]
                or fusion["channels"] != list(range(7)) or len(student["channels"]) != 7):
            raise ValueError("Single and seven-channel results must use one retained adapted student")
        base = student["channels"][0]["native_posterior_sha256"]
        if base != left["adapted_posterior_sha256"] or base != right["adapted_posterior_sha256"]:
            raise ValueError("Different channel-zero input posterior")
    sid, mic = left["session"], left["recording"]
    tag = sid+"_"+mic
    session, = [r for r in read_jsonl("results/manifests/sessions.jsonl") if
                (r["dataset"],r["session"],r["split"]) == ("notsofar",sid,"test")]
    recording, = [r for r in session["recordings"] if r["recording"] == mic]
    if [digest(p) for p in recording["audio_paths"]] != left["inputs"]:
        raise ValueError("Different physical recording")
    reference = Path(session["utterances"][0]["annotation_source"])
    truth = pd.DataFrame(read(reference))
    truth["session_id"] = tag
    norm = partial(normalize_segment, tn=get_txt_norm("chime8"))
    ref = df_to_seglst(truth).map(norm)
    results = {}
    for name, root in [("before",before),("after",after)]:
        src = read(root/"complete.json")
        cfg = read(root/"rttm_asr/protocol.json")
        if cfg["inference_receipt"] != digest(root/"complete.json") or src["protocol_sha256"] != digest(root/"protocol.json"):
            raise ValueError("Different separated recording")
        activity = root/"activity.json"
        if digest(activity) != src["segments_sha256"]:
            raise ValueError("Changed activity")
        result = dict(activity_sha256=digest(activity), decoder_sha256=cfg["decoder"], wave_writer_sha256=cfg["writer"],
                      DER=diarization(session["utterances"], read(activity), session["uem"], 0., False),
                      inference_sha256=digest(root/"complete.json"))
        for kind in ("raw", "separated"):
            branch = root/"rttm_asr"/kind
            original = read(branch/"scored.json")
            words = branch/"words.jsonl"
            if digest(words) != original["words"] or digest(reference) != original["reference"]:
                raise ValueError("Word timeline or reference changed")
            hyp = meeteval.io.SegLST(read_jsonl(words)).map(norm)
            score = meeteval.wer.tcpwer(ref, hyp, collar=5)[tag]
            measured = [score.length, score.errors, score.insertions, score.deletions, score.substitutions]
            if measured != [original[k] for k in ("reference_words","errors","insertions","deletions","substitutions")]:
                raise ValueError("Organizer word error counts differ")
            result[kind] = dict(reference_words=score.length, errors=score.errors, tcpWER=score.error_rate,
                                insertions=score.insertions, deletions=score.deletions, substitutions=score.substitutions,
                                word_timeline_sha256=digest(words))
        results[name] = result
    if any(results["before"][k] != results["after"][k] for k in ("decoder_sha256","wave_writer_sha256")):
        raise ValueError("ASR configuration differs between conditions")
    output = dict(session=sid, recording=mic, original_challenge_devices=160, devices_in_this_comparison=1,
                reference_sha256=digest(reference), model_sha256=left["model"], inputs_sha256=left["inputs"],
                conditions=results, separated_error_difference=results["after"]["separated"]["errors"]-results["before"]["separated"]["errors"])
    if paired_adaptation:
        output.update(adapted_receipt_sha256=adaptation_sha, student_sha256=student["student_sha256"])
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before","after","output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--paired-adaptation",action="store_true")
    args = parser.parse_args()
    result = compare(args.before,args.after,args.paired_adaptation)
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
