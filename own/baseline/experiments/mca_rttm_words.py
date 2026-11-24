"""Matched meeting recognition on the released DCF-DS speaker-segment export."""

import argparse
import json
from functools import partial
from pathlib import Path

import meeteval
import numpy as np
import pandas as pd
import soundfile as sf

from baselines.mca_dcf_ds.infer_four_stream import require_acceptance
from baselines.mca_dcf_ds.segment_exports import export, DECODER, WRITER
from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.notsofar_adapted_separation import native_asr
from experiments.notsofar_native_whisper import CHALLENGE
import sys

sys.path.insert(0, str(CHALLENGE))
from utils.scoring import df_to_seglst, get_txt_norm, normalize_segment
from experiments.mca_paired_word_audit import chronological_wer
from scripts.serial_experiments import save

Q = Path("results/metrics/baseline_qualification")
ROOT = Q / "mca_spatial_repair/MTG_32000"
ACCEPT = Q / "mca_acceptance/identity_stitched/transfer/summary.json"


def read(path):
    return json.loads(Path(path).read_text())


def main(root=ROOT, acceptance=ACCEPT, checkpoint=None):
    out = root / "rttm_asr"
    require_acceptance(
        acceptance,
        checkpoint if checkpoint is not None else root.parent / "selected.pt",
    )
    receipt = read(root / "complete.json")
    cfg = read(root / "protocol.json")
    if (
        receipt["acceptance_sha256"] != digest(acceptance)
        or receipt["segments_sha256"] != digest(root / "activity.json")
        or receipt["protocol_sha256"] != digest(root / "protocol.json")
        or receipt["diagnostic"]
    ):
        raise ValueError("Invalid meeting run")
    sid, dev = cfg["session"], cfg["recording"]
    tag = sid + "_" + dev
    s = next(
        s
        for s in read_jsonl("results/manifests/sessions.jsonl")
        if s["dataset"] == "notsofar" and s["session"] == sid
    )
    rec = next(r for r in s["recordings"] if r["recording"] == dev)
    if digest(rec["audio_paths"][0]) != cfg["inputs"][0]:
        raise ValueError("Raw microphone mismatch")
    if (out / "summary.json").exists():
        prior = read(out / "summary.json")
        plan = read(out / "protocol.json")
        if (
            prior["run"] != digest(out / "protocol.json")
            or plan["inference_receipt"] != digest(root / "complete.json")
            or plan["rttm"] != digest(out / "estimated.rttm")
        ):
            raise ValueError("Completed ASR run no longer matches inputs")
        for name in ("raw", "separated"):
            evidence = read(out / name / "scored.json")
            if (
                evidence != prior[name]
                or evidence["words"] != digest(out / name / "words.jsonl")
                or evidence["inputs"] != digest(out / name / "inputs.jsonl")
            ):
                raise ValueError("Changed ASR measurements")
        return
    y, sr = sf.read(rec["audio_paths"][0], dtype="float32")
    roster = [r["speaker"] for r in receipt["streams"]]
    for item in receipt["streams"]:
        if digest(item["file"]) != item["sha256"]:
            raise ValueError("Changed MC waveform")
    waves = np.stack(
        [sf.read(r["file"], dtype="float32")[0] for r in receipt["streams"]]
    )
    if sr != 16000 or waves.shape != (len(roster), len(y)):
        raise ValueError("Recording clock")
    out.mkdir(exist_ok=True)
    rttm = out / "estimated.rttm"
    lines = []
    eligible = []
    for r in read(root / "activity.json"):
        start = f"{r['start']:.2f}"
        duration = f"{r['end'] - r['start']:.2f}"
        slot = roster.index(r["speaker"])
        lines.append(f"SPEAKER {sid} 1 {start} {duration} <NA> <NA> {slot} <NA> <NA>")
        # Exactly the author function's float-to-int behavior, including binary rounding.
        if int(float(duration) * 100) >= 20:
            a = int(float(start) * sr)
            b = a + int(float(duration) * sr)
            eligible.append(
                dict(speaker=r["speaker"], start_sample=a, end_sample=b, slot=slot)
            )
    rttm.write_text("\n".join(lines) + "\n")
    plan = dict(
        session=sid,
        recording=dev,
        cohort=s["split"] + " recording",
        recognizer="organizer Whisper Large-v3",
        acceptance=digest(acceptance),
        inference_receipt=digest(root / "complete.json"),
        rttm=digest(rttm),
        decoder=digest(DECODER),
        writer=digest(WRITER),
        source=digest(__file__),
        conditioning="Estimated NSD segments at the existing 0.50 threshold. Same local session roster and intervals for both signals. Indexed by zero-based stream for the predecessor API. Ground truth used for scoring only.",
    )
    protocol = out / "protocol.json"
    if protocol.is_file() and read(protocol) != plan:
        raise ValueError("Prior export uses a different protocol")
    save(protocol, plan)
    for name, source in [
        ("separated", waves),
        ("raw", np.broadcast_to(y, waves.shape)),
    ]:
        target = out / name
        target.mkdir(exist_ok=True)
        if (target / "scored.json").exists():
            continue
        paths = export(rttm, source, target / "waveforms", sid)
        if len(paths) != len(eligible):
            raise ValueError("Different native crop count")
        for row, path in zip(eligible, paths, strict=True):
            if sf.info(path).frames != row["end_sample"] - row[
                "start_sample"
            ] or path.name.split("_")[0] != str(row["slot"]):
                raise ValueError("Author crop identity or clock mismatch")
        write_jsonl(
            target / "inputs.jsonl",
            [
                dict(**r, file=str(p), sha256=digest(p))
                for r, p in zip(eligible, paths, strict=True)
            ],
        )
        _, loading, times = native_asr(
            paths, [r["speaker"] for r in eligible], target, tag, cfg
        )
        words = []
        outside = 0
        for i, r in enumerate(eligible):
            crop = read(target / f"recognized_{i}.json")
            if crop["wav_sha256"] != digest(paths[i]):
                raise ValueError("Word receipt differs from exported audio")
            for w in crop["words"]:
                shift = r["start_sample"] / sr
                if w["end"] > (r["end_sample"] - r["start_sample"]) / sr + 0.01:
                    outside += 1
                words.append(
                    dict(
                        words=w["word"],
                        speaker=r["speaker"],
                        start_time=shift + w["start"],
                        end_time=shift + w["end"],
                        session_id=tag,
                    )
                )
        output = target / "words.jsonl"
        write_jsonl(output, words)
        ann = Path(s["utterances"][0]["annotation_source"])
        truth = pd.DataFrame(read(ann))
        truth["session_id"] = tag
        norm = partial(normalize_segment, tn=get_txt_norm("chime8"))
        ref = df_to_seglst(truth).map(norm)
        hyp = meeteval.io.SegLST(words).map(norm)
        tcp = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=5)[tag]
        cp = meeteval.wer.cpwer(reference=ref, hypothesis=hyp)[tag]
        ordered = chronological_wer(
            [
                (w, a, b, r["speaker_id"])
                for r in read(ann)
                for w, a, b in r["word_timing"]
            ],
            [(r["words"], r["start_time"], r["end_time"], r["speaker"]) for r in words],
        )
        save(
            target / "scored.json",
            dict(
                crops=len(paths),
                reference_words=tcp.length,
                errors=tcp.errors,
                tcpWER=tcp.error_rate,
                insertions=tcp.insertions,
                deletions=tcp.deletions,
                substitutions=tcp.substitutions,
                cpWER=cp.error_rate,
                chronological_WER=ordered,
                recognized_words=len(words),
                padded_end_words=outside,
                seconds=sum(times),
                load_s=loading,
                inputs=digest(target / "inputs.jsonl"),
                words=digest(output),
                reference=digest(ann),
                protocol=digest(protocol),
            ),
        )
    save(
        out / "summary.json",
        dict(
            raw=read(out / "raw/scored.json"),
            separated=read(out / "separated/scored.json"),
            run=digest(protocol),
            scope="One full NOTSOFAR recording from one microphone array. Reference-channel control and enhanced audio use the same released crop writer, estimated RTTM, native Large-v3, global word offsets, organizer normalization and five-second collar. Published full-utterance ASR baseline and full-stream fault comparisons are reported separately.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference-root", type=Path, default=ROOT)
    parser.add_argument("--acceptance", type=Path, default=ACCEPT)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    main(args.inference_root, args.acceptance, args.checkpoint)
