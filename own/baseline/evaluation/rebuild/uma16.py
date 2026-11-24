"""Register co-present UMA-16 meetings or the separate replay and score on the recording clock."""

import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf

from evaluation.io import digest, read_rttm_recording
from evaluation.intervals import activity_segments, by_speaker
from evaluation.metrics import diarization


def prepare(capture, ground_truth, output):
    info = sf.info(capture)
    meta = json.loads((ground_truth / "manifest.json").read_text())
    if (info.channels, info.samplerate, info.subtype) != (16, 16000, "PCM_32"):
        raise ValueError("Expected the original 16-channel, 16 kHz PCM32 recording")
    reference_file = ground_truth / "reference_recording_estimated.rttm"
    transcript = ground_truth / "utterances_recording_estimated.jsonl"
    reference = read_rttm_recording(reference_file, capture.stem)
    turns = [json.loads(s) for s in transcript.read_text().splitlines()]
    speakers = {s["speaker"] for s in reference}
    if not 8 <= len(speakers) <= 10 or len(turns) != meta["accepted_timing_estimates"]:
        raise ValueError("Participant or accepted reference timing mismatch")
    output.mkdir(parents=True, exist_ok=False)
    pcm = hashlib.sha256()
    with (
        sf.SoundFile(capture) as raw,
        sf.SoundFile(output / "uma.wav", "w", 16000, 1, subtype="PCM_32") as mono,
    ):
        for block in raw.blocks(blocksize=16000, dtype="int32", always_2d=True):
            pcm.update(block.astype("<i4", copy=False).tobytes())
            mono.write(block[:, 0])
    if pcm.hexdigest() != meta["recording_pcm_sha256"]:
        raise ValueError("Original PCM checksum mismatch")
    row = dict(
        session="uma",
        cohort="physical_loudspeaker_replay",
        duration=info.duration,
        uem=[[0.0, info.duration]],
        reference=reference,
        turns=turns,
        speakers=sorted(speakers),
        source_file=capture.name,
        source_sha256=digest(capture),
        pcm_sha256=pcm.hexdigest(),
        mono_sha256=digest(output / "uma.wav"),
        rttm_sha256=digest(reference_file),
        transcript_sha256=digest(transcript),
        reference_clock=meta["recording_timing"],
        uncertain=meta["uncertain_utterances"],
        geometry="Physical channel zero for mono; other channel subsets must be explicit.",
    )
    (output / "uma.json").write_text(json.dumps(row, indent=1) + "\n")


def register(capture, rttm, transcript, output, participants):
    """Register one live meeting. Transcript rows use speaker/start/end/text on the WAV clock."""
    import math
    import tempfile

    info = sf.info(capture)
    if (
        info.format not in ("WAV", "WAVEX", "RF64")
        or info.channels != 16
        or info.subtype not in ("PCM_16", "PCM_24", "PCM_32")
    ):
        raise ValueError("Expected an interleaved 16-channel original integer PCM WAV")
    sid = capture.stem
    roster = set(participants)
    if len(participants) != len(roster) or not 8 <= len(roster) <= 10:
        raise ValueError("Provide 8–10 distinct enrolled participants")
    reference = read_rttm_recording(rttm, sid)
    turns = [
        json.loads(line) for line in transcript.read_text().splitlines() if line.strip()
    ]
    if not reference or not turns:
        raise ValueError("Empty reference activity or transcript")
    for row in reference + turns:
        if (
            row["speaker"] not in roster
            or not all(math.isfinite(row[k]) for k in ("start", "end"))
            or not 0 <= row["start"] < row["end"] <= info.duration + 1 / info.samplerate
        ):
            raise ValueError(f"Invalid participant or time range: {row}")
    if any(not isinstance(r["text"], str) or not r["text"].strip() for r in turns):
        raise ValueError("Expected nonempty utterance text")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        folder = Path(stage) / "registered"
        folder.mkdir()
        mono = folder / (sid + ".wav")
        with (
            sf.SoundFile(capture) as raw,
            sf.SoundFile(mono, "w", info.samplerate, 1, subtype=info.subtype) as ch0,
        ):
            for block in raw.blocks(blocksize=65536, dtype="int32", always_2d=True):
                ch0.write(block[:, 0])
        row = dict(
            session=sid,
            cohort="co_present_natural_conversation",
            source_file=capture.name,
            source_sha256=digest(capture),
            mono_sha256=digest(mono),
            rttm_sha256=digest(rttm),
            transcript_sha256=digest(transcript),
            samplerate=info.samplerate,
            channels=16,
            subtype=info.subtype,
            reference_clock="original recording in seconds",
            duration=info.duration,
            speakers=sorted(roster),
            uem=[[0, info.duration]],
            reference=reference,
            turns=turns,
        )
        (folder / (sid + ".json")).write_text(json.dumps(row, indent=1) + "\n")
        folder.rename(output)


def channels(capture, reference, output, indices):
    if len(set(indices)) != len(indices) or any(i not in range(16) for i in indices):
        raise ValueError("Expected unique zero-based UMA-16 channels")
    if digest(capture) != json.loads(reference.read_text())["source_sha256"]:
        raise ValueError("Different capture")
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_suffix(".partial")
    with (
        sf.SoundFile(capture) as raw,
        sf.SoundFile(
            partial,
            "w",
            raw.samplerate,
            len(indices),
            format="WAV",
            subtype=raw.subtype,
        ) as subset,
    ):
        for block in raw.blocks(blocksize=16000, dtype="int32", always_2d=True):
            subset.write(block[:, indices])
    partial.replace(output)


def check_prediction_input(ref, pred):
    if pred.get("session") is not None and pred["session"] != ref["session"]:
        raise ValueError("Prediction session differs from the registered session")
    observed = {
        pred[k]
        for k in ("audio_sha256", "source_sha256", "input_sha256")
        if pred.get(k)
    }
    if observed - {ref["mono_sha256"], ref["source_sha256"]}:
        raise ValueError(
            "Prediction waveform differs from the registered capture or channel zero"
        )
    return (
        "matched waveform SHA-256"
        if observed
        else "waveform digest absent from prediction"
    )


def score(ref, hypothesis):
    turns = ref["reference"]
    summary = diarization(turns, hypothesis, ref["uem"])
    mapping = summary["mapping"]
    per = {}
    combined = [dict(r, speaker="r:" + r["speaker"]) for r in turns] + [
        dict(r, speaker="h:" + str(r["speaker"])) for r in hypothesis
    ]
    intervals = activity_segments(by_speaker(combined, ref["uem"]), ref["uem"])
    for spk in sorted(set(ref.get("speakers", ())) | {r["speaker"] for r in turns}):
        windows = [
            (a, b, any(mapping.get(i[2:]) == spk for i in active if i.startswith("h:")))
            for a, b, active in intervals
            if "r:" + spk in active
        ]
        correct = sum(b - a for a, b, hit in windows if hit)
        duration = sum(b - a for a, b, _ in windows)
        parts = [r for r in turns if r["speaker"] == spk]
        missed = sum(
            not any(hit and a < r["end"] and b > r["start"] for a, b, hit in windows)
            for r in parts
        )
        utterances = [r for r in ref.get("turns", []) if r["speaker"] == spk]
        per[spk] = dict(
            utterances=len(utterances),
            zero_identified_utterances=sum(
                not any(
                    hit and a < r["end"] and b > r["start"] for a, b, hit in windows
                )
                for r in utterances
            ),
            reference_seconds=duration,
            identified_seconds=correct,
            identity_recall=correct / duration if duration else None,
            segments=len(parts),
            zero_identified_segments=missed,
        )
    return dict(activity=summary, speakers=per)


def score_transcript(ref, prediction):
    from collections import defaultdict
    from meeteval.wer.wer.cp import cp_word_error_rate
    from meeteval.wer.wer.siso import siso_word_error_rate
    from evaluation.rebuild.score import tokens

    def grouped(segments):
        streams = defaultdict(list)
        for segment in sorted(segments, key=lambda r: r["start"]):
            streams[str(segment["speaker"])].append(segment["text"])
        return {speaker: tokens(" ".join(text)) for speaker, text in streams.items()}

    reference = grouped(ref["turns"])
    hypothesis = (
        {s: tokens(text) for s, text in prediction["streams"].items()}
        if "streams" in prediction
        else grouped(prediction["segments"])
    )
    stats = cp_word_error_rate(
        reference, hypothesis, reference_sort=False, hypothesis_sort=False
    )
    pairs = []
    for ref_id, hyp_id in stats.assignment:
        metric = siso_word_error_rate(
            reference.get(ref_id, ""), hypothesis.get(hyp_id, "")
        )
        pairs.append(
            dict(
                reference=ref_id,
                hypothesis=hyp_id,
                errors=metric.errors,
                words=metric.length,
                insertions=metric.insertions,
                deletions=metric.deletions,
                substitutions=metric.substitutions,
            )
        )
    if sum(r["errors"] for r in pairs) != stats.errors:
        raise ValueError("Speaker-wise errors disagree with pooled assignment")
    return dict(
        cpWER=stats.error_rate,
        errors=stats.errors,
        words=stats.length,
        assignment=pairs,
        transcript_sha256=ref["transcript_sha256"],
        normalization="NFKC, casefold, word tokens with internal apostrophes",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("prepare")
    for key in ("capture", "ground_truth", "output"):
        generate.add_argument(key, type=Path)
    live = commands.add_parser("register")
    for key in ("capture", "rttm", "transcript", "output"):
        live.add_argument(key, type=Path)
    live.add_argument("--participants", required=True, nargs="+")
    evaluate = commands.add_parser("score")
    for key in ("reference", "prediction", "output"):
        evaluate.add_argument(key, type=Path)
    words = commands.add_parser("words")
    for key in ("reference", "prediction", "output"):
        words.add_argument(key, type=Path)
    subset = commands.add_parser("channels")
    for key in ("capture", "reference", "output"):
        subset.add_argument(key, type=Path)
    subset.add_argument("indices", type=int, nargs="+")
    a = parser.parse_args()
    if a.action == "register":
        register(a.capture, a.rttm, a.transcript, a.output, a.participants)
    elif a.action == "channels":
        channels(a.capture, a.reference, a.output, a.indices)
    elif a.action == "prepare":
        prepare(a.capture, a.ground_truth, a.output)
    else:
        ref = json.loads(a.reference.read_text())
        if a.action == "words":
            prediction = json.loads(a.prediction.read_text())
            provenance = check_prediction_input(ref, prediction)
            result = score_transcript(ref, prediction)
            result.update(
                source_sha256=ref["source_sha256"],
                prediction_sha256=digest(a.prediction),
                input_verification=provenance,
            )
            with a.output.open("x") as f:
                json.dump(result, f, indent=1)
            return
        if a.prediction.suffix == ".rttm":
            hyp = read_rttm_recording(a.prediction, ref["session"])
            provenance = "RTTM recording ID checked; no waveform digest in RTTM"
        else:
            pred = json.loads(a.prediction.read_text())
            provenance = check_prediction_input(ref, pred)
            hyp = pred["segments"]
        result = score(ref, hyp)
        result.update(
            source_sha256=ref["source_sha256"],
            input_verification=provenance,
            reference_sha256=ref["rttm_sha256"],
            prediction_sha256=digest(a.prediction),
        )
        with a.output.open("x") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
