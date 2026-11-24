"""Compare timed transcript speaker IDs and acoustic diarization on the same full AISHELL-4 channel."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import soundfile as sf

from evaluation.io import digest, read_rttm_recording
from evaluation.rebuild.additional_data import read_textgrid
from evaluation.rebuild.mandarin import lexical, venue_totals
from evaluation.rebuild.microphone_consensus import events
from evaluation.rebuild.score import interval_ratio, score_activity


def check_channel(flac, acoustic, transcript):
    if digest(flac) != transcript["source_sha256"] or transcript.get("channel", 0) != 0:
        raise ValueError(f"Transcript source mismatch for {flac}")
    # The diarizer consumed a lossless first-microphone WAV. Reconstruct the
    # exact file from the eight-channel int16 samples and verify its saved hash.
    with sf.SoundFile(flac) as source, BytesIO() as wave:
        if (source.samplerate, source.channels, source.subtype) != (16000, 8, "PCM_16"):
            raise ValueError(flac)
        with sf.SoundFile(wave, "w", 16000, 1, format="WAV", subtype="PCM_16") as mono:
            for block in source.blocks(blocksize=65536, dtype="int16"):
                mono.write(block[:, 0])
        if sha256(wave.getbuffer()).hexdigest() != acoustic["audio_sha256"]:
            raise ValueError(f"Diarization source mismatch for {flac}")
        if (
            acoustic["input_seconds"] != source.frames / 16000
            or transcript["input_seconds"] != acoustic["input_seconds"]
        ):
            raise ValueError(f"Recording length mismatch for {flac}")


def compare(gold, acoustic, transcript):
    seconds = acoustic["input_seconds"]
    ref = {"reference": gold, "uem": [[0, seconds]], "duration": seconds}
    predictions = {
        "nemotron": acoustic,
        "moss": {
            "segments": transcript["segments"],
            "input_seconds": seconds,
            "inference_seconds": transcript["seconds"],
            "peak_rss_kib": transcript["peak_rss_kib"],
            "peak_cuda_allocated_bytes": transcript["cuda_bytes"],
        },
    }
    row = {arm: score_activity(ref, pred) for arm, pred in predictions.items()}
    miss = {arm: events(ref, pred["segments"]) for arm, pred in predictions.items()}
    if miss["moss"].keys() != miss["nemotron"].keys():
        raise ValueError("Reference event sets disagree")
    counts = Counter()
    for key, m in miss["moss"].items():
        n = miss["nemotron"][key]
        kind = key[0]
        counts[kind + "_total"] += 1
        if m and n:
            counts[kind + "_both_missed"] += 1
        elif m:
            counts[kind + "_nemotron_only_correct"] += 1
        elif n:
            counts[kind + "_moss_only_correct"] += 1
        else:
            counts[kind + "_both_correct"] += 1
    row["events"] = dict(counts)
    return row


def summary(meetings):
    rows = list(meetings.values())
    report = {}
    for arm in ("nemotron", "moss"):
        stats = [r[arm] for r in rows]
        report[arm] = {
            k: interval_ratio(stats, k + "_errors", k + "_ref")
            for k in ("all", "1", "2", "3")
        }
        report[arm].update(
            {
                k: interval_ratio(stats, k + "_seconds", "all_ref")
                for k in ("miss", "false_alarm", "confusion")
            }
        )
    for key in ("all", "1", "2", "3"):
        pairs = [
            {
                "change": r["moss"][key + "_errors"] - r["nemotron"][key + "_errors"],
                "ref": r["moss"][key + "_ref"],
            }
            for r in rows
        ]
        report["moss_minus_nemotron_" + key] = interval_ratio(pairs, "change", "ref")
        venues = venue_totals(
            dict(zip(meetings, pairs, strict=True)), ("change", "ref")
        )
        report["moss_minus_nemotron_" + key]["venue_bootstrap"] = interval_ratio(
            list(venues.values()), "change", "ref"
        )
    report["events"] = dict(sum((Counter(r["events"]) for r in rows), Counter()))
    for kind in ("first", "return"):
        pairs = [
            {
                "change": r["events"].get(kind + "_moss_only_correct", 0)
                - r["events"].get(kind + "_nemotron_only_correct", 0),
                "ref": r["events"].get(kind + "_total", 0),
            }
            for r in rows
        ]
        report[kind + "_moss_minus_nemotron_hit_rate"] = interval_ratio(
            pairs, "change", "ref"
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "acoustic", "transcripts", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    grids = sorted((args.corpus / "test/TextGrid").glob("*.TextGrid"))
    if len(grids) != 20:
        raise ValueError("Expected the complete AISHELL-4 test split")
    rows = {
        "released_RTTM": {},
        "all_nonempty_annotations": {},
        "lexical_annotations": {},
    }
    for grid in grids:
        sid = grid.stem
        n, m = (
            json.loads((directory / (sid + ".json")).read_text())
            for directory in (args.acoustic, args.transcripts)
        )
        check_channel(args.corpus / "test/wav" / (sid + ".flac"), n, m)
        gold = read_textgrid(grid)
        for name, targets in zip(
            rows,
            (
                read_rttm_recording(grid.with_suffix(".rttm"), sid),
                gold,
                [s for s in gold if lexical(s["text"])],
            ),
            strict=True,
        ):
            rows[name][sid] = compare(targets, n, m)
    args.out.write_text(
        json.dumps(
            {
                "protocol": "Same full first-microphone waveform, default prompt for MOSS, no history injection, no oracle speaker counts. Zero collar; overlapping speakers included. Timed transcript spans are scored as activity. Differing models preclude a causal language effect.",
                "event_definition": "Retrospective whole-recording speaker assignment. Delayed first entry or absence >=30s; a hit covers at least half of the next two seconds, clipped to the turn. No streaming deadline.",
                "summary": {k: summary(v) for k, v in rows.items()},
                "meetings": rows,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
