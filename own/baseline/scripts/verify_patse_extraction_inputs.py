"""Verify the entire published roster or a fixed roster of completed PATSE extractions without reading transcripts."""
import argparse
from collections import defaultdict
from itertools import combinations
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from faster_whisper.vad import VadOptions, get_assets_path, get_speech_timestamps

from baselines.patse.transcribe import tokens
from evaluation.io import digest
from scripts.replay_patse_corpus import ASR, BOARD, DATA, ORDER, SELECTION, corpus, load, score


def verify(directory, snapshot, whisper, wave_dir, roster):
    files, groups = corpus(snapshot)
    keys = sorted(groups) if roster is None else roster.read_text().splitlines()
    if not keys or len(set(keys)) != len(keys) or set(keys)-set(groups):
        raise ValueError("Unknown or duplicate recording in the diagnostic roster")
    missing = [k for k in keys if not (directory/(Path(k).stem+".json")).is_file()]
    if missing:
        raise ValueError(f"Missing predictions for {len(missing)} of {len(keys)} recordings; first missing: {missing[0]}")
    protocol = directory/"protocol.json"
    config = load(protocol)
    protocol_hash = digest(protocol)
    expected = dict(snapshot=digest(snapshot), selection=digest(SELECTION), model="rooms77", asr=digest(ASR),
                    board=digest(BOARD), order=digest(ORDER), checkpoint_sha256=digest(load(SELECTION)["weight"]))
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError("The extraction protocol differs from the 77-room development selection")
    asr_hash = digest(whisper)
    vad_settings = VadOptions(**load(ASR)["silero"])
    rows, angles = {}, defaultdict(list)
    for key in keys:
        original = DATA/key
        rowsource = groups[key]
        sid = rowsource[0]["session_key"]
        loc = rowsource[0]["location"]
        capture = sf.info(original)
        path = directory/(original.stem+".json")
        pred = load(path)
        slots = {r["speaker_id"] for r in rowsource}
        if (pred["recorded_path"] != key or pred["session"] != sid or pred["location"] != loc
                or pred["input_sha256"] != files[key]["sha256"] or digest(original) != pred["input_sha256"]
                or pred["protocol_sha256"] != protocol_hash or pred["whisper_sha256"] != asr_hash
                or capture.channels != 4 or capture.samplerate != 16000
                or set(pred["transcriptions"]) != slots or set(pred["target_waves"]) != slots):
            raise ValueError(f"Original capture, extraction or ASR provenance differs for {key}")
        audio, streams = {}, {}
        for slot in sorted(slots):
            wave = wave_dir/original.stem/(slot+".wav")
            transcript = pred["transcriptions"][slot]
            sha = digest(wave)
            info = sf.info(wave)
            segments = transcript["segments"]
            if (wave.resolve() != Path(pred["target_waves"][slot]).resolve() or sha != transcript["input_sha256"]
                    or info.subtype != "FLOAT" or info.channels != 1 or info.samplerate != capture.samplerate
                    or info.frames != capture.frames or transcript["audio_seconds"] != capture.duration
                    or any(not 0 <= s["start_sample"] < s["end_sample"] <= info.frames for s in segments)
                    or tokens(" ".join(s["text"] for s in segments)) != transcript["hypothesis"]):
                raise ValueError(f"Recognizer input and stored transcript do not match: {key}, {slot}")
            samples, _ = sf.read(wave, dtype="float32")
            detected = get_speech_timestamps(samples, vad_settings, sampling_rate=info.samplerate)
            if [(t["start"], t["end"]) for t in detected] != [(s["start_sample"], s["end_sample"]) for s in segments]:
                raise ValueError(f"Independent VAD intervals differ: {key}, {slot}")
            values = samples.astype("float64")
            values -= np.mean(values)
            norm = np.linalg.norm(values)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError(f"Invalid or constant extracted stream: {key}, {slot}")
            audio[slot] = values/norm
            streams[slot] = dict(sha256=sha, words=len(transcript["hypothesis"]), verified_vad_intervals=len(detected),
                                 speech_samples=sum(t["end"]-t["start"] for t in detected))
        directions = [int(v) for v in loc.removeprefix("doa_").split("-")]
        pairs = []
        for a, b in combinations(sorted(slots), 2):
            gap = abs((directions[int(a[3:])]-directions[int(b[3:])]+180)%360-180)
            corr = float(np.dot(audio[a], audio[b]))
            identical = streams[a]["sha256"] == streams[b]["sha256"]
            texts = [pred["transcriptions"][s]["hypothesis"] for s in (a,b)]
            pairs.append(dict(slots=[a,b], angle_degrees=gap, pearson=corr, same_wave=identical,
                              identical_nonempty_text=bool(texts[0]) and texts[0] == texts[1]))
            angles[gap].append(abs(corr))
        rows[key] = dict(session=sid, location=loc, original_sha256=pred["input_sha256"],
                         prediction_sha256=digest(path), frames=capture.frames, streams=streams, pairs=pairs)
    return dict(complete=len(rows)==len(groups), published_recordings=len(groups), recordings=len(rows),
                distinct_dialogues=len({v["session"] for v in rows.values()}), targets=sum(len(v["streams"]) for v in rows.values()),
                protocol_sha256=protocol_hash, whisper_sha256=asr_hash, separator_sha256=expected["checkpoint_sha256"],
                faster_whisper_version=version("faster-whisper"), vad_sha256=digest(Path(get_assets_path())/"silero_vad_v6.onnx"),
                roster_sha256=digest(roster) if roster else None,
                pair_median_absolute_pearson={str(k):dict(pairs=len(v), median=float(np.median(v))) for k,v in sorted(angles.items())},
                scope="Signal diagnostics against ASR input receipts; no clean target, reference transcript or activity labels read.",
                meetings=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--whisper", type=Path, required=True)
    parser.add_argument("--wave-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--roster", type=Path, help="Optional line-delimited recording keys for a diagnostic subset")
    mode.add_argument("--score-complete", type=Path, metavar="RESULT", help="Write a new WER result after checking all 456 recordings")
    args = parser.parse_args()
    result = verify(args.predictions, args.snapshot, args.whisper, args.wave_dir, args.roster)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    if args.score_complete:
        files, groups = corpus(args.snapshot)
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            for name in ["protocol.json", *(Path(key).stem+".json" for key in groups)]:
                (directory/name).symlink_to((args.predictions/name).resolve())
            score(argparse.Namespace(output=directory), files, groups)
            with args.score_complete.open("x") as destination:
                destination.write((directory/"scores.json").read_text())
