#!/usr/bin/env python3
"""Export output-speaker/text GT plus explicitly estimated recording timestamps.

python3 export_ground_truth.py recordings/<run-directory>

Can be run during capture to save playback-clock GT. Run again after capture
to add per-turn acoustic timing estimates. Never changes the source audio.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import unicodedata
import wave

import numpy as np

import conference as c


def normalize(text):
    """One declared normalization, to be applied identically to ASR hypotheses."""
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return " ".join(token.strip("'") for token in text.split() if token.strip("'"))


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def energy_envelope(path, start, end, channels):
    """Read only the requested WAV interval and retain separate microphone energy."""
    with wave.open(str(path), "rb") as wav:
        rate, width = wav.getframerate(), wav.getsampwidth()
        if wav.getnchannels() != channels or width not in (2, 4) or rate % 50:
            raise ValueError(f"Unexpected PCM format: {path}")
        begin = round(max(0, start) * rate)
        finish = min(wav.getnframes(), round(end * rate))
        wav.setpos(begin)
        raw = wav.readframes(max(0, finish - begin))
    samples = np.frombuffer(raw, dtype="<i2" if width == 2 else "<i4")
    hop = rate // 50
    samples = samples[:len(samples) // (channels * hop) * channels * hop]
    x = samples.reshape(-1, hop, channels).astype(np.float32) / 2 ** (8 * width - 1)
    # Pool energy, rather than waveforms, to avoid phase cancellation in the array.
    return np.sqrt(np.mean(x * x, axis=(1, 2))).astype(np.float64)


def estimate_turn(raw, track, event, coarse_lag):
    """Independent constant-lag fit per turn, with 20 ms resolution.

    Longitudinal USB drift can vary by output. A separate lag per turn avoids
    calling a single software offset exact acoustic alignment. No audio is warped.
    """
    ref = energy_envelope(track, event["start"], event["end"], 1)
    window_start = max(0., event["start"] + coarse_lag - 3)
    window_end = event["end"] + coarse_lag + 3
    observed = energy_envelope(raw, window_start, window_end, 16)
    if len(observed) < len(ref) or len(ref) < 25:
        return dict(accepted=False, reason="insufficient audio")
    ref -= ref.mean()
    n = len(ref)
    sums = np.convolve(observed, np.ones(n), mode="valid")
    squares = np.convolve(observed * observed, np.ones(n), mode="valid")
    denominator = np.linalg.norm(ref) * np.sqrt(np.maximum(squares - sums * sums / n, 1e-30))
    if np.linalg.norm(ref) < 1e-12:
        return dict(accepted=False, reason="silent reference")
    scores = np.correlate(observed, ref, mode="valid") / denominator
    index = int(np.argmax(scores))
    start = window_start + index / 50
    return dict(accepted=bool(scores[index] >= .35 and index not in (0, len(scores) - 1)),
                start=start, end=start + event["end"] - event["start"],
                offset_seconds=start - event["start"], correlation=float(scores[index]),
                resolution_seconds=.02,
                method="per-turn pooled 16-microphone RMS envelope; constant lag in +/-3 s search")


def write_stm(path, rows, recording_id, clock, only_clean=False):
    lines = [f";; Clock: {clock}. Transcript comes from Earnings-21, not ASR output.\n"]
    for row in rows:
        if only_clean and not row["clean_reference"]:
            continue
        start, end = row["start"], row["end"]
        lines.append(f"{recording_id} 1 {row['speaker']} {start:.3f} {end:.3f} <O> {row['text_normalized']}\n")
    path.write_text("".join(lines), encoding="utf-8")


def write_overlaps(path, rows, clock):
    ordered = sorted(rows, key=lambda row: row["start"])
    overlaps = []
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            if b["start"] >= a["end"]:
                break
            if a["speaker"] == b["speaker"]:
                continue
            start, end = max(a["start"], b["start"]), min(a["end"], b["end"])
            if end > start:
                overlaps.append(dict(speaker_a=a["speaker"], speaker_b=b["speaker"],
                                     start=start, end=end, duration=end - start, timing_basis=clock))
    with path.open("w", newline="", encoding="utf-8-sig") as dest:
        writer = csv.DictWriter(dest, fieldnames=["speaker_a", "speaker_b", "start", "end", "duration", "timing_basis"])
        writer.writeheader()
        writer.writerows(overlaps)
    return overlaps


def export(run_folder):
    run_folder = run_folder.resolve()
    run = json.loads((run_folder / "run.json").read_text())
    plan = json.loads((run_folder / "session.json").read_text())
    mapping = json.loads((run_folder / "speaker_outputs.json").read_text())
    ports = {row["output"]: row for row in mapping["outputs"]}
    rttm_source = Path(plan["sources"]["rttm"]["path"])
    text_source = Path(plan["sources"]["transcript"]["path"])
    for kind, path in (("rttm", rttm_source), ("transcript", text_source)):
        if c.digest(path) != plan["sources"][kind]["sha256"]:
            raise ValueError(f"Source {kind} hash mismatch")
    originals = {t["id"]: t for t in c.load_turns(rttm_source, text_source)}
    for event in plan["events"]:
        original = originals[event["turn_id"]]
        if event["text"] != original["text"] or event["speaker_id"] != original["speaker"]:
            raise ValueError(f"Transcript/speaker differs from source reference: {event['turn_id']}")
    output = run_folder / "ground_truth"
    output.mkdir(exist_ok=True)
    (output / "by_speaker").mkdir(exist_ok=True)
    shutil.copy2(rttm_source, output / "source_reference.rttm")
    shutil.copy2(text_source, output / "source_reference.nlp")
    rows = []
    for event in plan["events"]:
        number = event["output"]
        tags = re.findall(r"<[^>]*>", event["text"])
        rows.append(dict(utterance_id=f"yeti_{event['turn_id']:03d}", speaker=f"speaker_{number:02d}",
                         output_speaker_number=number, name=event["name"], role=event["role"],
                         source_speaker_id=event["speaker_id"], source_turn_id=event["turn_id"],
                         usb_port=ports[number]["usb_port"], start=event["start"], end=event["end"],
                         start_frame_48000=event["start_frame"], end_frame_48000=event["end_frame"],
                         source_start=event["source_start"], source_end=event["source_end"],
                         timing_basis="playback_track_samples", text=event["text"],
                         text_normalized=normalize(event["text"]), annotation_tags=tags,
                         clean_reference=not tags))
    jsonl(output / "utterances.jsonl", rows)
    fields = ["utterance_id", "output_speaker_number", "name", "role", "start", "end", "text",
              "text_normalized", "clean_reference", "usb_port", "source_turn_id", "timing_basis"]
    with (output / "GT.csv").open("w", newline="", encoding="utf-8-sig") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for number in range(1, 11):
        selected = [r for r in rows if r["output_speaker_number"] == number]
        prefix = output / "by_speaker" / f"speaker_{number:02d}"
        prefix.with_suffix(".txt").write_text("\n\n".join(r["text"] for r in selected) + "\n", encoding="utf-8")
        Path(str(prefix) + ".normalized.txt").write_text(
            "\n".join(r["text_normalized"] for r in selected) + "\n", encoding="utf-8")
        jsonl(prefix.with_suffix(".jsonl"), selected)
    write_stm(output / "reference_playback.stm", rows, "yeti_qa20", "playback track")
    write_stm(output / "reference_playback_clean.stm", rows, "yeti_qa20", "playback track", only_clean=True)
    clip_overlaps = write_overlaps(output / "overlaps_playback_clips.csv", rows, "playback clip samples")

    # RTTM uses the original fine-grained annotated speech spans, not whole
    # speaking turns (which contain pauses). Each span follows its edited turn.
    source = plan["sources"]["rttm"]
    source_path = Path(source["path"])
    if c.digest(source_path) != source["sha256"]:
        raise ValueError("Source RTTM hash mismatch")
    spans = []
    for line in source_path.read_text().splitlines():
        parts = line.split()
        source_start, source_end = float(parts[3]), float(parts[3]) + float(parts[4])
        for row in rows:
            if parts[7] != row["source_speaker_id"]:
                continue
            a, b = max(source_start, row["source_start"]), min(source_end, row["source_end"])
            if b > a:
                spans.append(dict(utterance_id=row["utterance_id"], speaker=row["speaker"],
                                  start=row["start"] + a - row["source_start"],
                                  end=row["start"] + b - row["source_start"]))
    spans.sort(key=lambda row: row["start"])
    jsonl(output / "speech_segments_playback.jsonl", spans)
    speech_overlaps = write_overlaps(output / "overlaps_playback_speech.csv", spans, "source RTTM mapped to playback")
    (output / "reference_playback.rttm").write_text("".join(
        f"SPEAKER yeti_qa20 1 {s['start']:.3f} {s['end']-s['start']:.3f} <NA> <NA> {s['speaker']} <NA> <NA>\n"
        for s in spans), encoding="utf-8")
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), source_dataset="Earnings-21",
                    source_revision=plan["source_revision"], source_file_id=plan["file_id"],
                    transcript_origin="Pinned official reference transcript, not model-generated text",
                    source_sha256=plan["sources"]["transcript"]["sha256"],
                    speaker_map_sha256=c.digest(run_folder / "speaker_outputs.json"),
                    utterances=len(rows), output_speakers=10, duration_seconds=plan["duration"],
                    clean_utterances=sum(r["clean_reference"] for r in rows),
                    planned_clip_overlaps=len(clip_overlaps),
                    planned_clip_overlap_seconds=sum(r["duration"] for r in clip_overlaps),
                    annotated_speech_overlap_seconds=sum(r["duration"] for r in speech_overlaps),
                    uncertain_utterances=[r["utterance_id"] for r in rows if not r["clean_reference"]],
                    normalization="NFKC, lowercase, remove angle-bracket annotation tags, "
                                  "retain a-z/0-9/internal apostrophes, other punctuation to spaces; "
                                  "no number expansion or filler removal",
                    playback_timing="Exact track sample positions, not acoustic onsets in the UMA recording",
                    recording_timing="Not yet exported; requires a finalized recording",
                    reference_limits="Original annotation errors and mixed-source crosstalk may remain. "
                                     "Unintelligible/crosstalk turns are flagged; raw audio is not cleanly source-separated.")
    main = run.get("stages", {}).get("main", {})
    if main.get("status") == "passed":
        meta_folder = Path(main["recording_folder"])
        meta = json.loads((meta_folder / "metadata.json").read_text())
        raw = meta_folder / meta["files"]["raw"]
        validation = json.loads(Path(main["validation"]).read_text())
        coarse_lag = validation["speech_receipt"]["coarse_lag_seconds"]
        estimated = []
        for row, event in zip(rows, plan["events"]):
            track = Path(run["playback_session"]) / f"speaker_{row['output_speaker_number']:02d}.wav"
            fit = estimate_turn(raw, track, event, coarse_lag)
            entry = dict(row, playback_start=row["start"], playback_end=row["end"],
                         timing_basis="estimated_acoustic_envelope_alignment", alignment=fit)
            if fit["accepted"]:
                entry.update(start=fit["start"], end=fit["end"])
            else:
                entry.update(start=None, end=None)
            estimated.append(entry)
        jsonl(output / "utterances_recording_estimated.jsonl", estimated)
        with (output / "GT_recording_estimated.csv").open("w", newline="", encoding="utf-8-sig") as dest:
            writer = csv.DictWriter(dest, fieldnames=fields + ["playback_start", "playback_end",
                                                             "alignment_accepted", "alignment_correlation"],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(dict(row, alignment_accepted=row["alignment"]["accepted"],
                                  alignment_correlation=row["alignment"].get("correlation")) for row in estimated)
        accepted = [r for r in estimated if r["alignment"]["accepted"]]
        write_stm(output / "reference_recording_estimated.stm", accepted, raw.stem, "estimated acoustic timing")
        write_stm(output / "reference_recording_estimated_clean.stm", accepted, raw.stem,
                  "estimated acoustic timing", only_clean=True)
        offsets = {r["utterance_id"]: r["alignment"]["offset_seconds"] for r in accepted}
        recording_spans = [dict(s, start=s["start"] + offsets[s["utterance_id"]],
                               end=s["end"] + offsets[s["utterance_id"]])
                           for s in spans if s["utterance_id"] in offsets]
        write_overlaps(output / "overlaps_recording_estimated.csv", recording_spans,
                       "source speech annotations with estimated per-turn acoustic offsets")
        (output / "reference_recording_estimated.rttm").write_text("".join(
            f"SPEAKER {raw.stem} 1 {s['start']+offsets[s['utterance_id']]:.3f} "
            f"{s['end']-s['start']:.3f} <NA> <NA> {s['speaker']} <NA> <NA>\n"
            for s in spans if s["utterance_id"] in offsets), encoding="utf-8")
        manifest.update(recording_timing="Per-turn 20 ms RMS-envelope constant-lag estimates; inspect acceptance/correlation",
                        recording_raw=str(raw), recording_pcm_sha256=meta["verification"]["raw_pcm_sha256"],
                        accepted_timing_estimates=len(accepted), total_timing_estimates=len(estimated))
    c.dump(output / "manifest.json", manifest)
    shutil.copy2(run_folder / "ATTRIBUTION.txt", output / "ATTRIBUTION.txt")
    shutil.copy2(Path(__file__), output / "export_ground_truth.py")
    (output / "README.txt").write_text(
        "GT.csv / utterances.jsonl: 각 발화의 출력 스피커 번호, 이름, 역할, 원문, 정규화 텍스트.\n"
        "by_speaker/speaker_01.txt~speaker_10.txt: 실제 출력 위치별 대본. 1·2=발표자, 3~10=청중.\n"
        "마이크 채널 1~16은 출력 스피커 1~10과 다른 번호 체계입니다.\n"
        "reference_playback.stm/.rttm: 재생 트랙의 정확한 샘플 위치 기준. 녹음 시각으로 직접 쓰지 마세요.\n"
        "GT_recording_estimated.csv / reference_recording_estimated.* / utterances_recording_estimated.jsonl: 녹음 완료 후 생성.\n"
        "시간은 원본 음성과 녹음의 에너지 패턴으로 추정하며 실제 발화 경계의 수동 GT가 아닙니다.\n"
        "overlaps_playback_clips.csv: 의도한 동시 재생 구간. overlaps_playback_speech.csv: 원본 발화 주석 기준 겹침.\n"
        "overlaps_recording_estimated.csv: 녹음 시각 추정치를 적용한 겹침 구간이며 수동 확정 GT는 아닙니다.\n"
        "원문은 고정 버전 Earnings-21 전사입니다. <inaudible>/<crosstalk>를 임의로 채우지 않았습니다.\n"
        "*_clean.stm은 이러한 태그가 있는 턴 전체를 제외합니다. 누락 목록은 manifest.json을 확인하세요.\n"
        "WER 비교 시 가설 ASR 텍스트에도 export_ground_truth.py의 normalize()를 동일하게 적용하세요.\n"
        "분리 모델의 출력 순서는 위치 번호와 다를 수 있으므로 먼저 화자를 대응시키거나 permutation-invariant 평가를 사용하세요.\n"
        "이 GT는 전사·화자 배정 평가용입니다. 깨끗한 공간별 정답 음원이나 SI-SDR 정답을 제공하지 않습니다.\n"
        "라이선스와 수정 내역: ATTRIBUTION.txt.\n", encoding="utf-8")
    print(json.dumps(dict(output=str(output), utterances=len(rows), speakers=10,
                          clean_utterances=manifest["clean_utterances"],
                          accepted_timing_estimates=manifest.get("accepted_timing_estimates")), ensure_ascii=False))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_folder", type=Path)
    export(parser.parse_args().run_folder)
