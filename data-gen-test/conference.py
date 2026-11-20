#!/usr/bin/env python3
"""실제 Earnings-21 질의응답을 발표자 2대 + 청중 8대에서 재생합니다."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave

import numpy as np


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets" / "earnings21"
DEFAULT_MAP = ROOT / "speaker_outputs.json"
REVISION = "c05ab6fd8b4b627d123c922a22a39e993dd37635"
BASE_URL = f"https://raw.githubusercontent.com/revdotcom/speech-datasets/{REVISION}/earnings21"
FILE_ID = "4385388"
RATE = 48000
# Complete first Q&A from each analyst, plus Peter Benedict's product-roadmap
# follow-up (later questions refer back to it), then the CEO's closing remarks.
QA20_TURNS = (5, 6, 7, 8, 14, 15, 23, 24, 32, 33, 39, 40, 43, 44, 50, 51, 57, 58, 65)
# Physical numbers match the user's diagram. Adjacent questioners deliberately
# occupy different parts of the audience, while each identity stays at one port.
CAST = {
    "2": (1, "presenter", "Matt Reintjes", "CEO"),
    "3": (2, "presenter", "Paul Carbone", "CFO"),
    "4": (3, "audience", "Peter Benedict", "Baird"),
    "9": (4, "audience", "Sharon Zackfia", "William Blair"),
    "6": (5, "audience", "Alexandra Walvis", "Goldman Sachs"),
    "12": (6, "audience", "Matt Koranda", "ROTH Capital Partners"),
    "10": (7, "audience", "Robby Ohmes", "Bank of America Securities"),
    "5": (8, "audience", "Camilo Lyon", "BTIG"),
    "11": (9, "audience", "Peter Keith", "Piper Sandler"),
    "8": (10, "audience", "Randy Konik", "Jefferies"),
}
FILES = {
    "audio": (f"{FILE_ID}.mp3", f"media/{FILE_ID}.mp3"),
    "rttm": (f"{FILE_ID}.rttm", f"rttms/{FILE_ID}.rttm"),
    "transcript": (f"{FILE_ID}.nlp", f"transcripts/nlp_references/{FILE_ID}.nlp"),
    "license": ("LICENSE.md", "LICENSE.md"),
}
SOURCE_SHA256 = {
    "audio": "167ddbc4feca596d88a574a9e29299dd3217e2b21378dacc6c1f72cec930af8d",
    "rttm": "29a45640ecfc0a9ac2ee342b06b1168f1e3e7546b9764f8bca99b00877844969",
    "transcript": "9dc885a36f49cde4d3b529b3b631c5fecfa21293e76ea75bbb0f9b938b5532d0",
    "license": "f68574aae5b4abc00aedc10c6843142b0d7162c74bd13c24752a7f16a44a09b7",
}


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_assets(audio=False):
    """Fetch one pinned call, never the complete corpus; atomically cache files."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind, (name, relative) in FILES.items():
        if kind == "audio" and not audio:
            continue
        path = ASSETS / name
        if not path.exists():
            print(f"다운로드: {name}", flush=True)
            part = path.with_suffix(path.suffix + ".part")
            try:
                with urllib.request.urlopen(f"{BASE_URL}/{relative}", timeout=60) as response:
                    with part.open("wb") as dest:
                        shutil.copyfileobj(response, dest)
                if digest(part) != SOURCE_SHA256[kind]:
                    raise ValueError(f"다운로드 체크섬 불일치: {name}")
                part.replace(path)
            finally:
                part.unlink(missing_ok=True)
        if digest(path) != SOURCE_SHA256[kind]:
            raise ValueError(f"캐시 파일 체크섬 불일치: {path}")
        paths[kind] = path
    return paths


def load_turns(rttm_path, transcript_path):
    """Join consecutive same-speaker RTTM spans, keeping pauses within a turn.

    Refuse a transcript/RTTM mismatch instead of assigning text to a wrong voice.
    The downmixed call is routed by turns, not separated into clean sources.
    """
    turns = []
    previous_end = 0.0
    for line in Path(rttm_path).read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 10 or fields[0] != "SPEAKER" or fields[1] != FILE_ID:
            raise ValueError("지원하지 않는 RTTM 행입니다.")
        start, duration, speaker = float(fields[3]), float(fields[4]), fields[7]
        end = start + duration
        if not all(map(math.isfinite, (start, duration))) or start < 0 or duration <= 0:
            raise ValueError("RTTM에 잘못된 시간이 있습니다.")
        if start < previous_end - 0.0011:
            raise ValueError("겹치는 RTTM 구간: 단일 혼합 음원을 두 출력에 복제하지 않습니다.")
        if turns and turns[-1]["speaker"] == speaker:
            turns[-1]["end"] = end
        else:
            turns.append({"speaker": speaker, "start": start, "end": end})
        previous_end = end
    texts = []
    with Path(transcript_path).open(encoding="utf-8") as source:
        for word in csv.DictReader(source, delimiter="|"):
            speaker = word["speaker"]
            if not texts or texts[-1]["speaker"] != speaker:
                texts.append({"speaker": speaker, "words": []})
            texts[-1]["words"].append(word["token"] + word["punctuation"])
    if not turns or [t["speaker"] for t in turns] != [t["speaker"] for t in texts]:
        raise ValueError("전사와 RTTM의 화자 전환 순서가 다릅니다. 데이터 버전을 확인하세요.")
    for index, (turn, text) in enumerate(zip(turns, texts)):
        turn["id"] = index
        turn["text"] = " ".join(text["words"])
        # Add at most 80 ms context without crossing the adjacent speaker's
        # midpoint. The shared midpoint handles RTTM's sub-millisecond rounding.
        left = 0 if index == 0 else (turns[index - 1]["end"] + turn["start"]) / 2
        right = turn["end"] + .08 if index + 1 == len(turns) else (
            turn["end"] + turns[index + 1]["start"]) / 2
        turn["clip_start"] = max(0, turn["start"] - .08, left)
        turn["clip_end"] = min(turn["end"] + .08, right)
    return turns


def make_plan(turns, section="qa", lead_in=3.0, transition_gap=.7):
    original_ids = [t["id"] for t in turns]
    if section in ("qa20", "qa20_interactive"):
        if not set(QA20_TURNS).issubset(original_ids):
            raise ValueError("21분 세션에 필요한 원본 발화가 없습니다.")
        turns = [t for t in turns if t["id"] in QA20_TURNS]
    audience = {speaker for speaker, cast in CAST.items() if cast[1] == "audience"}
    qa_start = next(t["id"] for t in turns if t["speaker"] in audience)
    selected = [t for t in turns if t["speaker"] in CAST
                and (section == "full" or t["id"] >= qa_start)]
    if {t["speaker"] for t in selected} != set(CAST):
        raise ValueError("선택 구간에 발표자 2명과 청중 8명이 모두 존재하지 않습니다.")
    events, cursor, previous = [], round(lead_in * RATE), None
    for turn in selected:
        start, end = round(turn["clip_start"] * RATE), round(turn["clip_end"] * RATE)
        if previous is not None:
            gap = (start - previous["source_end_frame"] if turn["id"] == previous["turn_id"] + 1
                   else round(transition_gap * RATE))
            if section == "qa20_interactive":
                gap = round((-.4 if turn["id"] in (6, 15, 33, 40, 51, 58) else .15) * RATE)
            cursor += gap if section == "qa20_interactive" else max(0, gap)
        number, role, name, affiliation = CAST[turn["speaker"]]
        event = dict(turn_id=turn["id"], speaker_id=turn["speaker"], output=number,
                     role=role, name=name, affiliation=affiliation,
                     source_start_frame=start, source_end_frame=end,
                     start_frame=cursor, end_frame=cursor + end - start,
                     start=cursor / RATE, end=(cursor + end - start) / RATE,
                     source_start=start / RATE, source_end=end / RATE, text=turn["text"])
        events.append(event)
        previous, cursor = event, event["end_frame"]
    return dict(schema=1, dataset="Earnings-21", file_id=FILE_ID,
                title="YETI Q3 2020: two executives and eight analysts", section=section,
                sample_rate=RATE, total_frames=cursor + RATE, duration=(cursor + RATE) / RATE,
                source_revision=REVISION, events=events,
                omitted_speakers={"0": "conference operator", "1": "investor relations introduction"},
                timing_policy=("Original text/order/within-turn audio; 0.15 s transitions, six question-to-answer "
                               "transitions with deliberate 0.4 s overlap."
                               if section == "qa20_interactive" else
                               f"Original order and within-turn pauses; adjacent kept turns retain their gap; "
                               f"omitted complete turns replaced by {transition_gap} s gap; {lead_in} s leading silence."),
                omitted_turn_ids=[i for i in original_ids if i not in {e['turn_id'] for e in events}],
                selection_policy=("Complete first Q&A for all eight analysts, Peter Benedict's "
                                  "product-roadmap follow-up, CEO closing; other full turns omitted."
                                  if section in ("qa20", "qa20_interactive") else "All cast turns in the selected section."),
                source_separated=False,
                limitations=["Mixed call downmixed to mono and routed by reference turns; crosstalk stays mixed.",
                             "RTTM boundaries are annotations, not verified clean separation boundaries.",
                             "USB output devices are not sample-clock synchronized."])


def show_plan(plan):
    print(f"{plan['title']} / {plan['section']} / {plan['duration'] / 60:.2f}분")
    for sid, (number, role, name, _) in sorted(CAST.items(), key=lambda item: item[1][0]):
        events = [e for e in plan["events"] if e["speaker_id"] == sid]
        seconds = sum(e["end"] - e["start"] for e in events)
        print(f"  {number:2d}  {'발표자' if role == 'presenter' else '청중  '}  {name:20s} "
              f"{len(events):2d}회  {seconds:6.1f}초")
    order = list(dict.fromkeys(e["output"] for e in plan["events"] if e["role"] == "audience"))
    print("청중 질문 순서:", " → ".join(map(str, order)))


def pcm_source(audio):
    require("ffmpeg")
    target = ASSETS / f"{FILE_ID}_{RATE}_mono.wav"
    # A sidecar binds the cached decoder output to the downloaded bytes.
    marker = target.with_suffix(".json")
    source_hash = digest(audio)
    if target.exists() and marker.exists():
        info = json.loads(marker.read_text())
        if info.get("source_sha256") == source_hash and info.get("wav_sha256") == digest(target):
            return target
    print("원본을 48 kHz mono PCM으로 변환합니다.", flush=True)
    part = target.with_suffix(".part.wav")
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(audio), "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le",
                        str(part)], check=True, timeout=300)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    dump(marker, dict(source_sha256=source_hash, wav_sha256=digest(target)))
    return target


def create_sparse_wav(path, frames, rate=RATE):
    """Reserve silence as filesystem holes instead of writing ten long zero arrays."""
    size = frames * 2
    if size > 0xFFFFFFFF - 36:
        raise ValueError("WAV의 4 GiB 한도를 넘는 길이입니다.")
    header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", size + 36, b"WAVE", b"fmt ",
                         16, 1, 1, rate, rate * 2, 2, 16, b"data", size)
    with Path(path).open("xb") as dest:
        dest.write(header)
        dest.truncate(size + 44)


def read_clip(source, event):
    source.setpos(event["source_start_frame"])
    frames = event["source_end_frame"] - event["source_start_frame"]
    data = source.readframes(frames)
    if len(data) != frames * 2:
        raise ValueError(f"원본 오디오가 전사보다 짧습니다: turn {event['turn_id']}")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768


def render(plan, source_path, output, normalize=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    plan["tracks"] = []
    with wave.open(str(source_path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("원본 PCM 형식은 48 kHz, mono, 16-bit여야 합니다.")
        if max(e["source_end_frame"] for e in plan["events"]) > source.getnframes():
            raise ValueError("원본 오디오가 시간표보다 짧습니다.")
        for number in range(1, 11):
            events = [e for e in plan["events"] if e["output"] == number]
            peak, square_sum, samples = 0., 0., 0
            for event in events:
                clip = read_clip(source, event)
                peak = max(peak, float(np.max(np.abs(clip))))
                square_sum += float(np.sum(np.square(clip, dtype=np.float64)))
                samples += len(clip)
            rms = math.sqrt(square_sum / max(1, samples))
            if rms < 1e-6:
                raise ValueError(f"스피커 {number} 음원이 무음입니다.")
            gain = min(10 ** (-23 / 20) / rms, 10 ** (-3 / 20) / peak) if normalize else 1.
            name = f"speaker_{number:02d}.wav"
            path = output / name
            create_sparse_wav(path, plan["total_frames"])
            with path.open("r+b") as dest:
                for event in events:
                    clip = read_clip(source, event)
                    clip *= gain
                    fade = min(round(.005 * RATE), len(clip) // 2)
                    if fade:
                        ramp = np.linspace(0, 1, fade, dtype=np.float32)
                        clip[:fade] *= ramp
                        clip[-fade:] *= ramp[::-1]
                    pcm = np.round(np.clip(clip, -1, 32767 / 32768) * 32768).astype("<i2")
                    dest.seek(44 + event["start_frame"] * 2)
                    dest.write(pcm.tobytes())
            plan["tracks"].append(dict(output=number, file=name, frames=plan["total_frames"],
                                       gain_db=20 * math.log10(gain), sha256=digest(path)))
            print(f"  준비 완료: {name} (gain {20 * math.log10(gain):+.1f} dB)", flush=True)
    plan["processing"] = dict(normalize=normalize, target_rms_dbfs=-23, peak_ceiling_dbfs=-3,
                              edge_fade_seconds=.005, storage="sparse PCM WAV")
    dump(output / "session.json", plan)  # Commit manifest last: partial renders cannot be played.
    fields = ["start", "end", "output", "name", "role", "source_start", "source_end", "text"]
    with (output / "timeline.csv").open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(plan["events"])
    with (output / "transcript.txt").open("w", encoding="utf-8") as dest:
        dest.write("Earnings-21 / YETI Q3 2020 / original reference transcript, routed excerpt\n")
        dest.write("Text: CC BY-SA 4.0; see ATTRIBUTION.txt. Times are playback schedule times.\n\n")
        for event in plan["events"]:
            dest.write(f"[{event['start']:8.2f}–{event['end']:8.2f}] "
                       f"스피커 {event['output']:02d} {event['name']}\n{event['text']}\n\n")
    (output / "ATTRIBUTION.txt").write_text(
        f"Earnings-21, Rev.com, Del Rio et al. (2021), file {FILE_ID}.\n"
        f"https://github.com/revdotcom/speech-datasets/tree/{REVISION}/earnings21\n"
        "Paper: https://arxiv.org/abs/2104.11348\n"
        "Reference transcripts and associated alignment text: CC BY-SA 4.0.\n"
        "https://creativecommons.org/licenses/by-sa/4.0/\n"
        "Audio: original YETI Q3 2020 earnings call; the repository's LICENSE.md "
        "specifically licenses text and does not state the same license for audio.\n"
        "Changes: operator and IR introduction removed; gaps at edits shortened; "
        "mono source turns routed into ten tracks; resampled; 5 ms fades; "
        f"speaker gain normalization={normalize}. No synthesized or shuffled text.\n"
        f"Timing edits: {plan['timing_policy']}\n",
        encoding="utf-8")


def require(command):
    if not shutil.which(command):
        raise ValueError(f"필요한 명령이 없습니다: {command} (README 설치 안내 참고)")


def natural_key(value):
    return [int(piece) if piece.isdigit() else piece.lower() for piece in re.split(r"(\d+)", value)]


def discover_speakers():
    require("pactl")
    result = subprocess.run(["pactl", "--format=json", "list", "sinks"],
                            capture_output=True, text=True, timeout=10, check=True)
    sinks = [s for s in json.loads(result.stdout)
             if s.get("properties", {}).get("device.bus") == "usb"
             and "UACDemoV1.0" in s["name"]]
    for sink in sinks:
        sink["port"] = sink.get("properties", {}).get("device.bus_path")
        if not sink["port"]:
            raise ValueError("USB 포트 경로를 읽을 수 없습니다. 장치 번호만으로 자동 배정하지 않습니다.")
    return sorted(sinks, key=lambda s: natural_key(s["port"]))


def show_sinks(sinks):
    print(f"USB 스피커 {len(sinks)}대 (기존 play_10_speakers.py와 같은 USB 포트 순서)")
    for number, sink in enumerate(sinks, 1):
        print(f"  {number:2d}: {sink['port']} / ALSA card {sink.get('properties', {}).get('alsa.card', '?')}")


def bind_outputs(path, sinks):
    if len(sinks) != 10 or len({s["port"] for s in sinks}) != 10:
        raise ValueError(f"서로 다른 USB 포트의 스피커 10대가 필요합니다. 현재 {len(sinks)}대입니다.")
    data = dict(schema=1, outputs=[dict(output=i, usb_port=s["port"], sink_at_binding=s["name"])
                                   for i, s in enumerate(sinks, 1)])
    # Refuse silent renumbering of an existing physical setup.
    with Path(path).open("x", encoding="utf-8") as dest:
        json.dump(data, dest, indent=2, ensure_ascii=False)
        dest.write("\n")
    print(f"USB 포트 배정 저장: {path}\nidentify로 그림의 번호와 실제 위치를 확인하세요.")


def resolve_outputs(path, sinks):
    if not Path(path).exists():
        raise ValueError(f"스피커 배정 파일이 없습니다: {path}\n먼저 python3 conference.py bind")
    data = json.loads(Path(path).read_text())
    rows = data["outputs"]
    if len(rows) != 10 or {r["output"] for r in rows} != set(range(1, 11)):
        raise ValueError("배정 파일에는 번호 1~10이 각각 한 번 있어야 합니다.")
    if len({r["usb_port"] for r in rows}) != 10:
        raise ValueError("동일한 USB 포트가 중복 배정되어 있습니다.")
    current = {s["port"]: s for s in sinks}
    if len(current) != len(sinks):
        raise ValueError("한 USB 포트에 출력이 중복 등록되었습니다.")
    missing = [r["output"] for r in rows if r["usb_port"] not in current]
    if missing:
        raise ValueError(f"배정한 USB 스피커가 없습니다: {missing}. 포트/허브 연결을 확인하세요.")
    return {r["output"]: current[r["usb_port"]] for r in rows}


def paplay_command(sink, path, volume, number):
    return ["paplay", f"--device={sink['name']}", "--client-name=conference-replay",
            f"--stream-name=Conference speaker {number:02d}", f"--volume={round(65536 * volume / 100)}",
            "--latency-msec=100", "--property=node.dont-fallback=true",
            "--property=node.dont-reconnect=true", str(path)]


def stop_processes(processes):
    for proc in processes:
        if proc.poll() is None:
            proc.terminate()
    for proc in processes:
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)


def set_volumes(outputs, volume):
    if volume is None:
        return
    for sink in outputs.values():
        for action, value in [("set-sink-volume", f"{volume:g}%"), ("set-sink-mute", "0")]:
            subprocess.run(["pactl", action, sink["name"], value], check=True, timeout=10)
    print(f"장치 볼륨 {volume:g}%, 음소거 해제. 종료 후에도 이 설정이 유지됩니다.")


def load_session(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "session.json").read_text())
    tracks = plan["tracks"]
    if len(tracks) != 10 or {t["output"] for t in tracks} != set(range(1, 11)):
        raise ValueError("세션에 10개 출력 트랙이 필요합니다.")
    files = {}
    for track in tracks:
        path = (directory / track["file"]).resolve()
        if path.parent != directory:
            raise ValueError("트랙은 세션 폴더 안의 파일이어야 합니다.")
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (
                    RATE, 1, 2, plan["total_frames"]):
                raise ValueError(f"트랙 길이/형식이 시간표와 다릅니다: {path}")
            wav.setpos(wav.getnframes() - 1)
            if len(wav.readframes(1)) != 2:
                raise ValueError(f"잘린 WAV 파일입니다: {path}")
        if digest(path) != track["sha256"]:
            raise ValueError(f"준비 후 트랙 내용이 바뀌었습니다: {path}")
        files[track["output"]] = path
    return plan, files


def prepare_turn_clips(plan, files, folder, volume=100):
    """Extract exact reference samples; idle speakers have no open audio stream."""
    clips = []
    for i, event in enumerate(plan["events"]):
        path = Path(folder) / f"turn_{i:03d}.wav"
        with wave.open(str(files[event["output"]]), "rb") as source:
            source.setpos(event["start_frame"])
            pcm = source.readframes(event["end_frame"] - event["start_frame"])
        if len(pcm) != (event["end_frame"] - event["start_frame"]) * 2:
            raise ValueError("Truncated turn audio")
        if volume != 100:
            pcm = np.round(np.frombuffer(pcm, dtype="<i2").astype(float) * (volume / 100) ** 3).astype("<i2").tobytes()
        with wave.open(str(path), "wb") as dest:
            dest.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            dest.writeframes(pcm)
        clips.append(path)
    return clips


def play_session(directory, args):
    if args.check:
        return _play_session(directory, args)
    # Release the audio server's idle ALSA streams; aplay closes each device
    # after its turn drains instead of holding an idle device open for seconds.
    outputs = resolve_outputs(args.map, discover_speakers())
    suspended = []
    try:
        for sink in outputs.values():
            subprocess.run(["pactl", "suspend-sink", sink["name"], "1"], check=True, timeout=10)
            suspended.append(sink)
        return _play_session(directory, args)
    finally:
        for sink in suspended:
            subprocess.run(["pactl", "suspend-sink", sink["name"], "0"], check=False, timeout=10)


def alsa_command(sink, path):
    card = sink["properties"]["alsa.card"]
    return ["aplay", "-q", "-D", f"plughw:CARD={card},DEV=0", "--buffer-time=100000",
            "--period-time=20000", str(path)]


def _play_session(directory, args):
    require("aplay")
    plan, files = load_session(directory)
    outputs = resolve_outputs(args.map, discover_speakers())
    show_plan(plan)
    for number, sink in sorted(outputs.items()):
        print(f"  출력 {number:02d}: {sink['port']} "
              f"(mute={sink.get('mute', False)}, volume="
              f"{'/'.join(v.get('value_percent', '?') for v in sink.get('volume', {}).values())})")
    if args.check:
        print("오디오 파일·USB 배정 확인 완료. 소리는 재생하지 않았습니다.")
        return 0
    set_volumes(outputs, args.speaker_volume)
    processes = []
    log_path = Path(directory) / f"playback_{time.time_ns()}.jsonl"
    with tempfile.TemporaryDirectory(prefix="conference-turns-") as temp, log_path.open("x", encoding="utf-8") as log:
        clips = prepare_turn_clips(plan, files, temp, args.volume)
        for left in range(args.countdown, 0, -1):
            print(f"{left}초 후 시작…", flush=True)
            time.sleep(1)
        outputs = resolve_outputs(args.map, discover_speakers())
        started = time.monotonic()
        def record(**row):
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
        record(kind="start", utc=datetime.now(timezone.utc).isoformat(), volume=args.volume,
               usb_outputs={n: s["port"] for n, s in outputs.items()}, mode="direct_alsa_scheduled_turn_clips",
               note="Only speaking outputs open streams. Software schedule times are not acoustic measurements.")
        next_event, active = 0, []
        try:
            print("발화별 재생 중 — Ctrl+C로 모두 중지합니다.", flush=True)
            while True:
                elapsed = time.monotonic() - started
                for proc, event in list(active):
                    code = proc.poll()
                    if code is not None:
                        if code != 0 or elapsed < event["end"] - .5:
                            raise ValueError(f"스피커 {event['output']} 재생 실패/조기 종료 (code {code})")
                        record(kind="turn_finished", elapsed=elapsed, turn_id=event["turn_id"], output=event["output"])
                        active.remove((proc, event))
                    elif elapsed > event["end"] + 10:
                        raise ValueError(f"스피커 {event['output']} 재생 시간 초과")
                if args.seconds is not None and elapsed >= args.seconds:
                    record(kind="time_limit", elapsed=elapsed)
                    return 0
                if next_event == len(plan["events"]) and not active and elapsed >= plan["duration"]:
                    record(kind="complete", elapsed=elapsed)
                    return 0
                if elapsed > plan["duration"] + 15:
                    raise ValueError("예상 재생 시간을 초과했습니다.")
                while next_event < len(plan["events"]) and plan["events"][next_event]["start"] <= elapsed:
                    event = plan["events"][next_event]
                    if len(active) >= 2:
                        raise ValueError("More than two simultaneous turn streams; aborting USB overload risk")
                    number = event["output"]
                    proc = subprocess.Popen(alsa_command(outputs[number], clips[next_event]),
                                            stdin=subprocess.DEVNULL, start_new_session=True)
                    processes.append(proc)
                    active.append((proc, event))
                    print(f"[{elapsed:7.1f}s] {number:02d} {event['name']}: {event['text'][:100]}", flush=True)
                    record(kind="scheduled_turn", elapsed=elapsed, turn_id=event["turn_id"],
                           output=number, planned_start=event["start"], pid=proc.pid)
                    next_event += 1
                time.sleep(.02)
        except BaseException as exc:
            record(kind="interrupted" if isinstance(exc, KeyboardInterrupt) else "error", message=str(exc))
            raise
        finally:
            stop_processes(processes)
            print(f"재생 로그: {log_path}")


def identify(args):
    require("paplay")
    outputs = resolve_outputs(args.map, discover_speakers())
    numbers = [args.number] if args.number is not None else list(range(1, 11))
    set_volumes({n: outputs[n] for n in numbers}, args.speaker_volume)
    processes = []
    try:
        with tempfile.TemporaryDirectory(prefix="conference-identify-") as directory:
            for number in numbers:
                print(f"스피커 {number:02d}: 짧은 신호음 {number}회 — {outputs[number]['port']}", flush=True)
                tone = np.sin(2 * np.pi * 700 * np.arange(round(.14 * RATE)) / RATE) * .12
                fade = np.linspace(0, 1, round(.01 * RATE))
                tone[:len(fade)] *= fade
                tone[-len(fade):] *= fade[::-1]
                one = np.concatenate([tone, np.zeros(round(.12 * RATE))])
                data = np.concatenate([np.zeros(round(.25 * RATE)), np.tile(one, number)])
                path = Path(directory) / "identify.wav"
                with wave.open(str(path), "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(RATE)
                    wav.writeframes(np.round(data * 32767).astype("<i2").tobytes())
                proc = subprocess.Popen(paplay_command(outputs[number], path, args.volume, number),
                                        stdin=subprocess.DEVNULL, start_new_session=True)
                processes.append(proc)
                if proc.wait(timeout=len(data) / RATE + 10):
                    raise ValueError(f"스피커 {number} 테스트 실패")
                time.sleep(.6)
    finally:
        stop_processes(processes)


def bounded_float(low, high):
    def parse(value):
        result = float(value)
        if not math.isfinite(result) or not low <= result <= high:
            raise argparse.ArgumentTypeError(f"{low}~{high} 범위의 유한한 숫자여야 합니다.")
        return result
    return parse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("devices", help="USB 스피커 목록 (소리 없음)")
    bind = subs.add_parser("bind", help="현재 USB 포트 순서를 그림의 1~10번으로 저장")
    bind.add_argument("--map", type=Path, default=DEFAULT_MAP)
    prep = subs.add_parser("prepare", help="실제 대화를 내려받아 10개 재생 트랙 생성 (소리 없음)")
    prep.add_argument("--section", choices=["qa", "qa20", "qa20_interactive", "full"], default="qa")
    prep.add_argument("--output", type=Path)
    prep.add_argument("--dry-run", action="store_true", help="전사·시간표만 확인, MP3 다운로드/렌더링 없음")
    prep.add_argument("--no-normalize", action="store_true")
    play = subs.add_parser("play", help="준비한 세션 재생")
    play.add_argument("session", type=Path, nargs="?", default=ROOT / "sessions" / "yeti_qa")
    play.add_argument("--check", action="store_true", help="파일과 USB 배정만 검사 (소리 없음)")
    play.add_argument("--countdown", type=int, choices=range(0, 61), default=5, metavar="0..60")
    play.add_argument("--seconds", type=bounded_float(.1, 86400), help="시험 재생 시간 제한")
    ident = subs.add_parser("identify", help="번호 횟수만큼 신호음을 내어 실제 위치 확인")
    ident.add_argument("number", type=int, nargs="?", choices=range(1, 11))
    for sub in (play, ident):
        sub.add_argument("--map", type=Path, default=DEFAULT_MAP)
        sub.add_argument("--volume", type=bounded_float(0, 100), default=70, help="재생 스트림 볼륨, 기본 70%%")
        sub.add_argument("--speaker-volume", type=bounded_float(0, 100),
                         help="장치 볼륨 설정과 음소거 해제; 종료 후 유지됨")
    args = parser.parse_args(argv)
    try:
        if args.command == "devices":
            show_sinks(discover_speakers())
        elif args.command == "bind":
            bind_outputs(args.map, discover_speakers())
        elif args.command == "prepare":
            assets = fetch_assets()
            plan = make_plan(load_turns(assets["rttm"], assets["transcript"]), args.section)
            show_plan(plan)
            if not args.dry_run:
                output = args.output or ROOT / "sessions" / f"yeti_{args.section}"
                if output.exists():
                    raise ValueError(f"출력 폴더가 이미 있습니다. 다른 --output을 지정하세요: {output}")
                assets = fetch_assets(audio=True)
                plan["sources"] = {kind: dict(path=str(path), sha256=digest(path),
                                              url=f"{BASE_URL}/{FILES[kind][1]}")
                                   for kind, path in assets.items()}
                render(plan, pcm_source(assets["audio"]), output, not args.no_normalize)
                print(f"준비 완료: {output}\n재생: python3 {ROOT / 'conference.py'} play {output}")
        elif args.command == "identify":
            identify(args)
        elif args.command == "play":
            return play_session(args.session, args)
        return 0
    except KeyboardInterrupt:
        print("\n전체 재생을 중지했습니다.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, wave.Error, subprocess.SubprocessError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1


def handle_termination(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    # Convert SIGTERM into the same cleanup path used by Ctrl+C.
    signal.signal(signal.SIGTERM, handle_termination)
    sys.exit(main())
