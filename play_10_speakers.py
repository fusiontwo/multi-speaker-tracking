#!/usr/bin/env python3
"""서로 다른 WAV 10개를 USB 스피커 10대에 각각 동시에 재생합니다.

실행 예시 (Python 표준 라이브러리 + pactl/paplay 사용):
  python3 play_10_speakers.py --dry-run
  python3 play_10_speakers.py
  python3 play_10_speakers.py --speaker-volume 100
  python3 play_10_speakers.py --speaker-volume 100 --normalize
  python3 play_10_speakers.py --seconds 10 --volume 50
  python3 play_10_speakers.py --files a.wav b.wav c.wav d.wav e.wav \
      f.wav g.wav h.wav i.wav j.wav

--files의 상대 경로는 --audio-dir 기준입니다. 기본은 파일명 순 첫 10개입니다.
스피커 번호는 USB 연결 경로 순서이며, 포트를 바꾸면 배정도 바뀔 수 있습니다.
--volume은 재생 스트림 볼륨입니다. 장치 자체가 작게 설정되어 있으면
--speaker-volume 100으로 장치 볼륨을 맞추고 음소거를 해제할 수 있습니다.
이 장치 설정은 재생 종료 후에도 유지됩니다.
--normalize는 FFmpeg로 음량을 보정한 임시 복사본을 재생합니다 (원본 유지).
병렬 재생이며 샘플 단위의 동기화나 독립 USB 장치 간 클럭 동기화를 보장하지 않습니다.
"""

import argparse
import json
import math
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


COUNT = 10
DEFAULT_AUDIO_DIR = (
    Path(__file__).resolve().parent / "ami-test-data/amicorpus/ES2004a/audio"
)


class PlaybackError(ValueError):
    """A player exited unexpectedly, for example after a USB disconnection."""


def natural_key(value):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", value)]


def discover_speakers(match):
    if not shutil.which("pactl"):
        raise ValueError("pactl이 없습니다. 설치: sudo apt install pulseaudio-utils")
    result = subprocess.run(
        ["pactl", "--format=json", "list", "sinks"],
        capture_output=True, text=True, timeout=10,
    )
    if result.returncode:
        raise ValueError(
            "오디오 서버에 연결하지 못했습니다. 데스크톱 로그인 사용자로 실행하세요.\n"
            + result.stderr.strip()
        )
    sinks = json.loads(result.stdout)
    selected = []
    for sink in sinks:
        props = sink.get("properties", {})
        label = " ".join((sink["name"], sink.get("description", ""),
                          props.get("device.product.name", "")))
        if props.get("device.bus") == "usb" and match.lower() in label.lower():
            selected.append(sink)
    return sorted(selected, key=lambda sink: natural_key(
        sink.get("properties", {}).get("device.bus_path") or sink["name"]
    ))


def speaker_location(sink):
    props = sink.get("properties", {})
    return props.get("device.bus_path") or props.get("alsa.card") or sink["name"]


def select_files(audio_dir, names):
    if names is None:
        if not audio_dir.is_dir():
            raise ValueError(f"오디오 폴더가 없습니다: {audio_dir}")
        files = sorted(
            (p for p in audio_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"),
            key=lambda p: natural_key(p.name),
        )[:COUNT]
    else:
        files = [Path(name).expanduser() for name in names]
        files = [p if p.is_absolute() else audio_dir / p for p in files]
    if len(files) != COUNT:
        raise ValueError(f"서로 다른 WAV {COUNT}개가 필요합니다. 찾은 파일: {len(files)}개")

    selected = []
    identities = set()
    for path in files:
        path = path.resolve(strict=True)
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity in identities:
            raise ValueError(f"같은 파일을 중복 지정했습니다: {path}")
        identities.add(identity)
        try:
            with wave.open(str(path), "rb") as wav:
                frames, rate = wav.getnframes(), wav.getframerate()
                if frames <= 0 or rate <= 0:
                    raise ValueError(f"빈 WAV 파일입니다: {path}")
                wav.setpos(frames - 1)
                if len(wav.readframes(1)) != wav.getnchannels() * wav.getsampwidth():
                    raise ValueError(f"WAV 데이터가 잘렸습니다: {path}")
                selected.append((path, frames / rate))
        except (wave.Error, EOFError) as exc:
            raise ValueError(f"PCM WAV 파일을 읽을 수 없습니다: {path}: {exc}") from exc
    return selected


def show_speaker(number, sink):
    props = sink.get("properties", {})
    levels = "/".join(v.get("value_percent", "?") for v in sink.get("volume", {}).values())
    print(f"[{number:02d}] {sink.get('description', sink['name'])} "
          f"(ALSA card {props.get('alsa.card', '?')}, 현재 볼륨 {levels}, "
          f"음소거 {'ON' if sink.get('mute') else 'OFF'})")
    print(f"     USB: {speaker_location(sink)}")
    print(f"     출력: {sink['name']}")


def set_speaker_volume(speakers, volume):
    for number, sink in enumerate(speakers, 1):
        for action, value in (("set-sink-volume", f"{volume:g}%"), ("set-sink-mute", "0")):
            result = subprocess.run(
                ["pactl", action, sink["name"], value],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode:
                raise ValueError(f"스피커 {number:02d} 볼륨 설정 실패: {result.stderr.strip()}")
    print(f"장치 {len(speakers)}대 볼륨 {volume:g}%, 음소거 OFF로 설정했습니다. "
          "이 설정은 재생 종료 후에도 유지됩니다.", flush=True)


def normalize_files(files, directory):
    if not shutil.which("ffmpeg"):
        raise ValueError("음량 보정에는 ffmpeg가 필요합니다. 설치: sudo apt install ffmpeg")

    def convert(number, source, duration):
        folder = Path(directory) / f"{number:02d}"
        folder.mkdir()
        target = folder / source.name
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
             "-threads", "1", "-filter_threads", "1", "-i", str(source),
             "-af", "loudnorm=I=-23:TP=-3:LRA=7", "-ar", "48000", "-ac", "2",
             "-c:a", "pcm_s16le", str(target)],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode:
            raise ValueError(f"음량 보정 실패: {source.name}: {result.stderr.strip()}")
        return number, target, duration

    normalized = [None] * len(files)
    print(f"{len(files)}개 파일의 재생 음량을 보정합니다. 준비가 끝나면 동시에 시작합니다.", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(convert, i, path, duration)
                   for i, (path, duration) in enumerate(files)]
        for future in as_completed(futures):
            number, target, duration = future.result()
            normalized[number] = (target, duration)
            print(f"  준비 완료 [{number + 1:02d}]: {target.name}", flush=True)
    return normalized


def play(speakers, files, volume, seconds, speaker_volume=None):
    if not shutil.which("paplay"):
        raise ValueError("paplay가 없습니다. 설치: sudo apt install pulseaudio-utils")
    if speaker_volume is not None:
        set_speaker_volume(speakers, speaker_volume)

    stopped = threading.Event()
    received_signal = 0
    processes = []

    def stop(signum, _frame):
        nonlocal received_signal
        received_signal = signum
        stopped.set()

    previous_handlers = {
        sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        for number, (sink, (path, _duration)) in enumerate(zip(speakers, files), 1):
            if stopped.is_set():
                break
            command = [
                "paplay", f"--device={sink['name']}",
                "--client-name=ami-10-speakers",
                f"--stream-name=Speaker {number:02d}: {path.name}",
                f"--volume={round(65536 * volume / 100)}",
                "--latency-msec=100",
                # Keep PipeWire from routing a disconnected speaker to another sink.
                # https://docs.pipewire.org/page_man_pipewire-props_7.html
                "--property=node.dont-fallback=true",
                "--property=node.dont-reconnect=true",
                str(path),
            ]
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
            processes.append((number, path, proc))

        print("재생 중입니다. Ctrl+C로 10대를 모두 중지합니다.", flush=True)
        deadline = None if seconds is None else time.monotonic() + seconds
        while not stopped.is_set():
            statuses = [(n, path, proc.poll()) for n, path, proc in processes]
            for number, path, code in statuses:
                if code not in (None, 0):
                    raise PlaybackError(f"스피커 {number:02d} 재생 실패: {path.name} (종료 코드 {code})")
            if all(code == 0 for _, _, code in statuses):
                print("모든 파일 재생이 끝났습니다.")
                return 0
            if deadline is not None and time.monotonic() >= deadline:
                print(f"{seconds:g}초 실행 완료. 전체 재생을 중지합니다.")
                return 0
            stopped.wait(0.05)
        print("\n전체 재생을 중지합니다.")
        return 128 + received_signal
    finally:
        # Terminate only this script's children, including after partial startup failure.
        for _, _, proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for _, _, proc in processes:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def play_group(speakers, files, args):
    # Re-resolve by physical USB port after conversion or a transient disconnect.
    locations = [speaker_location(sink) for sink in speakers]
    for attempt in range(3):
        deadline = time.monotonic() + 10
        while True:
            current = {speaker_location(s): s for s in discover_speakers(args.speaker_filter)}
            if all(location in current for location in locations):
                speakers = [current[location] for location in locations]
                break
            if time.monotonic() >= deadline:
                raise ValueError("선택한 USB 스피커 일부가 연결되지 않았습니다. 케이블/USB 허브를 확인하세요.")
            time.sleep(0.5)
        try:
            return play(speakers, files, args.volume, args.seconds, args.speaker_volume)
        except PlaybackError as exc:
            if attempt == 2:
                raise
            print(f"{exc}\nUSB 출력을 다시 확인한 뒤 10대를 처음부터 함께 재시작합니다 "
                  f"(재시도 {attempt + 1}/2).", flush=True)
            time.sleep(2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR, help="WAV 폴더")
    parser.add_argument("--speaker-filter", default="UACDemoV1.0", help="USB 출력 장치 이름 필터")
    parser.add_argument("--files", nargs=COUNT, metavar="WAV", help="스피커 순서대로 배정할 WAV 10개")
    parser.add_argument("--list", action="store_true", help="일치하는 USB 스피커만 확인")
    parser.add_argument("--dry-run", action="store_true", help="장치와 파일 배정을 확인하고 종료 (소리 없음)")
    parser.add_argument("--volume", type=float, default=100, help="재생 스트림 볼륨 0~100 (기본 100)")
    parser.add_argument("--speaker-volume", type=float,
                        help="장치 볼륨 0~100 설정 및 음소거 해제 (생략 시 현재 설정, 종료 후에도 유지)")
    parser.add_argument("--normalize", action="store_true",
                        help="작은 원본 음량을 보정한 임시 WAV 재생 (FFmpeg 필요, 원본 유지)")
    parser.add_argument("--seconds", type=float, help="전체 시작 후 지정한 초만큼 실행하고 중지")
    args = parser.parse_args(argv)
    if not math.isfinite(args.volume) or not 0 <= args.volume <= 100:
        parser.error("--volume은 0~100이어야 합니다.")
    if args.speaker_volume is not None and (
        not math.isfinite(args.speaker_volume) or not 0 <= args.speaker_volume <= 100
    ):
        parser.error("--speaker-volume은 0~100이어야 합니다.")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds는 0보다 큰 유한한 숫자여야 합니다.")

    try:
        speakers = discover_speakers(args.speaker_filter)
        if args.list:
            print(f"일치하는 USB 출력 장치: {len(speakers)}대")
            for number, sink in enumerate(speakers, 1):
                show_speaker(number, sink)
            return 0
        if len(speakers) != COUNT:
            raise ValueError(
                f"USB 스피커가 정확히 {COUNT}대 필요합니다. 현재 {len(speakers)}대입니다. "
                "--list로 확인하거나 --speaker-filter를 조정하세요."
            )
        if len({speaker_location(sink) for sink in speakers}) != COUNT:
            raise ValueError("한 USB 장치에 여러 출력이 잡혔습니다. --speaker-filter를 좁혀 주세요.")
        files = select_files(args.audio_dir.expanduser().resolve(), args.files)
        print("스피커 → 파일 배정 (USB 연결 경로 순서):")
        for number, (sink, (path, duration)) in enumerate(zip(speakers, files), 1):
            show_speaker(number, sink)
            print(f"     파일: {path.name} ({duration:.1f}초)")
        print(f"재생 스트림 볼륨: {args.volume:g}% (각 스피커의 시스템 볼륨/음소거 설정도 적용)")
        if args.speaker_volume is not None:
            print(f"재생 시 장치 볼륨을 {args.speaker_volume:g}%로 설정하고 음소거를 해제합니다.")
        if args.dry_run:
            print("확인 완료. --dry-run 없이 실행하면 재생합니다.")
            return 0
        if args.normalize:
            with tempfile.TemporaryDirectory(prefix="ami-speakers-normalized-") as directory:
                files = normalize_files(files, directory)
                return play_group(speakers, files, args)
        return play_group(speakers, files, args)
    except KeyboardInterrupt:
        print("\n중지했습니다.", file=sys.stderr)
        return 130
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
