#!/usr/bin/env python3
"""Save code/config, run a 60 s UMA-16 test, validate it, then record the full Q&A.

python3 record_conference.py
python3 record_conference.py --test-only
python3 record_conference.py --session sessions/yeti_qa20 --output recordings

Only this runner's recorder/player children are stopped. Existing recordings
are never overwritten. A failed test never starts the main recording.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import wave

import numpy as np

import conference as c
import export_ground_truth as gt

ROOT = Path(__file__).resolve().parent
RECORDER = ROOT / "recorder" if (ROOT / "recorder").is_dir() else ROOT.parent / "uma-channel-manipulation"


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def utc():
    return datetime.now(timezone.utc).isoformat()


def quality_gate(meta, minimum_seconds):
    failures = []
    if meta.get("status") not in ("complete", "stopped") or meta.get("error"):
        failures.append(f"capture status: {meta.get('status')}, error: {meta.get('error')}")
    if meta.get("active_channels") != list(range(1, 17)) or meta.get("muted_channels") != []:
        failures.append("all 16 physical microphones must be enabled")
    if meta.get("channels") != 16 or meta.get("sample_format") != "S32_LE":
        failures.append("expected 16-channel S32_LE capture")
    if meta.get("duration_seconds", 0) < minimum_seconds:
        failures.append("recording shorter than playback")
    if not meta.get("verification", {}).get("all_saved_channels_bit_exact"):
        failures.append("raw/mono sample verification failed")
    if len(meta.get("files", {}).get("channels", [])) != 16:
        failures.append("16 mono channel files were not saved")
    levels = meta.get("levels", [])
    if {r["channel"] for r in levels} != set(range(1, 17)):
        failures.append("missing channel level measurements")
    for row in levels:
        if row.get("rms_dbfs") is None or row["rms_dbfs"] < -75:
            failures.append(f"channel {row['channel']}: silent/very low input")
        if row.get("loudest_100ms_rms_dbfs") is None or row["loudest_100ms_rms_dbfs"] < -55:
            failures.append(f"channel {row['channel']}: no substantial signal activity")
        if row.get("near_clipped_samples", 0) > .0001 * max(1, meta.get("frames", 0)):
            failures.append(f"channel {row['channel']}: excessive near-clipping")
    return dict(passed=not failures, failures=failures, duration_seconds=meta.get("duration_seconds"),
                channels=len(levels), levels=levels,
                scope="File integrity and digital levels; not an intelligibility or acoustic calibration score.")


def speech_alignment(raw_path, files, seconds=60):
    """Correlate 20 ms energy envelopes to distinguish replay from just room noise.

    Uses the first minute only, at one common lag. This is a coarse receipt check,
    not sample-accurate alignment, spatial validation, or long-term drift fitting.
    """
    bins_per_second = 50
    count = round(seconds * c.RATE)
    reference = np.zeros(count, dtype=np.float32)
    for path in files.values():
        with wave.open(str(path), "rb") as wav:
            part = np.frombuffer(wav.readframes(count), dtype="<i2").astype(np.float32) / 32768
            reference[:len(part)] += part
    hop = c.RATE // bins_per_second
    ref = np.sqrt(np.mean(reference[:len(reference) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    with wave.open(str(raw_path), "rb") as wav:
        rate = wav.getframerate()
        if wav.getnchannels() != 16 or wav.getsampwidth() != 4 or rate % bins_per_second:
            raise ValueError("Unexpected raw PCM format for receipt check")
        data = np.frombuffer(wav.readframes(round((seconds + 15) * rate)), dtype="<i4")
    hop = rate // bins_per_second
    usable = len(data) // (hop * 16) * hop * 16
    blocks = data[:usable].reshape(-1, hop, 16).astype(np.float32) / (2 ** 31)
    observed = np.sqrt(np.mean(blocks ** 2, axis=1))
    ref = ref.astype(np.float64)
    ref -= ref.mean()
    ref_norm = float(np.linalg.norm(ref))
    n = len(ref)
    if len(observed) < n or ref_norm == 0:
        raise ValueError("Not enough nonzero reference/recording audio for receipt check")
    scores = []
    for channel in range(16):
        x = observed[:, channel].astype(np.float64)
        sums = np.convolve(x, np.ones(n), mode="valid")
        squares = np.convolve(x * x, np.ones(n), mode="valid")
        denominator = ref_norm * np.sqrt(np.maximum(squares - sums * sums / n, 1e-30))
        scores.append(np.correlate(x, ref, mode="valid") / denominator)
    scores = np.stack(scores)
    lag = int(np.argmax(scores.mean(axis=0)))
    correlation = scores[:, lag]
    return dict(passed=bool(np.min(correlation) >= .25),
                coarse_lag_seconds=lag / bins_per_second,
                channel_correlations=[float(v) for v in correlation],
                minimum_correlation=float(np.min(correlation)), threshold=.25,
                scope="First 60 s energy-envelope receipt check only; not sample-clock synchronization.")


def build_probe(plan, files, folder):
    """Sixty seconds that actually exercise every output, four seconds each."""
    folder.mkdir()
    probe = copy.deepcopy(plan)
    probe.update(section="all_outputs_60s_probe", duration=60., total_frames=60 * c.RATE, events=[], tracks=[])
    for number in range(1, 11):
        original = next(e for e in plan["events"] if e["output"] == number)
        event = dict(original)
        start = 4.6 if number == 2 else 1 + 6 * (number - 1)
        event.update(start=float(start), end=float(start + 4), start_frame=round(start * c.RATE),
                     end_frame=round((start + 4) * c.RATE), source_start=original["source_start"] + 1,
                     source_end=original["source_start"] + 5,
                     source_start_frame=original["source_start_frame"] + c.RATE,
                     source_end_frame=original["source_start_frame"] + 5 * c.RATE,
                     text=f"Speaker {number:02d}: four-second diagnostic excerpt; not a complete transcript")
        probe["events"].append(event)
        path = folder / f"speaker_{number:02d}.wav"
        c.create_sparse_wav(path, probe["total_frames"])
        with wave.open(str(files[number]), "rb") as source:
            source.setpos(original["start_frame"] + c.RATE)
            pcm = source.readframes(4 * c.RATE)
        if len(pcm) != 8 * c.RATE:
            raise ValueError("Probe source is too short")
        with path.open("r+b") as dest:
            dest.seek(44 + event["start_frame"] * 2)
            dest.write(pcm)
        probe["tracks"].append(dict(output=number, file=path.name, frames=probe["total_frames"], sha256=c.digest(path)))
    c.dump(folder / "session.json", probe)
    return c.load_session(folder)


def all_turn_receipt(raw, plan, files, coarse_lag):
    results = []
    for event in plan["events"]:
        fit = gt.estimate_turn(raw, files[event["output"]], event, coarse_lag)
        results.append(dict(turn_id=event["turn_id"], output=event["output"], **fit))
    return dict(passed=bool(results) and all(r["accepted"] for r in results), turns=results,
                scope="Every intended turn must correlate with recorded speech; pooled microphone energy, not spatial identification.")


class Run:
    def __init__(self, args):
        self.args = args
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.folder = args.output.resolve() / f"{stamp}_conference_16ch"
        self.folder.mkdir(parents=True, exist_ok=False)
        self.state = dict(status="preparing", created_at=utc(), folder=str(self.folder), stages={})
        self.recorder = None
        self.player = None
        self.original_volumes = None
        self.save()

    def save(self, **fields):
        self.state.update(fields, updated_at=utc())
        atomic_json(self.folder / "run.json", self.state)

    def snapshot(self, plan):
        code = self.folder / "code"
        code.mkdir()
        for name in ("conference.py", "record_conference.py", "export_ground_truth.py", "uma_all_channels.py", "requirements.txt"):
            shutil.copy2(ROOT / name, code / name)
        recorder = code / "recorder"
        recorder.mkdir()
        shutil.copy2(RECORDER / "uma.py", recorder / "uma.py")
        shutil.copytree(RECORDER / "uma_recorder", recorder / "uma_recorder",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(self.args.map, self.folder / "speaker_outputs.json")
        for name in ("session.json", "timeline.csv", "transcript.txt", "ATTRIBUTION.txt"):
            shutil.copy2(self.args.session / name, self.folder / name)
        code_hashes = {str(p.relative_to(code)): c.digest(p) for p in code.rglob("*") if p.is_file()}
        self.recorder_script = recorder / "uma.py"
        self.recorder_state = recorder / ".uma" / "state.json"
        self.play_script = code / "conference.py"
        self.map = self.folder / "speaker_outputs.json"
        self.save(code_sha256=code_hashes, python=sys.executable,
                  playback_session=str(self.args.session), playback_duration_seconds=plan["duration"],
                  sample_rate=self.args.rate, input_channels=list(range(1, 17)), sample_format="S32_LE",
                  input_gain_db=0, stream_volume=self.args.volume, speaker_volume=100,
                  clock_note="Software timestamps are not measured acoustic onset times.")

    def recorder_progress(self):
        state = read_json(self.recorder_state)
        return state if self.recorder and state.get("pid") == self.recorder.pid else {}

    def stop_player(self):
        if self.player and self.player.poll() is None:
            self.player.terminate()  # conference.py SIGTERM handler cleans up its ten players.
            self.player.wait(timeout=15)

    def finish_recorder(self):
        if not self.recorder:
            return
        state = self.recorder_progress()
        if self.recorder.poll() is None and state.get("phase") not in ("finalizing", "complete", "stopped", "error"):
            self.recorder.send_signal(signal.SIGINT)
        started, announced = time.monotonic(), 0
        while self.recorder.poll() is None:
            elapsed = time.monotonic() - started
            if elapsed > 1200:
                raise RuntimeError("Recorder finalization has not finished after 20 minutes; preserve files and inspect logs")
            if elapsed - announced >= 30:
                print(f"녹음 저장·채널 분리·샘플 검증 중 ({elapsed:.0f}초)…", flush=True)
                announced = elapsed
            time.sleep(.5)

    def stage(self, label, duration, files, is_test=False, session=None):
        session = session or self.args.session
        stage_plan = read_json(session / "session.json")
        directory = self.folder / label
        directory.mkdir()
        stage = dict(status="starting", requested_playback_seconds=duration, started_at=utc())
        self.state["stages"][label] = stage
        self.save(status=label)
        record_command = ["/usr/bin/python3", str(self.recorder_script), "record", "--card", "UMA16v2",
                          "--config", str(self.folder / "code" / "uma_all_channels.py"),
                          "--rate", str(self.args.rate), "--seconds", str(math.ceil(duration) + 30),
                          "--countdown", "0", "--output", str(directory), "--label", label]
        play_command = [sys.executable, "-u", str(self.play_script), "play", str(session),
                        "--map", str(self.map), "--volume", str(self.args.volume), "--countdown", "0"]
        if is_test:
            play_command += ["--seconds", str(duration)]
        stage.update(record_command=record_command, play_command=play_command)
        with (directory / "recorder.log").open("w") as rlog, (directory / "player.log").open("w") as plog:
            self.recorder = subprocess.Popen(record_command, stdout=rlog, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, start_new_session=True)
            self.save(recorder_pid=self.recorder.pid)
            try:
                deadline = time.monotonic() + 30
                while True:
                    state = self.recorder_progress()
                    if self.recorder.poll() is not None or state.get("phase") == "error":
                        raise RuntimeError(f"Recorder startup failed; see {directory / 'recorder.log'}")
                    if state.get("phase") == "recording" and state.get("frames", 0) > 0:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Timed out waiting for actual microphone input")
                    time.sleep(.1)
                if state.get("active_channels") != list(range(1, 17)):
                    raise RuntimeError("Recorder did not enable all 16 microphones")
                stage.update(recording_folder=state["folder"], recorder_token=state["token"],
                             playback_launch_utc=utc(), capture_frames_at_launch=state["frames"])
                launched = time.monotonic()
                self.player = subprocess.Popen(play_command, stdout=plog, stderr=subprocess.STDOUT,
                                               stdin=subprocess.DEVNULL, start_new_session=True)
                stage.update(status="playing_and_recording", player_pid=self.player.pid)
                self.save()
                print(f"{label}: 16채널 녹음 확인, 재생 시작 ({duration:.1f}초). 저장: {state['folder']}", flush=True)
                last_report, last_frames, last_change = 0, state["frames"], launched
                while self.player.poll() is None:
                    now = time.monotonic()
                    state = self.recorder_progress()
                    if state.get("frames", 0) != last_frames:
                        last_frames, last_change = state.get("frames", 0), now
                    if self.recorder.poll() is not None or state.get("phase") != "recording":
                        raise RuntimeError("Recording stopped while playback was still running")
                    if now - last_change > 8:
                        raise RuntimeError("Recorded frame counter stalled")
                    elapsed = now - launched
                    if elapsed > duration + 20:
                        raise RuntimeError("Playback exceeded its expected duration")
                    if elapsed - last_report >= 30:
                        stage.update(playback_elapsed_seconds=elapsed, recorded_frames=last_frames,
                                     recorded_seconds=state.get("duration_seconds"), input_level=state.get("input_level"))
                        self.save()
                        print(f"{label}: 재생 {elapsed / 60:.1f}/{duration / 60:.1f}분, "
                              f"16ch 녹음 {state.get('duration_seconds', 0):.1f}초", flush=True)
                        last_report = elapsed
                    time.sleep(.2)
                stage["player_returncode"] = self.player.returncode
                if self.player.returncode != 0:
                    raise RuntimeError(f"Playback failed; see {directory / 'player.log'}")
                stage["playback_finished_utc"] = utc()
                time.sleep(2)  # Capture the final speaker's output latency and room decay.
            finally:
                try:
                    self.stop_player()
                finally:
                    stage["status"] = "finalizing"
                    self.save()
                    self.finish_recorder()
        if self.recorder.returncode != 0:
            raise RuntimeError(f"Recorder failed; see {directory / 'recorder.log'}")
        recording = Path(stage["recording_folder"])
        meta = read_json(recording / "metadata.json")
        # Preserve the exact log announced by our player, not another concurrent
        # user's log. These times are approximate relative to hardware capture.
        for line in (directory / "player.log").read_text().splitlines():
            if line.startswith("재생 로그: "):
                playback_log = Path(line.removeprefix("재생 로그: ")).resolve()
                if playback_log.parent != session:
                    raise ValueError("Unexpected player log path")
                shutil.copy2(playback_log, directory / "playback.jsonl")
                first = json.loads(playback_log.read_text().splitlines()[0])
                stage["playback_software_start_in_recording_seconds"] = (
                    datetime.fromisoformat(first["utc"]) - datetime.fromisoformat(meta["started_at"])
                ).total_seconds()
        assessment = quality_gate(meta, duration)
        if assessment["passed"]:
            assessment["speech_receipt"] = speech_alignment(recording / meta["files"]["raw"], files)
            if not assessment["speech_receipt"]["passed"]:
                assessment["passed"] = False
                assessment["failures"].append("Replayed speech not sufficiently correlated with all microphone inputs")
        if assessment["passed"]:
            assessment["turn_receipt"] = all_turn_receipt(recording / meta["files"]["raw"], stage_plan, files,
                                                         assessment["speech_receipt"]["coarse_lag_seconds"])
            if not assessment["turn_receipt"]["passed"]:
                assessment["passed"] = False
                failed = [r["output"] for r in assessment["turn_receipt"]["turns"] if not r["accepted"]]
                assessment["failures"].append(f"Missing/uncorrelated speech from output speakers: {failed}")
        atomic_json(directory / "validation.json", assessment)
        stage.update(status="passed" if assessment["passed"] else "failed", ended_at=utc(),
                     validation=str(directory / "validation.json"), recording_folder=str(recording),
                     recorded_seconds=meta.get("duration_seconds"), raw=str(recording / meta["files"]["raw"]))
        self.save()
        print(f"{label}: {'검증 통과' if assessment['passed'] else '검증 실패'} — {assessment['failures']}", flush=True)
        if not assessment["passed"]:
            raise RuntimeError(f"{label} validation failed: {assessment['failures']}")
        return assessment

    def restore_volumes(self):
        if self.original_volumes is None:
            return
        current = {s["port"]: s for s in c.discover_speakers()}
        errors = []
        for port, saved in self.original_volumes.items():
            if port not in current:
                errors.append(f"Unplugged USB speaker: {port}")
                continue
            name = current[port]["name"]
            for command in (["pactl", "set-sink-volume", name, *saved["volumes"]],
                            ["pactl", "set-sink-mute", name, "1" if saved["mute"] else "0"]):
                result = subprocess.run(command, capture_output=True, text=True, timeout=10)
                if result.returncode:
                    errors.append(result.stderr.strip())
        self.save(volume_restoration_errors=errors)

    def execute(self):
        try:
            plan, files = c.load_session(self.args.session)
            if plan["duration"] < 1200 or {e["output"] for e in plan["events"]} != set(range(1, 11)):
                raise ValueError("Main session must last at least 20 minutes and include all ten speakers")
            if self.args.rate * (math.ceil(plan["duration"]) + 30) * 64 >= 2 ** 32 - 4096:
                raise ValueError("Recording would exceed the single-WAV size limit")
            needed = (plan["duration"] + 150) * self.args.rate * 4 * 34 + 1024 ** 3
            if shutil.disk_usage(self.folder).free < needed:
                raise ValueError("Insufficient disk space for raw, 16 mono files and stereo previews")
            self.snapshot(plan)
            subprocess.run([sys.executable, str(self.folder / "code" / "export_ground_truth.py"),
                            str(self.folder)], check=True, timeout=120)
            self.save(ground_truth=str(self.folder / "ground_truth"))
            outputs = c.resolve_outputs(self.map, c.discover_speakers())
            self.original_volumes = {s["port"]: dict(mute=s["mute"], volumes=[str(v["value"]) for v in s["volume"].values()])
                                     for s in outputs.values()}
            self.save(original_speaker_volumes=self.original_volumes)
            for sink in outputs.values():
                subprocess.run(["pactl", "set-sink-volume", sink["name"], "100%"], check=True, timeout=10)
                subprocess.run(["pactl", "set-sink-mute", sink["name"], "0"], check=True, timeout=10)
            probe_folder = self.folder / "probe_session"
            _, probe_files = build_probe(plan, files, probe_folder)
            self.stage("test_60s", 60, probe_files, is_test=True, session=probe_folder)
            if not self.args.test_only:
                print("1분 테스트 통과. 5초 후 본 재생·녹음을 시작합니다.", flush=True)
                time.sleep(5)
                self.stage("main", plan["duration"], files)
                subprocess.run([sys.executable, str(self.folder / "code" / "export_ground_truth.py"),
                                str(self.folder)], check=True, timeout=300)
            self.save(status="complete", ended_at=utc())
            print(f"모든 재생·녹음 및 검증 완료: {self.folder}", flush=True)
            return 0
        except BaseException as exc:
            self.save(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "error", error=str(exc), ended_at=utc())
            raise
        finally:
            self.restore_volumes()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", type=Path, default=ROOT / "sessions" / "yeti_qa20_interactive")
    parser.add_argument("--map", type=Path, default=c.DEFAULT_MAP)
    parser.add_argument("--output", type=Path, default=ROOT / "recordings")
    parser.add_argument("--rate", type=int, choices=(16000, 48000), default=16000)
    parser.add_argument("--volume", type=c.bounded_float(1, 100), default=100)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    args.session = args.session.resolve()
    try:
        return Run(args).execute()
    except KeyboardInterrupt:
        print("중지 요청: 재생 종료 및 녹음 저장을 마쳤습니다.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, c.handle_termination)
    sys.exit(main())
