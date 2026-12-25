"""Run from the activated Conda environment with python main.py."""

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import gc
import sys
import time
import traceback
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime

import numpy as np
import torch
from transformers import AutoProcessor

from decoder.asr import StreamingASR
from decoder.speaker import AcousticDecoder, SpatialDecoder, Transcript
from preprocess import wolf
from preprocess.features import frontend
from preprocess.input_data import (
    DATASETS,
    DEFAULT_MEETINGS,
    HISTORY,
    SR,
    STEP,
    Chunk,
    duration,
    geometry,
    prepare_audio,
    stream,
)
from tools.csv_log import TurnLogs
from tools.evaluate import report
from tools.experiment import Capture
from tools.paths import ASR_DIR, DATA_DIR, DIARIZATION_DIR, ROOT
from tools.trace_io import Trace

BRANCHES = ("spatial", "acoustic", "context")
START = 0.0
LIMIT_SECONDS = None  # e.g. 120 for a short check
REALTIME = os.getenv("ARRAY8_UNPACED") != "1"  # False only removes the wall-clock wait
PRINT_EVERY = 25
REF_MIC = 1
TRACE_EVERY = 0
DEVICE = "cuda"  # GPU required. Never silently fall back to CPU.


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA GPU를 사용할 수 없습니다. torch={torch.__version__}, torch CUDA={torch.version.cuda}. "
            "ami-stream 환경의 CUDA용 PyTorch 및 nvidia-smi를 확인하세요. CPU로 전환하지 않습니다."
        )
    print(
        f"CUDA {torch.cuda.current_device()} | {torch.cuda.get_device_name()} | torch {torch.__version__}",
        flush=True,
    )


def verify_device(name, *tensors):
    expected = torch.empty(0, device=DEVICE).device
    if not tensors or any(t.device != expected for t in tensors):
        raise RuntimeError(
            f"{name} device mismatch: {[str(t.device) for t in tensors]} vs {DEVICE}"
        )
    print(f"{name}: {tensors[0].device}", flush=True)


def build(xyz):
    models = {}
    if "spatial" in BRANCHES:
        from encoder.spatial_encoder import SpatialEncoder

        models["spatial"] = SpatialEncoder(xyz, DEVICE), SpatialDecoder
    if "acoustic" in BRANCHES:
        from encoder.acoustic_encoder import AcousticEncoder

        models["acoustic"] = AcousticEncoder(DEVICE), AcousticDecoder
    if "context" in BRANCHES:
        from encoder.context_encoder import ContextEncoder

        models["context"] = ContextEncoder(DEVICE), None
    if set(models) != set(BRANCHES) or not models:
        raise ValueError("Unknown branch")
    return models


def prepare(xyz):
    channels = len(xyz)
    from tools.prepare_weights import ensure_weights

    use_dia = any(k in BRANCHES for k in ("acoustic", "context"))
    ensure_weights(use_dia)
    torch.set_num_threads(1)
    fe = AutoProcessor.from_pretrained(ASR_DIR, local_files_only=True).feature_extractor
    dia = (
        AutoProcessor.from_pretrained(
            DIARIZATION_DIR, local_files_only=True
        ).feature_extractor
        if use_dia
        else fe
    )
    if (
        not torch.equal(fe.mel_filters, dia.mel_filters)
        or fe.preemphasis != dia.preemphasis
    ):
        raise ValueError("Frontends differ")
    fe.mel_filters = fe.mel_filters.float().to(DEVICE)
    fe.analysis_window = torch.hann_window(fe.win_length, periodic=False, device=DEVICE)
    models, asr = build(xyz), StreamingASR(DEVICE)
    silent = torch.zeros((channels, STEP), device=DEVICE)
    dummy = Chunk(
        0, 0.0, silent.short(), silent, torch.zeros((channels, HISTORY), device=DEVICE)
    )
    for warmup in range(2):
        trace = Trace(active=(warmup == 0))
        feat = frontend(dummy, 0, fe, trace).to(DEVICE)
        for name, (enc, _) in models.items():
            enc.step(dummy if name == "spatial" else feat, trace)
        asr.step(feat, trace)
    asr.reset()
    for name, (enc, _) in models.items():
        if name != "spatial":
            enc.reset()
    gc.collect()
    return models, asr, fe


def active_ids(scores):
    return (
        ",".join(
            f"S{i + 1}" for i in (scores >= 0.5).any(0).nonzero().flatten().tolist()
        )
        or "–"
    )


@torch.inference_mode()
def run(dataset, meeting, *, prepared=None, target=None):
    path, xyz = prepared or (prepare_audio(meeting), geometry(meeting))
    channels = len(xyz)
    if not 1 <= REF_MIC <= channels or START < 0:
        raise ValueError("Check reference mic and offset")
    rttm = (
        target if prepared is not None and target is not None else DATA_DIR / dataset
    ) / f"{meeting}.rttm"
    if not rttm.is_file():
        print(f"{meeting}: no RTTM at {rttm}. Skipping supervised scoring.")
        rttm = None
    count = (duration(path, channels) - round(START * SR)) // STEP
    if LIMIT_SECONDS is not None:
        count = min(count, round(LIMIT_SECONDS * SR) // STEP)
    if count < 1:
        raise ValueError("No complete 240 ms chunks")
    directions = wolf.seat_directions(meeting) if dataset == "wolf" else None
    print(f"Dataset: {dataset} | Input: {path}", flush=True)
    if dataset == "wolf":
        print(
            "WOLF array1–8 | approximate circular geometry, radius 0.10 m", flush=True
        )
    if directions is not None:
        angles = np.degrees(np.arctan2(directions[:, 1], directions[:, 0])) % 360
        print(
            f"Spatial VAD | {len(angles)} seat beams | diagram to array rotation 180 deg | "
            + " ".join(f"{s}={a:.1f}°" for s, a in zip("ABCDEFGHIJ", angles)),
            flush=True,
        )
    print(
        f"{meeting} | Nemotron {DEVICE} | {channels} mics | {count} chunks ({count * 0.24:.2f} s) | "
        f"{'paced' if REALTIME else 'unpaced'}",
        flush=True,
    )
    print("Verifying Nemotron weights and warming up models...", flush=True)
    models, asr, extractor = prepare(xyz)
    decoders = {
        name: (cls(xyz, DEVICE, directions) if name == "spatial" else cls())
        for name, (_, cls) in models.items()
        if cls is not None
    }
    if "spatial" in models:
        spatial = decoders["spatial"]
        vad = spatial.vad
        for _ in range(3):
            speech = vad.step(
                torch.zeros((len(vad.prev), STEP), device=DEVICE), Trace()
            )
        verify_device("PhaseCoder", *models["spatial"][0].buffers())
        verify_device(
            "Silero VAD", speech, vad.state, *vad.net.parameters(), *vad.net.buffers()
        )
        vad.reset()
        verify_device("Beamforming", spatial.bank.index)
    for name, (enc, _) in models.items():
        if name != "spatial":
            verify_device(name, *enc.model.parameters())
    verify_device("ASR", *asr.model.parameters())
    verify_device("Mel frontend", extractor.mel_filters, extractor.analysis_window)
    transcripts = {key: Transcript() for key in models}
    activities, times = defaultdict(list), defaultdict(list)
    chunks = stream(path, START, count, DEVICE, channels)
    print(
        "240 ms input | no future chunks | Active slots → word ID | ASR Δ = latest pieces",
        flush=True,
    )
    logs = TurnLogs(models, target or ROOT / "logs" / "three_models" / meeting)
    capture = Capture(logs.directory, dataset, path, xyz, count, START, REALTIME)
    if "context" in models:
        config = models["context"][0].stream_config()
        capture.meta["streaming_config"] = config
        print("Context Model (Nemotron)", config, flush=True)
    print("Spatial Model (PhaseCoder) | Acoustic Model (Nemotron)")
    print(f"CSV output: {logs.directory}", flush=True)
    try:
        ready = time.perf_counter()
        for i in range(count):
            if REALTIME:
                ready += STEP / SR
                time.sleep(max(0, ready - time.perf_counter()))
            else:
                ready = time.perf_counter()
            begin = time.perf_counter()
            x = next(chunks)
            trace = Trace(i == 0 or (TRACE_EVERY > 0 and i % TRACE_EVERY == 0))
            trace("pcm.to_float", x.pcm, x.x)
            feat = frontend(x, REF_MIC - 1, extractor, trace).to(DEVICE)
            torch.cuda.synchronize()
            times["frontend"].append(1000 * (time.perf_counter() - begin))
            scores = {}
            for name, (encoder, _) in models.items():
                t = time.perf_counter()
                encoded = encoder.step(x if name == "spatial" else feat, trace)
                capture.add(name, encoded)
                if name == "context":
                    scores[name] = encoded[1]
                    if scores[name].shape != (24, 8):
                        raise ValueError(
                            "Expected 24 frames and eight speaker probabilities"
                        )
                elif name == "spatial":
                    scores[name] = decoders[name].step(encoded, x, trace)
                else:
                    scores[name] = decoders[name].step(encoded, trace)
                activities[name].append(scores[name] >= 0.5)
                torch.cuda.synchronize()
                times[name].append(1000 * (time.perf_counter() - t))
            t = time.perf_counter()
            pieces = asr.step(feat, trace, last=i == count - 1)
            torch.cuda.synchronize()
            times["asr"].append(1000 * (time.perf_counter() - t))
            print_now = (i + 1) % PRINT_EVERY == 0 or i == count - 1 or i == 0
            ids = []
            for name, transcript in transcripts.items():
                labels = transcript.update(scores[name], pieces, x.start, trace)
                logs.update(name, transcript.words)
                tag = ",".join(labels) or "–"
                if print_now:
                    ids.append(f"{name} {active_ids(scores[name])} → {tag}")
            if trace.lines:
                print(
                    "\n  Layer                           IN                                     OUT"
                )
                print("\n".join(trace.lines))
            if i == 0:
                verify_device("Speaker ID clustering", *scores.values())
            if print_now:
                partial = (
                    "".join(token for _, token in pieces).replace("▁", " ").strip()
                )
                print(
                    f"{i + 1:03} {x.start:7.2f}–{x.end:7.2f}  {'   '.join(ids)}   ASR Δ {partial or '…'}",
                    flush=True,
                )
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            times["compute"].append(1000 * (now - begin))
            times["lag"].append(1000 * (now - ready))
            if (i + 1) % 250 == 0:
                for name, transcript in transcripts.items():
                    counts = Counter(
                        s for t, s, w in transcript.words if w and t >= x.end - 60
                    )
                    unk = counts.pop("UNK", 0)
                    print(
                        f"     {name}: last 60s IDs {dict(counts)} UNK={unk}",
                        flush=True,
                    )
                    if i >= 499 and len(counts) <= 1:
                        print(
                            f"     CHECK {name}: <=1 word ID in last minute. Check speech content, VAD and ID tracking.",
                            flush=True,
                        )
                print(
                    f"     compute {times['compute'][-1]:.0f} ms    release-to-output {times['lag'][-1]:.0f} ms",
                    flush=True,
                )
    finally:
        logs.close(transcripts)
        chunks.close()
        print(f"Saved CSVs: {logs.directory}", flush=True)
    # Only the post-stream metrics use NumPy.
    for name, rows in activities.items():
        activities[name] = [torch.cat(rows).cpu().numpy()]
    capture.save(transcripts, activities, rttm)
    np.savez_compressed(logs.directory / "times.npz", **times)
    report(meeting, START, transcripts, activities, times, rttm=rttm)
    if not REALTIME:
        print(
            f"UNPACED | RTF {np.mean(times['compute']) / 240:.3f} | "
            f"compute p95 {np.percentile(times['compute'], 95):.1f} ms | no deadline verdict"
        )
        return
    late = sum(ms > 240 for ms in times["lag"])
    print(
        f"RTF {np.mean(times['compute']) / 240:.3f}   compute p95 {np.percentile(times['compute'], 95):.1f} ms   "
        f"max release-to-output {max(times['lag']):.1f} ms   deadlines missed {late}/{count}"
    )
    print(
        "REAL-TIME FAIL · accuracy diagnostics only"
        if late
        else "REAL-TIME PASS · measured replay only"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Stream one microphone array on CUDA (7 or 8 channels)."
    )
    parser.add_argument(
        "--data",
        type=str.lower,
        default="mtsd",
        choices=(*DATASETS, "multi-talker-sd"),
        help="Default: mtsd (both meetings). WOLF defaults to wolf_4.",
    )
    parser.add_argument(
        "--meeting", help="One recording from the selected dataset, e.g. wolf_1"
    )
    args = parser.parse_args(argv)
    dataset = "mtsd" if args.data == "multi-talker-sd" else args.data
    if args.meeting is None:
        return dataset, DEFAULT_MEETINGS[dataset]
    if args.meeting not in DATASETS[dataset]:
        parser.error(
            f"--meeting for {dataset} must be one of: {', '.join(DATASETS[dataset])}"
        )
    return dataset, (args.meeting,)


class Tee:
    """Mirror console output to the current run's line-buffered log."""

    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.log.write(text)
        return self.console.write(text)

    def flush(self):
        self.log.flush()
        self.console.flush()


def main():
    dataset, meetings = parse_args()
    directory = ROOT / "logs" / "three_models"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"{dataset}_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with path.open("x", encoding="utf-8", buffering=1) as log:
        with (
            redirect_stdout(Tee(sys.stdout, log)),
            redirect_stderr(Tee(sys.stderr, log)),
        ):
            print(f"Run log: {path}", flush=True)
            try:
                require_cuda()
                for meeting in meetings:
                    run(dataset, meeting)
                    gc.collect()
                    torch.cuda.empty_cache()
            except (Exception, KeyboardInterrupt):
                traceback.print_exc(file=log)
                raise


if __name__ == "__main__":
    main()
