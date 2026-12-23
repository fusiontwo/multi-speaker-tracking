"""Run from the activated Conda environment with python main.py."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gc
import time
from collections import defaultdict
from itertools import groupby
import numpy as np
import torch
from transformers import AutoProcessor

from decoder.asr import StreamingASR
from decoder.speaker import SpatialDecoder, AcousticDecoder, ContextDecoder, Transcript
from preprocess.features import frontend
from preprocess.input_data import (
    Chunk,
    SR,
    STEP,
    MICS,
    HISTORY,
    CLIPS,
    stream,
    geometry,
)
from preprocess.splits import split_of, partitions
from tools.evaluate import report
from tools.paths import ASR_DIR, DIARIZATION_DIR, DATA_DIR
from tools.trace_io import Trace

# Run settings. No command-line flags.
BRANCHES = ("spatial", "acoustic", "context")
SPLIT = "dev"
MEETING = "ES2011a"
SAMPLE = True
START = 72.0
CHUNKS = 100
REF_MIC = 1
TRACE_EVERY = 0  # 0 prints the first chunk in full, 1 prints every chunk
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build():
    models = {}
    if "spatial" in BRANCHES:
        from encoder.spatial_encoder import SpatialEncoder

        models["spatial"] = SpatialEncoder(geometry()), SpatialDecoder
    if "acoustic" in BRANCHES:
        from encoder.acoustic_encoder import AcousticEncoder

        models["acoustic"] = AcousticEncoder(DEVICE), AcousticDecoder
    if "context" in BRANCHES:
        from encoder.context_encoder import ContextEncoder

        models["context"] = ContextEncoder(DEVICE), ContextDecoder
    if set(models) != set(BRANCHES) or not models:
        raise ValueError("Unknown branch")
    return models


def prepare():
    from tools.prepare_weights import ensure_weights

    use_dia = any(k in BRANCHES for k in ("acoustic", "context"))
    ensure_weights(use_dia)
    torch.set_num_threads(2)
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
    models, asr = build(), StreamingASR(DEVICE)
    silent = np.zeros((MICS, STEP), np.float32)
    dummy = Chunk(
        0, 0.0, silent.astype(np.int16), silent, np.zeros((MICS, HISTORY), np.float32)
    )
    for _ in range(2):
        trace = Trace()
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
        ",".join(f"S{i + 1}" for i in np.flatnonzero((scores >= 0.5).any(axis=0)))
        or "–"
    )


@torch.inference_mode()
def main():
    if split_of(MEETING) != SPLIT or not 1 <= REF_MIC <= MICS or CHUNKS <= 0:
        raise ValueError("Check split, microphone and chunk count")
    if SAMPLE and MEETING not in CLIPS:
        raise ValueError("Download this meeting and set SAMPLE=False")
    counts = "  ".join(f"{k} {len(v)}" for k, v in partitions().items())
    print(f"AMI Array1   {counts}   {DEVICE}   {MEETING} / {SPLIT}", flush=True)
    models, asr, extractor = prepare()
    decoders = {key: cls() for key, (_, cls) in models.items()}
    transcripts = {key: Transcript() for key in models}
    activities, times = defaultdict(list), defaultdict(list)
    chunks = stream(None if SAMPLE else DATA_DIR, MEETING, START, CHUNKS)
    print(
        "240 ms input   no future chunks   layer samples show up to three values",
        flush=True,
    )
    print("  Active slots → word ID     ASR Δ = newly emitted wordpieces", flush=True)
    ready = time.perf_counter()
    for i in range(CHUNKS):
        ready += STEP / SR
        time.sleep(max(0, ready - time.perf_counter()))
        begin = time.perf_counter()
        x = next(chunks)
        trace = Trace(i == 0 or (TRACE_EVERY > 0 and i % TRACE_EVERY == 0))
        trace("pcm.to_float", x.pcm, x.x)
        feat = frontend(x, REF_MIC - 1, extractor, trace).to(DEVICE)
        scores = {}
        for name, (encoder, _) in models.items():
            t = time.perf_counter()
            if name == "spatial":
                scores[name] = decoders[name].step(encoder.step(x, trace), x, trace)
            else:
                scores[name] = decoders[name].step(encoder.step(feat, trace), trace)
            activities[name].append(scores[name] >= 0.5)
            times[name].append(1000 * (time.perf_counter() - t))
        t = time.perf_counter()
        pieces = asr.step(feat, trace, last=i == CHUNKS - 1)
        times["asr"].append(1000 * (time.perf_counter() - t))
        ids = []
        for name, transcript in transcripts.items():
            labels = transcript.update(scores[name], pieces, x.start, trace)
            tag = ",".join(labels) or "–"
            ids.append(f"{name} {active_ids(scores[name])} → {tag}")
        if trace.lines:
            print(
                "\n  Layer                           IN                                     OUT"
            )
            print("\n".join(trace.lines))
        partial = "".join(token for _, token in pieces).replace("▁", " ").strip()
        print(
            f"{i + 1:03} {x.start:7.2f}–{x.end:7.2f}  {'   '.join(ids)}   ASR Δ {partial or '…'}",
            flush=True,
        )
        now = time.perf_counter()
        times["compute"].append(1000 * (now - begin))
        times["lag"].append(1000 * (now - ready))
        if (i + 1) % 10 == 0:
            print(
                f"     compute {times['compute'][-1]:.0f} ms    release-to-output {times['lag'][-1]:.0f} ms",
                flush=True,
            )
    for name, transcript in transcripts.items():
        print(f"\n── {name.upper()}    first token emission / ID / transcript")
        for who, group in groupby(transcript.words, key=lambda word: word[1]):
            words = list(group)
            print(f"  {words[0][0]:7.2f} s   {who:4}  {' '.join(w[2] for w in words)}")
    report(SPLIT, MEETING, START, transcripts, activities, times)
    late = sum(ms > 240 for ms in times["lag"])
    print(
        f"RTF {np.mean(times['compute']) / 240:.3f}   compute p95 {np.percentile(times['compute'], 95):.1f} ms   "
        f"max release-to-output {max(times['lag']):.1f} ms   deadlines missed {late}/{CHUNKS}"
    )
    print(
        "REAL-TIME FAIL · accuracy diagnostics only"
        if late
        else "REAL-TIME PASS · measured replay only"
    )


if __name__ == "__main__":
    main()
