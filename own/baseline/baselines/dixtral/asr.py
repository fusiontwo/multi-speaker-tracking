"""Run the separate BUT-FIT/Dixtral ASR checkpoint with estimated speaker masks."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import resource
import time
import soundfile as sf
import torch
from baselines.dixtral.run import demo, UPSTREAM
from lhotse import CutSet, MonoCut, Recording, SupervisionSegment

sys.path.insert(0, str(UPSTREAM / "utils"))
from chunk_longform_cutset import split_cuts_near_silence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "audio", "estimated_activity", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--target-batch", type=int, default=1)
    args = parser.parse_args()
    data, sr = sf.read(args.audio, dtype="float32")
    mask = json.loads(args.estimated_activity.read_text())
    if args.output.exists() or data.ndim != 1 or sr != 16000 or args.target_batch < 1:
        raise ValueError(
            "Expected mono 16 kHz, a positive target batch and a fresh output"
        )
    sha = hashlib.sha256(args.audio.read_bytes()).hexdigest()
    if sha != mask["audio_sha256"]:
        raise ValueError("Estimated activity belongs to another waveform")
    gold_free = mask["segments"]
    recording = Recording.from_file(args.audio)
    sups = [
        SupervisionSegment(
            id=str(i),
            recording_id=recording.id,
            start=r["start"],
            duration=r["end"] - r["start"],
            speaker=r["speaker"],
        )
        for i, r in enumerate(gold_free)
    ]
    cut = MonoCut(
        id=recording.id,
        start=0,
        duration=len(data) / sr,
        channel=0,
        recording=recording,
        supervisions=sups,
    )
    _, bounds = split_cuts_near_silence(CutSet.from_cuts([cut]), target_duration=300)
    demo.DIXTRAL_MODEL = str(args.weights.resolve())
    demo.TRANSCRIBE_BATCH_SIZE = args.target_batch
    proc = demo.DixtralDemoProcessor.__new__(demo.DixtralDemoProcessor)
    proc.device = torch.device(args.device)
    proc._load_model()
    proc.model.to(proc.device)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    streams = defaultdict(list)
    for lo, hi, _ in bounds[recording.id]:
        segs = [
            dict(
                speaker=r["speaker"],
                start=max(lo, r["start"]) - lo,
                end=min(hi, r["end"]) - lo,
            )
            for r in gold_free
            if r["end"] > lo and r["start"] < hi
        ]
        speakers = demo.speakers_by_arrival(segs)
        if speakers:
            texts = proc.transcribe_speakers(
                data[round(lo * sr) : round(hi * sr)], segs, speakers
            )
            for speaker, text in zip(speakers, texts, strict=True):
                streams[speaker].append(text)
    result = dict(
        audio_sha256=sha,
        audio_seconds=len(data) / sr,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        activity_sha256=hashlib.sha256(
            args.estimated_activity.read_bytes()
        ).hexdigest(),
        conditioning="estimated masks and estimated pause boundaries",
        model="BUT-FIT/Dixtral",
        windows=bounds[recording.id],
        target_batch=args.target_batch,
        streams={s: " ".join(t) for s, t in streams.items()},
        seconds=time.perf_counter() - start,
        cuda_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
    )
    with args.output.open("x") as dest:
        json.dump(result, dest, indent=1)


if __name__ == "__main__":
    main()
