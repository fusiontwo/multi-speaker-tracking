"""Run the author's Dixtral-QA demo with explicit externally supplied activity."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import soundfile as sf
import torch

UPSTREAM = Path(__file__).resolve().parents[2] / "vendor/dixtral"
sys.path[:0] = [str(UPSTREAM / "demo"), str(UPSTREAM)]
import pipeline as demo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("audio", type=Path)
    p.add_argument("activity", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--speaker")
    p.add_argument("--question", default="What did this speaker say?")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    if a.output.exists():
        p.error("Output already exists")
    audio, rate = sf.read(a.audio, dtype="float32")
    segments = json.loads(a.activity.read_text())
    if rate != 16000 or audio.ndim != 1 or not segments:
        p.error("Expected mono 16 kHz and nonempty external activity")
    targets = demo.speakers_by_arrival(segments)
    speaker = a.speaker or targets[0]
    if speaker not in targets:
        p.error("Target missing in activity data")
    processor = demo.DixtralDemoProcessor.__new__(demo.DixtralDemoProcessor)
    processor.device = torch.device(a.device)
    demo.DIXTRAL_MODEL = str(a.weights.resolve())
    start = time.perf_counter()
    processor._load_model()
    processor.model.to(processor.device)
    if a.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    load = time.perf_counter() - start
    start = time.perf_counter()
    with torch.inference_mode():
        transcript = processor.transcribe_speakers(audio, segments, [speaker])[0]
        answer = processor.query_speaker(audio, segments, speaker, a.question)
    if a.device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    a.output.write_text(
        json.dumps(
            dict(
                audio_sha256=hashlib.sha256(a.audio.read_bytes()).hexdigest(),
                activity_sha256=hashlib.sha256(a.activity.read_bytes()).hexdigest(),
                active_speakers=targets,
                speaker=speaker,
                transcript=transcript,
                question=a.question,
                answer=answer,
                load_seconds=load,
                seconds=seconds,
                rtf=seconds / (len(audio) / rate),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cuda_bytes=torch.cuda.max_memory_allocated()
                if a.device == "cuda"
                else None,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
