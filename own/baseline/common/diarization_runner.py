"""Run a loaded official diarizer and retain its input and output identities."""

import argparse
import fcntl
import json
import resource
import tempfile
import time
from pathlib import Path

import soundfile as sf
import torch

from common.file_hash import sha256_file


def run(load, configure=None, *, require_mono_16k=True):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("audio", type=Path, nargs="+")
    p.add_argument("--embedding", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument(
        "--write-rttm", action="store_true", help="Also write standard RTTM per input"
    )
    if configure:
        configure(p)
    a = p.parse_args()
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    predict = load(a)
    load_seconds = time.perf_counter() - start
    for path in a.audio:
        dest = a.output / (path.stem + ".json")
        if dest.exists():
            raise FileExistsError(dest)
        info = sf.info(path)
        if require_mono_16k and (info.samplerate != 16000 or info.channels != 1):
            raise ValueError(f"Expected 16 kHz mono: {path}")
        if a.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            segments = predict(path)
        if a.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        row = dict(
            audio=path.name,
            audio_sha256=sha256_file(path),
            input_seconds=info.duration,
            load_seconds=load_seconds,
            inference_seconds=elapsed,
            rtf=elapsed / info.duration,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()
            if a.device == "cuda"
            else None,
            segments=segments,
        )
        if hasattr(a, "inference_settings"):
            row["inference_settings"] = a.inference_settings
        with tempfile.TemporaryDirectory(dir=a.output) as stage:
            staged = Path(stage) / dest.name
            staged.write_text(json.dumps(row))
            rttm = dest.with_suffix(".rttm")
            if a.write_rttm:
                with staged.with_suffix(".rttm").open("w") as out:
                    for item in segments:
                        out.write(
                            f"SPEAKER {path.stem} 1 {item['start']:.9f} "
                            f"{item['end'] - item['start']:.9f} <NA> <NA> "
                            f"{item['speaker']} <NA> <NA>\n"
                        )
            with (a.output / ".publish.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if dest.exists():
                    raise FileExistsError(dest)
                if a.write_rttm:
                    staged.with_suffix(".rttm").replace(rttm)
                elif rttm.exists():
                    raise FileExistsError(
                        f"Orphan RTTM; retry with --write-rttm: {rttm}"
                    )
                staged.replace(dest)
        print(path.stem, len(segments), round(elapsed, 3), flush=True)


def annotation_segments(annotation):
    return [
        dict(start=turn.start, end=turn.end, speaker=str(speaker))
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
