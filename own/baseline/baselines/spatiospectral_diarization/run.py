"""Run the released TDOA-only or combined TDOA and d-vector diarization pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
REPOS = (
    "spatiospectral_diarization",
    "speaker_reassignment",
    "libriwasn",
    "paderwasn",
    "pb_bss",
)
WEIGHT_SHA = "3e1a7d7aad80171a1e30cfa7b6f2ede1cf66880da511c8d14581e709cd69edb9"


def load(spatial_only):
    for repo in REPOS:
        sys.path.insert(0, str(ROOT / "vendor" / repo))
    # The released module constructs its default embedding extractor at import time.
    checkpoint = (
        ROOT
        / "vendor/speaker_reassignment/speaker_reassignment/yellow_inherent_elephant_ckpt_500000.pth"
    )
    if (
        not checkpoint.exists()
        or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != WEIGHT_SHA
    ):
        raise ValueError(
            "Expected the pinned speaker_reassignment checkpoint at its package default path"
        )
    from spatiospectral_diarization.spatio_spectral_pipeline import (
        SpatioSpectralDiarization,
    )

    return SpatioSpectralDiarization(only_spatial_dia=spatial_only)


def audio(paths, seconds):
    waves = []
    for f in paths:
        wave, rate = sf.read(
            f,
            frames=round(16000 * seconds) if seconds else -1,
            always_2d=True,
            dtype="float32",
        )
        if rate != 16000 or (len(paths) > 1 and wave.shape[1] != 1):
            raise ValueError(f)
        waves.append(wave)
    full = np.concatenate(waves, axis=1).T.copy()
    if full.shape[0] < 2:
        raise ValueError("Synchronized multichannel audio is required")
    return full


def predict(model, wave):
    start = time.perf_counter()
    result = model(wave)
    elapsed = time.perf_counter() - start
    est = result["diarization_estimate"]
    if isinstance(est, tuple):
        raise ValueError("Unexpected upstream diarization output")
    seg = [
        dict(start=a / 16000, end=b / 16000, speaker=str(s))
        for s, act in est.items()
        for a, b in act.normalized_intervals
    ]
    return dict(
        segments=seg,
        inference_seconds=elapsed,
        input_seconds=wave.shape[1] / 16000,
        channels=wave.shape[0],
        estimated_count=int(result["num_spk"]),
        input_pcm_f32_sha256=hashlib.sha256(wave.tobytes()).hexdigest(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_cuda_allocated_bytes=None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("audio", nargs="+", type=Path)
    p.add_argument("--seconds", type=float)
    p.add_argument("--spatial-only", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("Output already exists")
    result = predict(load(a.spatial_only), audio(a.audio, a.seconds))
    a.output.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
