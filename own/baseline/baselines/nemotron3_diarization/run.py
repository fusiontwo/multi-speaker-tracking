"""NVIDIA release binary with the pinned official quantized model."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--preset", choices=["v3-streaming", "v3-offline"], default="v3-streaming"
    )
    parser.add_argument(
        "--binary", default=ROOT / ".runtime/nemo-speech/bin/nemo-speech"
    )
    parser.add_argument(
        "--weights",
        default=ROOT
        / "checkpoints/nemotron3_diarization/Nemotron-3-Diarization.q8_0.gguf",
    )
    args = parser.parse_args()
    os.execv(
        args.binary,
        [
            args.binary,
            "diarize",
            args.audio,
            "--model",
            args.weights,
            "--preset",
            args.preset,
            "--device",
            "cpu",
            "--format",
            "rttm",
            "-o",
            args.output,
        ],
    )
