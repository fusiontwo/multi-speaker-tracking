"""Run the author's LS-EEND streaming script on a mono 8 kHz file."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import runpy
import sys
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "vendor/ls_eend/LS-EEND"
SIMU_SHA256 = "9cbaceeae89c0fcca6bf7e38d47f33a0bb5fd6690081bacb72a24345594c9448"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--weights", type=Path, default=ROOT / "checkpoints/ls_eend/simu_1-8spk.ckpt"
    )
    p.add_argument("--compare-batch", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("Output RTTM already exists")
    info = sf.info(a.audio)
    if info.samplerate != 8000 or info.channels != 1:
        p.error("Expected mono 8 kHz")
    if hashlib.file_digest(a.weights.open("rb"), "sha256").hexdigest() != SIMU_SHA256:
        p.error("Expected the verified simulated 1–8 speaker checkpoint")
    entry = UPSTREAM / "streaming_infer_dia.py"
    sys.path.insert(0, str(UPSTREAM))
    sys.argv = [
        str(entry),
        "--configs",
        str(
            UPSTREAM / "conf/spk_onl_conformer_retention_enc_dec_nonautoreg_infer.yaml"
        ),
        "--test_from_file",
        str(a.weights),
        "--wav_path",
        str(a.audio),
        "--output_rttm",
        str(a.output),
    ]
    if not a.compare_batch:
        sys.argv.append("--no_compare")
    with torch.serialization.safe_globals([defaultdict, float]):
        runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
