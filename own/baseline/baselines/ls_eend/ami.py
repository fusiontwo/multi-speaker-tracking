"""Replay LS-EEND's AMI domain checkpoint on the released headset mixtures."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
import time

import hyperpyyaml
from scipy.signal import resample_poly
import soundfile as sf
import torch

from baselines.ls_eend.run import ROOT, UPSTREAM

AMI_SHA256 = "5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "checkpoints/ls_eend/ami.ckpt"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    with args.weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != AMI_SHA256:
            parser.error("Expected the released AMI checkpoint")
    sys.path.insert(0, str(UPSTREAM))
    import streaming_infer_dia as upstream

    with (
        UPSTREAM / "conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml"
    ).open() as f:
        config = hyperpyyaml.load_hyperpyyaml(f)
    # The paper disables the 11-frame median filter used in the simulation demo.
    upstream.make_rttm = partial(upstream.make_rttm, median=1)
    audio, sr = sf.read(args.input, dtype="float32")
    if sr != 16000 or audio.ndim != 1:
        parser.error("Expected a 16 kHz mono Mix-Headset recording")
    with (
        TemporaryDirectory() as scratch,
        torch.serialization.safe_globals([defaultdict, float]),
    ):
        wav = Path(scratch) / (args.input.stem + ".wav")
        sf.write(wav, resample_poly(audio, 1, 2), 8000, subtype="PCM_16")
        start = time.perf_counter()
        log = io.StringIO()
        rttm = Path(scratch) / "prediction.rttm"
        with redirect_stdout(log):
            upstream.predict(
                str(wav),
                config,
                str(args.weights),
                gpus=0,
                output_rttm=str(rttm),
                compare_with_batch=False,
            )
        if "[WARN]" in log.getvalue():
            raise ValueError(log.getvalue()[:2200])
        elapsed = time.perf_counter() - start
        segments = []
        for line in rttm.read_text().splitlines():
            _, _, _, a, b, _, _, speaker, *_ = line.split()
            segments.append(
                dict(start=float(a), end=float(a) + float(b), speaker=speaker)
            )
        row = dict(
            input_seconds=len(audio) / sr,
            inference_seconds=elapsed,
            rtf=elapsed / (len(audio) / sr),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            segments=segments,
            weights_sha256=AMI_SHA256,
            wav_8k_sha256=hashlib.file_digest(wav.open("rb"), "sha256").hexdigest(),
            median_frames=1,
            threshold=0.5,
        )
    with args.output.open("x") as f:
        json.dump(row, f)


if __name__ == "__main__":
    main()
