"""Run the 8 kHz LS-EEND checkpoint and score prepared 16 kHz mono sessions."""

import argparse
from collections import defaultdict
import contextlib
import hashlib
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
from baselines.ls_eend.run import ROOT, SIMU_SHA256, UPSTREAM
from evaluation.metrics import diarization


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "checkpoints/ls_eend/simu_1-8spk.ckpt"
    )
    args = parser.parse_args()
    with args.weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SIMU_SHA256:
            parser.error("Expected the verified 1–8 speaker weights")
    sys.path.insert(0, str(UPSTREAM))
    from streaming_infer_dia import predict

    with (
        UPSTREAM / "conf/spk_onl_conformer_retention_enc_dec_nonautoreg_infer.yaml"
    ).open() as stream:
        config = hyperpyyaml.load_hyperpyyaml(stream)
    args.output.mkdir(parents=True, exist_ok=False)
    scores = {}
    with (
        TemporaryDirectory() as scratch,
        torch.serialization.safe_globals([defaultdict, float]),
    ):
        for wav in sorted(args.cohort.glob("*.wav")):
            audio, rate = sf.read(wav, dtype="float32")
            if rate != 16000 or audio.ndim != 1:
                raise ValueError(f"Expected 16 kHz mono input for downsampling: {wav}")
            target = Path(scratch) / wav.name
            sf.write(target, resample_poly(audio, 1, 2), 8000, subtype="PCM_16")
            rttm = args.output / (wav.stem + ".rttm")
            begin = time.perf_counter()
            with (
                (Path(scratch) / "inference.log").open("w") as log,
                contextlib.redirect_stdout(log),
            ):
                predict(
                    str(target),
                    config,
                    str(args.weights),
                    gpus=0,
                    output_rttm=str(rttm),
                    compare_with_batch=False,
                )
            elapsed = time.perf_counter() - begin
            hyp = []
            for row in rttm.read_text().splitlines():
                _, _, _, onset, length, _, _, speaker, *_ = row.split()
                hyp.append(
                    dict(
                        start=float(onset),
                        end=float(onset) + float(length),
                        speaker=speaker,
                    )
                )
            ref = json.loads(wav.with_suffix(".json").read_text())
            scores[wav.stem] = diarization(ref["reference"], hyp, ref["uem"]) | dict(
                seconds=elapsed,
                rtf=elapsed / ref["duration"],
                input_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                duration=ref["duration"],
            )
            target.unlink()
    (args.output / "scores.json").write_text(
        json.dumps(
            dict(
                rows=scores,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
