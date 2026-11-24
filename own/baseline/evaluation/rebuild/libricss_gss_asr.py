"""Run the author's seven-channel downstream ESPnet recognizer on one GSS receipt."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from baselines.spatiospectral_diarization.run import ROOT, REPOS
from evaluation.io import digest


def recognize_segment(recognizer, path):
    """Use the released pause splitter when its energy estimate is defined."""
    try:
        return recognizer.apply_asr(path), None
    except ValueError:
        import numpy as np
        import paderbox as pb

        waveform = pb.io.load_audio(path)
        active = int(np.count_nonzero(np.abs(waveform) > 1e-3))
        # Both an empty reduction and an invalid frame shape occur upstream if
        # no complete energy frame remains after the splitter's amplitude filter.
        if waveform.ndim != 1 or len(waveform) <= 192000 or active >= 1024:
            raise
        text = recognizer.speech2text(waveform)[0][0]
        return text, {
            "file": path.name,
            "samples": len(waveform),
            "samples_above_upstream_threshold": active,
            "handling": "native ESPnet on the full segment without the undefined pause split",
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "gss", "manifest", "cache", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--libriwasn-recording", type=Path,
                   help="Original LibriWASN device folder. The publisher uses the matching LibriCSS meeting transcription.")
    a = p.parse_args()
    for key in REPOS:
        sys.path.insert(0, str(ROOT / "vendor" / key))
    import fcntl
    import torch
    from libriwasn.asr.espnet_wrapper import ESPnetASR, ModelDownloader
    from meeteval.wer.wer.cp import cp_word_error_rate

    with a.archive.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "md5").hexdigest()
            != "487b0d688daf27ab8d0be5b715c108de"
        ):
            raise ValueError("Expected the publisher's Zenodo 3966501 archive")
    gss = json.loads((a.gss / "receipt.json").read_text())
    meeting = next(
        r
        for r in map(json.loads, a.manifest.open())
        if r["dataset"] == "libricss" and r["session"] == gss["session"]
    )
    wav = Path(meeting["recordings"][0]["audio_paths"][0])
    if a.libriwasn_recording is None:
        if gss.get("dataset", "libricss") != "libricss" or digest(wav) != gss["audio_sha256"]:
            raise ValueError("Different LibriCSS recording")
    else:
        src = a.libriwasn_recording
        devices = {"compact": {"asnupb7"}, "distributed": {"Pixel6a", "Pixel6b", "Pixel7", "Xiaomi"}}
        if (gss["session"], gss["dataset"]) != (src.name, "libriwasn" + src.parent.name):
            raise ValueError("Different LibriWASN room/meeting")
        if set(gss["input_files"]) != devices[gss["setup"]] or gss["inputs"].keys() != gss["input_files"].keys():
            raise ValueError("Incomplete LibriWASN microphone inputs")
        for device, expected in gss["input_files"].items():
            original = json.loads((src / (device + ".json")).read_text())
            if digest(src / (device + ".flac")) != expected or original["original_sha256"] != gss["inputs"][device]:
                raise ValueError(f"Different LibriWASN device {device}")
    files = sorted(gss["segments"], key=lambda r: r["start"])
    if not files or any(digest(a.gss / r["file"]) != r["sha256"] for r in files):
        raise ValueError("GSS output checksum mismatch")
    asr = ESPnetASR.__new__(ESPnetASR)
    if a.gpu and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA recognizer is unavailable")
    a.cache.mkdir(parents=True, exist_ok=True)
    with (a.cache / ".unpack.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        asr.espnet_model_kwargs = ModelDownloader(str(a.cache)).unpack_local_file(
            str(a.archive)
        )

    # Original 3966501 names the included tokenizer bpe.model but its YAML
    # refers to model.model. Point the decoder to the file inside this archive.
    tokenizer = (
        Path(asr.espnet_model_kwargs["asr_train_config"]).parents[2]
        / "data/token_list/bpe_unigram5000/bpe.model"
    )
    asr.espnet_model_kwargs["bpemodel"] = str(tokenizer.resolve(strict=True))
    asr.enable_gpu = a.gpu
    asr.speech2text = asr.load_model()
    start = time.perf_counter()
    hyp = defaultdict(list)
    segments = []
    fallbacks = []
    for r in files:
        text, fallback = recognize_segment(asr, a.gss / r["file"])
        if fallback is not None:
            fallbacks.append(fallback)
        hyp[r["speaker"]].append(text)
        segments.append(dict(speaker=r["speaker"], start=r["start"], text=text))
    reference = wav.parents[1] / "transcription/meeting_info.txt"
    gold = defaultdict(list)
    with reference.open() as f:
        for r in sorted(
            csv.DictReader(f, delimiter="\t"), key=lambda r: float(r["start_time"])
        ):
            gold[r["speaker"]].append(r["transcription"])

    def normalize(d):
        return {k: " ".join(v).upper().split() for k, v in d.items()}

    result = cp_word_error_rate(
        normalize(gold), normalize(hyp), reference_sort=False, hypothesis_sort=False
    )
    out = dict(
        session=gss["session"],
        complete=False,
        scope=gss["scope"],
        recognition_device="cuda" if a.gpu else "cpu",
        torch_version=str(torch.__version__),
        segments=segments,
        pause_split_fallbacks=fallbacks,
        gss_receipt_sha256=digest(a.gss / "receipt.json"),
        asr_archive_sha256=digest(a.archive),
        reference_sha256=digest(reference),
        words=result.length,
        errors=result.errors,
        cpWER=result.error_rate,
        seconds=time.perf_counter() - start,
        normalization="LibriCSS space-delimited uppercase words",
        configuration="author ESPnetASR.load_model and apply_asr; CTC .3 LM .5 beam 20, pause segmentation",
    )
    if a.libriwasn_recording is not None:
        out.update(dataset=gss["dataset"], setup=gss["setup"])
    with a.output.open("x") as dest:
        json.dump(out, dest, indent=1)


if __name__ == "__main__":
    main()
