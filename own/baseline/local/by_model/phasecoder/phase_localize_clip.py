"""Localize one dominant source per complete 250 ms window of a multichannel WAV."""

import argparse
from math import gcd
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_activity_decoder import activity_worker
from phase_masked_direction import inference
from phase_room_continue import R, digest
from phase_short_speech import SpeechClassifier, features


def localize(audio, geometry, weights, mask, activity, point, vad, vad_python, output):
    xyz = np.asarray(json.loads(geometry.read_text()), "f8")
    wav, rate = sf.read(audio, dtype="float32", always_2d=True)
    if not np.isfinite(wav).all():
        raise ValueError("Nonfinite audio samples")
    if (
        not 3 <= wav.shape[1] <= 8
        or xyz.shape != (wav.shape[1], 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError(
            "Provide one finite XYZ position (metres) per channel, for 3–8 microphones"
        )
    if rate != 16000:
        common = gcd(rate, 16000)
        wav = resample_poly(wav, 16000 // common, rate // common, axis=0)
    count, tail = divmod(len(wav), 4000)
    clip = wav[: count * 4000].reshape(count, 4000, len(xyz))
    classifier = SpeechClassifier(activity, point)
    if digest(vad) != classifier.vad_sha:
        raise ValueError("VAD differs from the training artifact")
    model, hp, _ = R.load_trained_model(weights)
    direction = inference(model, hp, mask)
    rows = []
    with activity_worker(vad_python, vad) as detect:
        for start in range(0, len(clip), 64):
            windows = clip[start : start + 64]
            mono = windows[:, :, 0]
            speech = classifier.score(features(mono, detect(mono)))
            angle = R.grids()[0][direction(windows, xyz)[:, :37].argmax(1)]
            for i, (prob, az) in enumerate(zip(speech, angle, strict=True), start):
                rows.append(
                    dict(
                        start_s=i / 4,
                        end_s=(i + 1) / 4,
                        speech_probability=float(prob),
                        azimuth_deg=float(az) if prob >= classifier.threshold else None,
                    )
                )
    output.write_text(
        json.dumps(
            dict(
                protocol="modified research model",
                audio_sha256=digest(audio),
                geometry_sha256=digest(geometry),
                weights_sha256=digest(weights),
                direction_mask_sha256=digest(mask),
                detector_sha256=digest(activity),
                operating_point_sha256=digest(point),
                silero_sha256=digest(vad),
                source_rate_hz=rate,
                channels=len(xyz),
                omitted_tail_samples_16khz=tail,
                speech_threshold=classifier.threshold,
                windows=rows,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "audio",
        "geometry",
        "weights",
        "mask",
        "activity",
        "point",
        "vad",
        "vad_python",
        "output",
    ):
        p.add_argument(name, type=Path)
    localize(**vars(p.parse_args()))
