"""Recompute all reported soundcard lags from signed 16-bit PCM with NumPy FFTs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

from common.file_hash import sha256_file


def pcm(path, start, frames):
    samples, rate = sf.read(path, start=start, frames=frames, dtype="int16", always_2d=True)
    if rate != 16000 or len(samples) != frames:
        raise ValueError("Invalid original sample range")
    return samples[:,0].astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "soundcard", "recording", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    trial = json.loads(args.trial.read_text())
    if (sha256_file(args.soundcard) != trial["soundcard"]["sha256"] or trial["recording"] != args.recording.name
            or set(trial["devices"]) != {"Pixel6a","Pixel6b","Pixel7","Xiaomi","asnupb7"}):
        raise ValueError("Different soundcard or sensor population")
    maximum = 0.
    lags = {}
    for device, data in trial["devices"].items():
        path = args.recording/(device+".flac")
        if sha256_file(path) != data["local_sha256"] or set(map(int,data["windows"])) != set(range(30,600,60)):
            raise ValueError("Changed input signal or window roster")
        lags[device] = []
        for start_s in range(30,600,60):
            x = pcm(args.soundcard, start_s*16000, 64000)
            y = pcm(path, start_s*16000-8000, 80000)
            x -= x.mean()
            nfft = 1 << (len(x)+len(y)-2).bit_length()
            convolved = np.fft.irfft(np.fft.rfft(y,nfft)*np.fft.rfft(x[::-1],nfft), nfft)
            sums = np.r_[0., np.cumsum(y)]
            squares = np.r_[0., np.cumsum(y*y)]
            norms = squares[len(x):]-squares[:-len(x)]-np.square(sums[len(x):]-sums[:-len(x)])/len(x)
            scale = np.sqrt(np.maximum(norms,0.) * np.dot(x,x))
            first = data["windows"][str(start_s)]
            if not np.any(scale):
                if first is not None:
                    raise ValueError("Inconsistent silent window")
                lags[device].append(None)
                continue
            values = np.divide(convolved[len(x)-1:len(y)], scale, where=scale>0, out=np.zeros_like(scale))
            index = int(np.argmax(abs(values)))
            lag = index - 8000
            if first is None or lag != first["lag_samples"]:
                raise ValueError(f"Different lag for {device} at {start_s} s")
            lags[device].append(lag)
            maximum = max(maximum, abs(float(values[index])-first["signed_correlation"]))
    if maximum > 1e-8:
        raise ValueError("Normalized correlations differ")
    with args.output.open("x") as stream:
        json.dump(dict(trial_sha256=sha256_file(args.trial), soundcard_sha256=trial["soundcard"]["sha256"],
                       python=sys.executable, numpy=np.__version__, maximum_correlation_difference=maximum,
                       lags_in_chronological_order=lags), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
