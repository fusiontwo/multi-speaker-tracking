"""Paired input-band robustness test of frozen direction heads at 30 degrees and 0 dB."""

import argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt
from controls import FS, MICS, mix, rms, seats, stems
from language import RESULTS, rows
from phase import GRID
from spatial import match, peak_pair, report, write
from spatial_transfer import Head


def conditions(stem):
    original, _, _ = mix(stem, 30, 0)
    yield "full", original, 0.0
    # The reference waveform stays sample-identical while all interchannel differences vanish.
    yield "identical_channels", np.repeat(original[:, :1], len(MICS), axis=1), 0.0
    for name, band in [("300-1000Hz", (300, 1000)), ("2000-3200Hz", (2000, 3200))]:
        filt = butter(4, band, btype="bandpass", fs=FS, output="sos")
        target, strong, noise = [sosfiltfilt(filt, stem[key], axis=0) for key in ("30", "strong", "noise")]
        gain = rms(strong[:, 0]) / rms(target[:, 0])
        wave = gain * target + strong + noise
        wave *= rms(original[:, 0]) / rms(wave[:, 0])
        actual_sir = 20 * np.log10(rms(gain * target[:, 0]) / rms(strong[:, 0]))
        yield name, wave.astype("float32"), actual_sir


def run(model):
    head = Head(model, MICS)
    for p in rows("pairs"):
        if p["split"] != "test":
            continue
        locations = seats(p, 30)
        for band, wave, sir in conditions(stems(p)):
            direction = GRID[peak_pair(head(wave))]
            yield report(
                model,
                p,
                30,
                0,
                match(direction, locations),
                band=band,
                actual_sir=sir,
                directions=direction.tolist(),
            )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("model", choices=["phase", "neural"])
    model = arg.parse_args().model
    write(RESULTS / f"spatial-bands-{model}.jsonl", run(model))
