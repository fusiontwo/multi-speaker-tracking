"""Measure multichannel RIR coherence, arrival structure and level from actual training blocks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal, spatial, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_room_cache import unpack


def analyze(bank, training, output, indices, rebuild=False):
    if rebuild:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        from phase_crossed_rooms import read_block
        from phase_room_cache import cached_block

        bank.mkdir(parents=True, exist_ok=True)
        sys.path[:] = [p for p in sys.path if "followup-20261205" not in p]
        with ProcessPoolExecutor(
            4, mp_context=multiprocessing.get_context("spawn")
        ) as workers:
            for i in indices:
                cached_block(i, bank, lambda: read_block(i, workers))

    bands = ((150, 500), (500, 1500), (1500, 3500), (3500, 7800))
    rows = []
    for number in indices:
        receipt = json.loads((training / f"block-{number}.json").read_text())
        known = {item[3] for item in receipt["ingredients"]}
        for rid, microphones, sources, irs in unpack(bank / f"block-{number}.npz"):
            for j, (source, ir) in enumerate(zip(sources, irs, strict=True)):
                digest = hashlib.sha256(ir.tobytes()).hexdigest()
                assert digest in known
                h = ir.astype("f8")
                dist = np.linalg.norm(microphones - source, axis=1)
                expected = 40 + dist * 16000 / 343
                arrival = []
                for channel, center in zip(h, expected, strict=True):
                    near = int(round(center))
                    window = np.arange(max(0, near - 8), min(len(channel), near + 9))
                    arrival.append(window[np.argmax(abs(channel[window]))])
                left, right = np.triu_indices(len(h), 1)
                f, _, s = signal.stft(
                    h, fs=16000, nperseg=256, noverlap=128, boundary=None, padded=False
                )
                cross = (s[left] * s[right].conj()).mean(-1)
                power = (abs(s) ** 2).mean(-1)
                msc = abs(cross) ** 2 / np.maximum(power[left] * power[right], 1e-30)
                wet_energy = (h * h).sum(1)
                zero_lag = np.sum(h[left] * h[right], axis=1) / np.sqrt(
                    wet_energy[left] * wet_energy[right]
                )
                row = dict(
                    block=number,
                    room=rid // 4,
                    source_in_room=rid % 4 * 2 + j,
                    channels=len(h),
                    rir=digest,
                    aperture_m=spatial.distance.pdist(microphones).max(),
                    distance_m=np.linalg.norm(source - microphones.mean(0)),
                    broadband_energy_per_mic=wet_energy.mean(),
                    length_samples=h.shape[1],
                    median_zero_lag_correlation=np.median(zero_lag),
                    median_abs_direct_tdoa_residual_samples=np.median(
                        abs(
                            np.subtract.outer(arrival, arrival)[left, right]
                            - (expected[left] - expected[right])
                        )
                    ),
                )
                for lo, hi in bands:
                    row[f"msc_{lo}_{hi}"] = msc[:, (f >= lo) & (f < hi)].mean()
                rows.append(row)
    with output.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    def values(k):
        return np.array([r[k] for r in rows])

    measures = [
        k for k in rows[0] if k not in ("block", "room", "source_in_room", "rir")
    ]
    result = dict(
        blocks=indices,
        matched_rirs=len(rows),
        rooms=len(set(values("room"))),
        quantiles_05_50_95={
            k: np.quantile(values(k), [0.05, 0.5, 0.95]).tolist() for k in measures
        },
        distance_vs_unit_source_energy_spearman=float(
            stats.spearmanr(
                values("distance_m"), values("broadband_energy_per_mic")
            ).statistic
        ),
    )
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "training", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="Regenerate missing RIR blocks from their training seeds",
    )
    analyze(**vars(p.parse_args()))
