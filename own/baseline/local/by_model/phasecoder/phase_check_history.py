"""Compare the B512 renderer with full utterance convolution on logged training slots."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import oaconvolve
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_room_cache import unpack
from phase_shuffle_train import R, NROOMS, read_crop


def run(scratch, cache, block, output):
    sources = R.libri_files("train-clean-100")
    by_name = {p.stem: p for p in sources}
    rooms = {
        rid: (mics, srcs, filters)
        for rid, mics, srcs, filters in unpack(cache / f"block-{block}.npz")
    }
    records = json.loads((scratch / f"block-{block}.json").read_text())["ingredients"]
    # Include both sources and the shortest and longest available dry history.
    ordered = sorted(records, key=lambda record: record[2])
    selected = [ordered[i] for i in np.linspace(0, len(ordered) - 1, 24, dtype=int)]
    rows = []
    for slot, utt, offset, sha in selected:
        ctx, name, start = read_crop(slot, sources)
        assert (name, start) == (utt, offset)
        rid, src = divmod(slot % (2 * NROOMS), 2)
        mics, positions, filters = rooms[rid]
        h = filters[src]
        assert hashlib.sha256(h.tobytes()).hexdigest() == sha
        dry, sr = sf.read(by_name[utt], dtype="int16")
        assert sr == R.FS
        dry = dry.astype("f8") / 32768
        h = h.astype("f8")
        full = np.stack([oaconvolve(dry, ir)[start : start + R.FRAME] for ir in h])
        isolated = np.stack(
            [oaconvolve(dry[start : start + R.FRAME], ir)[: R.FRAME] for ir in h]
        )
        # Use the producer's actual context, padding and FFT size. Compare all channels
        # to an independent linear convolution of the unabridged FLAC file.
        history = np.fft.irfft(
            np.fft.rfft(ctx.astype("f8"), R.NFFT) * np.fft.rfft(h, R.NFFT), R.NFFT
        )[:, R.LH - 1 : R.LH - 1 + R.FRAME]
        np.testing.assert_allclose(history, full, atol=1e-10, rtol=1e-9)
        reaches = R.target_reaches_frame(ctx, h)
        assert reaches == bool(np.max(np.abs(full)) > 1e-12)
        residual = full - isolated
        distance = np.linalg.norm(mics - positions[src], axis=1)
        rows.append(
            dict(
                slot=slot,
                utterance=utt,
                offset=offset,
                rir=sha,
                channels=len(h),
                source_supported=reaches,
                direct_samples=(40 + distance * R.FS / 343).tolist(),
                complete_max_abs_error=float(np.max(np.abs(history - full))),
                history_rms=float(np.sqrt(np.mean(residual**2))),
                isolated_relative_error=float(
                    np.linalg.norm(residual) / np.linalg.norm(full)
                )
                if reaches
                else None,
            )
        )
    output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("scratch", "cache"):
        p.add_argument(key, type=Path)
    p.add_argument("block", type=int)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.scratch, a.cache, a.block, a.output)
