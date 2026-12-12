"""Check actual JAX crop, source dropout and convolution tails against linear convolution."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import oaconvolve
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_crossed_rooms import dry_key
from phase_reference import public
from phase_room_cache import unpack
from phase_shuffle_train import R, read_crop


def window(x, start, size):
    out = np.zeros(size, x.dtype)
    a = max(0, start)
    b = min(len(x), start + size)
    if b > a:
        out[a - start : b - start] = x[a:b]
    return out


def run(cache, manifest, output):
    hp, graph, _, rest, utils = public()
    render = R.make_fns(graph, rest, hp, utils)["wave"]
    files = R.libri_files("train-clean-100")
    by_name = {f.stem: f for f in files}
    logged = {
        i: (n, o, d) for i, n, o, d in json.loads(manifest.read_text())["ingredients"]
    }
    noise = next(
        v for v in R.load_esc({1}) if len(v) > 2 * R.CTX and np.std(v[: R.CTX]) > 100
    )
    noise_ctx = (noise[: R.CTX].astype("f4") / 32768)[None]
    records = []
    for virtual, xyz, sources, filters in unpack(cache / "block-0.npz")[::11]:
        slot = virtual * 2
        ctx, name, offset = read_crop(dry_key(slot), files)
        h, distractor = filters
        assert (name, offset, hashlib.sha256(h.tobytes()).hexdigest()) == logged[slot]
        pcm, rate = sf.read(by_name[name], dtype="int16")
        assert rate == R.FS
        dry = pcm.astype("f4") / 32768
        last = np.flatnonzero(pcm)[-1]
        origin = np.flatnonzero(pcm)[0]
        complete = [oaconvolve(dry.astype("f8"), t.astype("f8")) for t in h]

        def padded(response):
            return np.pad(response, ((0, 0), (0, R.LH - response.shape[1])))[None]

        b = dict(
            rir=padded(h), dsp=noise_ctx, drir=padded(distractor), snr=np.zeros(1, "f4")
        )
        for kind, start in [
            ("logged", offset),
            ("onset", max(0, origin - 100)),
            ("tail_only", last + 1),
            ("past_last_tap", last + h.shape[1]),
        ]:
            speech = window(dry, start - R.LH + 1, R.CTX)
            if kind == "logged":
                np.testing.assert_array_equal(speech, ctx)
            b["spc"] = speech[None]

            def wave(s, d):
                return np.asarray(
                    render(
                        dict(b, keep_s=np.array([s], "f4"), keep_d=np.array([d], "f4"))
                    )
                )[0]

            clean = wave(1, 0)
            full = np.column_stack([window(v, start, R.FRAME) for v in complete])
            cropped = np.column_stack(
                [
                    oaconvolve(
                        window(dry, start, R.FRAME).astype("f8"), ir.astype("f8")
                    )[: R.FRAME]
                    for ir in h
                ]
            )
            mixed = wave(1, 1)
            noise_only = wave(0, 1)
            silence = wave(0, 0)
            supported = R.target_reaches_frame(speech, h)
            np.testing.assert_allclose(clean, full, atol=8e-7, rtol=3e-5)
            np.testing.assert_allclose(mixed - clean, noise_only, atol=1e-7, rtol=3e-5)
            assert not np.any(silence)
            if kind == "tail_only":
                assert supported and np.max(abs(full)) > 1e-9 and not np.any(cropped)
            if kind == "past_last_tap":
                assert not supported
            records.append(
                dict(
                    slot=slot,
                    utterance=name,
                    start=int(start),
                    kind=kind,
                    supervised_speech=supported,
                    clean_rms=float(np.sqrt(np.mean(clean**2))),
                    dry_crop_rms=float(np.sqrt(np.mean(cropped**2))),
                    noise_only_rms=float(np.sqrt(np.mean(noise_only**2))),
                    max_linear_error=float(np.max(abs(full - clean))),
                    max_history_contribution=float(np.max(abs(full - cropped))),
                    dropout_silence_max=float(np.max(abs(silence))),
                )
            )
    output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("cache", "block_manifest", "output"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    run(a.cache, a.block_manifest, a.output)
