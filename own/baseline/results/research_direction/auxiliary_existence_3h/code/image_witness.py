"""Independent evaluation-only dry-stem → measured seven-mic transfer functions from other solo intervals.

No candidate separator output or split-specific verifier score fits a transfer function. A source-image witness
may speak only if its out-of-sample room transfer, composite reconstruction and dominance are adequate.
"""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import signal
import soundfile as sf
import webrtcvad
import json
from auxlib import FS, OUT, STEMS, manifests, read, stable
from extract_aux import Reference
from witness import PAD, db
from signals import stft, scan, BAND
from ownership import outputs
from blind_features import pcm

PRE = 96
POST = 1280
FFT = 8192
CONTEXT = 4096


def lag_est(raw, context, expected=None):
    raw = raw - raw.mean()
    xc = signal.correlate(context, raw, mode="valid", method="fft")
    e = np.r_[0.0, np.cumsum(context.astype(float) ** 2)]
    e = e[FS:] - e[:-FS]
    normalized = abs(xc) / np.sqrt(np.maximum(e, 1.0e-9) * max(float(raw @ raw), 1.0e-9))
    center = (len(context) - FS) // 2
    radius = PAD if expected is None else 56
    guess = 0 if expected is None else int(round(expected))
    start = max(0, center - guess - radius)
    stop = min(len(normalized), center - guess + radius + 1)
    at = start + int(np.argmax(normalized[start:stop]))
    return center - at, float(normalized[at])


def predict_image(ctx, lag, h):
    v = signal.fftconvolve(ctx[:, None], h, mode="full", axes=0)
    off = CONTEXT - int(lag) + PRE
    return v[off : off + FS]


def fit_filter(inputs):
    win = np.hanning(FFT)
    auto = np.zeros(FFT // 2 + 1)
    cross = np.zeros((len(auto), 7), complex)
    for x, ctx, delay in inputs:
        dry = ctx[CONTEXT - delay : CONTEXT - delay + FS]
        for at in [0, 3904, 7808]:
            s = np.fft.rfft(dry[at : at + FFT] * win)
            a = np.fft.rfft(x[at : at + FFT] * win[:, None], axis=0)
            auto += abs(s) ** 2
            cross += s[:, None].conj() * a
    smooth = np.convolve(auto, np.ones(9) / 9, mode="same")
    transfer = cross / np.maximum(auto + 0.012 * smooth + 1.0e-5 * auto.max(), 1.0e-12)[:, None]
    h = np.fft.irfft(transfer, axis=0)
    out = np.concatenate([h[-PRE:], h[:POST]], axis=0)
    out[:24] *= np.linspace(0, 1, 24)[:, None]
    out[-192:] *= np.linspace(1, 0, 192)[:, None]
    return out.astype("float32")


def cropped(x, b, amount=CONTEXT):
    t = b * FS - amount
    l = max(0, t)
    r = min(len(x), t + FS + 2 * amount)
    out = np.zeros((FS + 2 * amount,) + x.shape[1:], x.dtype)
    out[l - t : r - t] = x[l:r]
    return out


def fit_speaker(sid, x, clean, grid, k, fold):
    cover = grid.mean(1)
    choices = np.flatnonzero(
        (cover[:, k] >= 0.92)
        & ((cover > 0.015).sum(1) == 1)
        & ((np.arange(len(grid)) // 12) % 2 != fold)
        & (np.arange(len(grid)) % 12 != 0)
        & (np.arange(len(grid)) % 12 != 11)
    )
    choices = sorted(choices, key=lambda b: stable(f"room-{sid}-{k}-{b}"))[:36]
    atoms = []
    for b in choices:
        ctx = cropped(clean[:, k], b)
        a = x[b * FS : (b + 1) * FS]
        if len(a) != FS or np.std(ctx[CONTEXT : CONTEXT + FS]) < 0.003:
            continue
        lag, sim = lag_est(a[:, 0], ctx)
        if sim >= 0.22:
            atoms.append((b, a, ctx, lag))
    if len(atoms) < 5:
        return None
    held = atoms[::4]
    train = [v for i, v in enumerate(atoms) if i % 4]
    h = fit_filter([(a, c, d) for _, a, c, d in train])
    # Predict alignment from other isolated seconds. A candidate-local ±3.5 ms search accounts for clock drift.
    points = sorted((b, d) for b, _, _, d in train)

    def delay(b):
        return np.interp(b, [z[0] for z in points], [z[1] for z in points])

    valid = []
    for b, a, c, _ in held:
        d, _ = lag_est(a[:, 0], c, delay(b))
        p = predict_image(c, d, h)
        valid.append(float(db(np.sum(a**2) / max(float(np.sum((a - p) ** 2)), 1.0e-10))))
    return dict(
        h=h,
        delay=delay,
        validation=float(np.median(valid)),
        n=len(train),
        held=len(held),
        taps=PRE + POST,
    )


def assess(row, ref, bank, raw, clean, b):
    x = raw[b * FS : (b + 1) * FS]
    ctx = cropped(clean, b)
    fold = (b // 12) % 2
    # Include tails of every recent active stem: missing a source is a reason to withhold this witness.
    energy = (ctx**2).mean(0)
    ids = np.flatnonzero(energy > max(1.0e-9, energy.max() * 1.0e-4))
    fitted = []
    rec = dict(
        image_label="UNVERIFIABLE",
        image_reason="insufficient independent solo transfer",
        image_sources=len(ids),
        image_primary_snr=None,
        image_aux_snr=None,
        min_holdout_snr=None,
    )
    if not len(ids):
        return rec
    if any(bank[k, fold] is None for k in ids):
        return rec
    quality = min(bank[k, fold]["validation"] for k in ids)
    rec["min_holdout_snr"] = quality
    if quality < 3:
        return rec
    mix_int = pcm(x[:, [0, 1, 3, 5]])
    detail, _ = scan(mix_int, webrtcvad.Vad(2), webrtcvad.Vad(2))
    observed, op = outputs(stft(mix_int), detail["angle"])
    for k in ids:
        m = bank[k, fold]
        delay, match = lag_est(x[:, 0], ctx[:, k], m["delay"](b))
        image = predict_image(ctx[:, k], delay, m["h"])
        fitted.append(op(stft(image[:, [0, 1, 3, 5]] * 32768)))
    fits = np.stack(fitted)[:, BAND]
    y = observed[BAND]
    err = np.sum(abs(y - fits.sum(0)) ** 2, axis=(0, 2))
    ey = np.sum(abs(y) ** 2, axis=(0, 2))
    energy = np.sum(abs(fits) ** 2, axis=(1, 3))
    frac = energy / np.maximum(energy.sum(0), 1e-8)
    snr = db(ey / np.maximum(err, 1.0e-8))
    top = energy.argmax(0)
    ks = ids[top]
    top_power = energy[top, [0, 1]]
    second = np.sort(energy, axis=0)[-2] if len(ids) > 1 else np.zeros(2)
    conservative = (np.sqrt(top_power) - np.sqrt(second)) / (np.sqrt(err) + 1.0e-7)
    rec.update(
        image_primary_snr=snr[0],
        image_aux_snr=snr[1],
        image_primary=int(ks[0]),
        image_aux=int(ks[1]),
        image_primary_fraction=frac.max(0)[0],
        image_aux_fraction=frac.max(0)[1],
        primary_error_margin=conservative[0],
        aux_error_margin=conservative[1],
        image_reason="composite error or source dominance",
    )
    if min(snr) < 4.0 or min(frac.max(0)) < 0.65 or min(conservative) < 1.0:
        return rec
    if min(ref.cover[b, ks]) < 0.20:
        return rec
    if ks[0] != ks[1] and (ref.grid[b, :, ks[0]] & ref.grid[b, :, ks[1]]).mean() < 0.20:
        return rec
    rec.update(
        image_label="DISTINCT" if ks[0] != ks[1] else "LEAKAGE",
        image_reason="cross-fitted seven-microphone source images",
    )
    return rec


RECS = {}
RAW = {}
MAP = {}


def run_one(pair):
    sid, group = pair
    r = RECS[sid]
    ref = Reference(r, RAW["libricss", sid], MAP[sid])
    raw, _ = sf.read(r["raw"][0], dtype="float32")
    clean, _ = sf.read(r["stem"], dtype="float32")
    clean = clean[:, ref.mapped]
    bank = {}
    checks = []
    for k in range(clean.shape[1]):
        for fold in range(2):
            m = fit_speaker(sid, raw, clean, ref.grid, k, fold)
            bank[k, fold] = m
            checks.append(
                dict(
                    session=sid,
                    source=k,
                    query_fold=fold,
                    train_blocks=0 if m is None else m["n"],
                    validation_blocks=0 if m is None else m["held"],
                    holdout_raw_snr=None if m is None else m["validation"],
                )
            )
    return [
        dict(id=q.candidate + "|directional", **assess(r, ref, bank, raw, clean, q.block))
        for q in group.itertuples()
    ], checks


if __name__ == "__main__":
    RECS = read(OUT / "recordings.json")
    RAW = manifests()
    MAP = {r["session"]: r for r in map(json.loads, STEMS.open())}
    a = pd.read_csv(OUT / "anchors.csv").query("dataset=='libricss'")
    with ProcessPoolExecutor(4) as ex:
        parts = list(ex.map(run_one, a.groupby("session")))
    pd.DataFrame([x for v, _ in parts for x in v]).to_csv(OUT / "image_witness.csv", index=False)
    pd.DataFrame([x for _, v in parts for x in v]).to_csv(OUT / "image_validation.csv", index=False)
