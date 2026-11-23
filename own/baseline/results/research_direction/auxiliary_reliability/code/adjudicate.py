"""Evaluation-only cross-fitted convolutive microphone images. No scores or acceptance files are read."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd
from scipy import signal
import webrtcvad

from context import FS, OUT, PRE, UNKNOWN, load
from auxlib import STEMS, manifests
from extract_aux import Reference
from ownership import outputs
from signals import BAND, scan, stft
from stream_io import beam_pair, slice_audio
from blind_features import pcm

PAD = 2048
MICS = [0, 1, 3, 5]
TAPS = np.array([-1, 0, 1, 2, 3, 4])
TIMES = np.arange(103, 198)
EPS = 1e-14


def align(raw, padded):
    """Use only the microphone, never the separated output, to align each playback track."""
    n = len(raw)
    reference = padded[PAD : PAD + n]
    center = reference[FS : 2 * FS]
    energy = (reference**2).mean(axis=0)
    active = np.flatnonzero(energy > max(EPS, energy.max() * 1e-5))
    shifted, lags = [], []
    for k in active:
        # Favor alignment on the current utterance when present, otherwise use neighboring audio.
        short = np.std(center[:, k]) > 0.001
        start, stop = (FS, 2 * FS) if short else (0, n)
        a = raw[start:stop, 0].astype(float)
        a -= a.mean()
        x = padded[start : stop + 2 * PAD, k].astype(float)
        cc = signal.correlate(x, a, mode="valid", method="fft")
        cs = np.r_[0.0, np.cumsum(x * x)]
        denom = np.sqrt(np.maximum(cs[len(a) :] - cs[: -len(a)], EPS))
        offset = int(np.argmax(np.abs(cc) / denom))
        shifted.append(padded[offset : offset + n, k])
        lags.append(PAD - offset)
    return active, np.column_stack(shifted) if shifted else np.empty((n, 0)), lags


def assess(raw, padded, activity):
    status = dict(ctf_label=UNKNOWN, singleton_label=UNKNOWN)
    active, aligned, lags = align(raw, padded)
    if not len(active):
        return status
    x = raw[FS : 2 * FS]
    actual, _ = beam_pair(x)
    guard = aligned[FS - FS // 4 : 2 * FS + FS // 4]
    power = np.mean(guard**2, axis=0)
    possible = np.flatnonzero(power > max(1e-12, power.max() * 1e-5))
    if len(possible) == 1:
        k = possible[0]
        source = aligned[FS : 2 * FS, k]

        # Both halves of both estimated streams must match the single, guarded physical source.
        def corr(y, s):
            cross = signal.correlate(y, s, mode="full", method="fft")
            at = len(s) - 1
            return float(
                np.abs(cross[at - 64 : at + 65]).max()
                / max(np.linalg.norm(y) * np.linalg.norm(s), 1e-10)
            )

        correlations = [
            corr(y[j : j + FS // 2], source[j : j + FS // 2]) for y in actual.T for j in [0, FS // 2]
        ]
        status["singleton_min_corr"] = min(correlations)
        if min(correlations) >= 0.12 and activity[:, active[k]].mean() >= 0.50:
            status["singleton_label"] = "LEAKAGE"
    z = stft(raw[:, MICS])[BAND]
    dry = stft(aligned)[BAND]
    frames = np.arange(6, z.shape[-1] - 3)
    design = np.concatenate([dry[:, :, frames - delay] for delay in TAPS], axis=1)
    features = design.shape[1]
    kcount = len(active)
    # Forward coefficients correspond to four actual microphones and all playback sources at once.
    estimated = np.zeros((kcount, len(BAND), 4, len(TIMES)), np.complex64)
    for fold in (0, 1):
        test = TIMES[((TIMES - 100) // 20) % 2 == fold]
        keep = np.min(np.abs(frames[:, None] - test[None, :]), axis=1) > 8
        train, obs = design[:, :, keep], z[:, :, frames[keep]]
        gram = train @ train.conj().transpose(0, 2, 1)
        ridge = np.maximum(gram.diagonal(axis1=1, axis2=2).real * 0.03, 1e-12)
        gram += np.eye(features, dtype=np.complex64)[None] * ridge[:, None, :]
        h = np.linalg.solve(gram, train @ obs.conj().transpose(0, 2, 1)).conj().transpose(0, 2, 1)
        query = design[:, :, test - frames[0]]
        contributions = np.einsum(
            "fmdk,fdkt->kfmt",
            h.reshape(len(BAND), 4, len(TAPS), kcount),
            query.reshape(len(BAND), len(TAPS), kcount, len(test)),
            optimize=True,
        )
        estimated[:, :, :, np.isin(TIMES, test)] = contributions
    quant = pcm(x[:, MICS])
    direction, _ = scan(quant, webrtcvad.Vad(2), webrtcvad.Vad(2))
    observed, operator = outputs(stft(quant), direction["angle"])
    # Use exactly the original query's time-varying mask (also for each predicted source image).
    t = TIMES - 100
    per_source = []
    for image in estimated:
        buffer = np.zeros((257, 4, observed.shape[-1]), np.complex64)
        buffer[BAND[:, None], :, t[None, :]] = (image * 32768).transpose(0, 2, 1)
        per_source.append(operator(buffer)[BAND][:, :, t])
    images = np.stack(per_source)
    measured = observed[BAND][:, :, t]
    residual = ((np.abs(measured - images.sum(0))) ** 2).sum((0, 2))
    observed_power = (np.abs(measured) ** 2).sum((0, 2))
    energy = (np.abs(images) ** 2).sum((1, 3))
    winner = energy.argmax(0)
    ordering = np.sort(energy, axis=0)
    top = ordering[-1]
    next_power = ordering[-2] if len(active) > 1 else np.zeros(2)
    share = top / np.maximum(energy.sum(0), EPS)
    runner = next_power / np.maximum(energy.sum(0), EPS)
    quality = 10 * np.log10(np.maximum(observed_power, EPS) / np.maximum(residual, EPS))
    margin = (np.sqrt(top) - np.sqrt(next_power)) / np.maximum(np.sqrt(residual), 1e-8)
    ids = active[winner]
    for i, name in enumerate(["primary", "aux"]):
        status.update(
            {
                name + "_ctf_id": int(ids[i]),
                name + "_reconstruction_db": quality[i],
                name + "_power_share": share[i],
                name + "_error_margin": margin[i],
                name + "_lag": lags[winner[i]],
            }
        )
    supported = (
        min(quality) >= 4
        and min(share) >= 0.65
        and min(margin) >= 1
        and min(activity[:, ids].mean(0)) >= 0.2
    )
    if supported:
        if ids[0] != ids[1] and (activity[:, ids[0]] & activity[:, ids[1]]).mean() >= 0.20:
            status["ctf_label"] = "DISTINCT"
        if ids[0] == ids[1] and share[1] >= 0.85 and runner[1] <= 0.10:
            status["ctf_label"] = "LEAKAGE"
    return status


def arbitrate(original, votes):
    active = {v for v in votes if v != UNKNOWN}
    if original != UNKNOWN:
        active.add(original)
    if len(active) > 1:
        return UNKNOWN, "conflict"
    if not active:
        return UNKNOWN, "insufficient"
    return active.pop(), "retained" if original != UNKNOWN else "added"


def record_group(item):
    sid, rows = item
    rec = RECORDINGS[sid]
    ref = Reference(rec, META["libricss", sid], MAPPING[sid])
    out = []
    for q in rows.itertuples():
        b = q.block
        status = dict(ctf_label=UNKNOWN, singleton_label=UNKNOWN)
        if b >= 1 and (b + 2) * FS <= rec["ref_frames"]:
            raw = slice_audio(rec["raw"][0], (b - 1) * FS, 3 * FS)
            clean = slice_audio(rec["stem"], (b - 1) * FS - PAD, 3 * FS + 2 * PAD, ref.mapped)
            status = assess(raw, clean, ref.grid[b])
        votes = [status["ctf_label"], status["singleton_label"]]
        image_qualified = (
            q.image_witness != "LEAKAGE" or q.image_sources == 1 or q.image_aux_fraction >= 0.90
        )
        if pd.notna(q.image_witness) and image_qualified:
            votes.append(q.image_witness)
        if q.reason == "independent room-image reconstruction contradicts ownership":
            votes.append(q.leading_owner_label)
        outcome, change = arbitrate(q.label, votes)
        out.append(
            dict(
                id=q.id,
                session=sid,
                block=b,
                parent=int(q.parent),
                split=q.split,
                condition=q.condition,
                purged_keep=q.purged_keep,
                original=q.label,
                image_witness=q.image_witness,
                label=outcome,
                change=change,
                **status,
            )
        )
    return out


if __name__ == "__main__":
    RECORDINGS = load(PRE / "recordings.json")
    META = manifests()
    MAPPING = {r["session"]: r for r in map(json.loads, STEMS.open())}
    labels = pd.read_csv(PRE / "labels.csv").query("dataset=='libricss' and model=='directional'")
    image = pd.read_csv(PRE / "image_witness.csv")[["id", "image_sources", "image_aux_fraction"]]
    labels = labels.merge(image, on="id", how="left", validate="one_to_one")
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(record_group, labels.groupby("session")))
    pd.DataFrame([r for group in parts for r in group]).to_csv(OUT / "adjudication.csv", index=False)
