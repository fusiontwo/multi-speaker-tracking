"""Evaluator-only source witnesses. Verifier feature code has no access to this module or its outputs."""

import numpy as np
from scipy import signal
from auxlib import FS
from signals import stft

EPS = 1.0e-12
PAD = 2048


def db(x):
    return 10 * np.log10(np.maximum(x, 1.0e-14))


def envelope_corr(y, s):
    # Independent band-envelope witness. Normalize within each band before aggregation.
    def env(z):
        v = np.log1p(
            32768
            * np.sqrt(
                np.maximum(
                    (abs(z[8:104, :, :100]) ** 2).reshape(12, 8, z.shape[1], 25, 4).mean((1, 4)), 0
                )
            )
        )
        return v.transpose(1, 0, 2)

    a = env(stft(y))
    b = env(stft(s))
    results = []
    for delta in [-1, 0, 1]:
        aa = a[:, :, max(delta, 0) : 25 + min(delta, 0)]
        bb = b[:, :, max(-delta, 0) : 25 + min(-delta, 0)]
        aa = aa - aa.mean(-1, keepdims=True)
        bb = bb - bb.mean(-1, keepdims=True)
        aa /= np.maximum(np.linalg.norm(aa, axis=-1, keepdims=True), 0.01)
        bb /= np.maximum(np.linalg.norm(bb, axis=-1, keepdims=True), 0.01)
        results.append(np.einsum("oft,kft->ok", aa, bb) / 12)
    return np.max(results, axis=0)


def aligned_stems(raw, context):
    # Positive reported lag denotes a later raw microphone arrival. Align using raw ch0, independently of separated outputs.
    ref = context[PAD : PAD + FS]
    peak = np.mean(ref**2, axis=0)
    active = np.flatnonzero(peak > max(1.0e-10, float(peak.max()) * 1.0e-4))
    lags = []
    strength = []
    waves = []
    a = raw.astype(float)
    a -= a.mean()
    for i in active:
        x = context[:, i].astype(float)
        xc = signal.correlate(x, a, mode="valid", method="fft")
        energy = np.r_[0.0, np.cumsum(x * x)]
        energy = energy[FS:] - energy[:-FS]
        sim = abs(xc) / np.sqrt(np.maximum(energy, 1.0e-8) * max(float(a @ a), 1.0e-8))
        at = int(sim.argmax())
        lags.append(PAD - at)
        strength.append(float(sim[at]))
        waves.append(context[at : at + FS, i])
    return (
        active,
        np.array(lags, int),
        np.array(strength),
        np.stack(waves, axis=1) if waves else np.empty((FS, 0)),
    )


def residual_power(s, y, train, test):
    """Per-frequency ridge transfer fitted on disjoint time blocks, scored on held-out samples."""
    if not s.shape[1]:
        return np.sum(abs(y[:, :, test]) ** 2, axis=(0, 2))
    a = s[:, :, train]
    b = y[:, :, train]
    gram = a @ a.conj().transpose(0, 2, 1)
    # Scale each input by its own training power to preserve weak but identifiable physical sources.
    ridge = 0.075 * gram.diagonal(axis1=-2, axis2=-1).real + 1.0e-10
    gram = gram + np.eye(s.shape[1])[None] * ridge[:, None, :]
    xy = a @ b.conj().transpose(0, 2, 1)
    beta = np.linalg.solve(gram, xy).conj().transpose(0, 2, 1)
    return np.sum(abs(y[:, :, test] - beta @ s[:, :, test]) ** 2, axis=(0, 2))


def source_scores(wave, stems):
    z = stft(stems)[6:145, :, 2:99]
    y = stft(wave)[6:145, :, 2:99]
    index = np.arange(z.shape[-1])
    scale = np.sum(abs(y) ** 2, axis=(0, 2)).clip(1.0e-10)
    complete = np.zeros(2)
    partial = np.zeros((z.shape[1], 2))
    for fold in [0, 1]:
        # Hold out alternating ~200 ms slices, with 20 ms guard on either side of each training boundary.
        test = (index // 20) % 2 == fold
        train = (~test) & (index % 20 >= 2) & (index % 20 <= 17)
        complete += residual_power(z, y, train, test)
        for k in range(z.shape[1]):
            partial[k] += residual_power(np.delete(z, k, axis=1), y, train, test)
    unique = ((partial - complete) / scale).T
    full = 1 - complete / scale
    env = envelope_corr(wave, stems)
    return unique, full, env


def si_sdr(y, t):
    x = y - y.mean()
    s = t - t.mean()
    a = float(x @ s) / max(float(s @ s), EPS)
    target = s * a
    return float(db(np.sum(target**2) / max(float(np.sum((x - target) ** 2)), EPS)))


def classify(raw, wave, ref, annotation, mode="playback"):
    # Inputs use physical full-scale float units. Empty/near-silent evidence can certify absence.
    power = (wave**2).mean(0)
    a, lag, corr, s = aligned_stems(raw, ref)
    record = dict(
        label="UNVERIFIABLE",
        reason="unresolved ownership",
        primary_owner=-1,
        aux_owner=-1,
        primary_unique=0.0,
        aux_unique=0.0,
        primary_margin=0.0,
        aux_margin=0.0,
        primary_full=0.0,
        aux_full=0.0,
        primary_env=0.0,
        aux_env=0.0,
        primary_lag_ms=None,
        aux_lag_ms=None,
        primary_lag_corr=None,
        aux_lag_corr=None,
        primary_aligned_si_sdr=None,
        aux_aligned_si_sdr=None,
        primary_rms_dbfs=float(db(power[0])),
        aux_rms_dbfs=float(db(power[1])),
        plausible_reference_sources=len(a),
    )
    silent_sources = db(np.max(np.mean(ref**2, axis=0))) < -65
    if (silent_sources and annotation.max() < 0.10) or (
        db(power[1]) < -80 and db(power[1] / max(power[0], EPS)) < -45
    ):
        record.update(
            label="ARTIFACT",
            reason="reference and annotation silence"
            if silent_sources and annotation.max() < 0.10
            else "effectively silent auxiliary output",
        )
        return record
    if not len(a):
        return record
    unique, full, envelope = source_scores(wave, s)
    strict = mode == "close_talk"
    for j, name in enumerate(["primary", "aux"]):
        v = unique[j]
        k = int(v.argmax())
        competitor = max(0.0, float(np.delete(v, k).max())) if len(v) > 1 else 0.0
        margin = float(v[k] - competitor)
        positive_unique = np.maximum(v, 0.0)
        share = float(positive_unique[k] / max(float(positive_unique.sum()), 1.0e-8))
        env = float(envelope[j, k])
        envnext = max(0.0, float(np.delete(envelope[j], k).max())) if len(v) > 1 else 0.0
        record.update(
            {
                name + "_unique": float(v[k]),
                name + "_full": float(full[j]),
                name + "_margin": margin,
                name + "_env": env,
                name + "_lag_ms": float(lag[k]) * 1000 / FS,
                name + "_lag_corr": float(corr[k]),
                name + "_aligned_si_sdr": si_sdr(wave[:, j], s[:, k]),
                name + "_top": int(a[k]),
                name + "_source_share": share,
                name + "_env_margin": env - envnext,
            }
        )
        supported = (
            v[k] >= (0.28 if strict else 0.16)
            and margin >= (0.18 if strict else 0.10)
            and full[j] >= (0.28 if strict else 0.22)
            and share >= (0.72 if strict else 0.60)
            and env >= (0.40 if strict else 0.30)
            and env - envnext >= (0.10 if strict else 0.04)
            and corr[k] >= (0.12 if strict else 0.07)
            and annotation[a[k]] >= 0.20
        )
        if supported:
            record[name + "_owner"] = int(a[k])
    p, q = record["primary_owner"], record["aux_owner"]
    if min(p, q) >= 0:
        record.update(
            label="DISTINCT" if p != q else "LEAKAGE",
            reason="two source witnesses agree" if p != q else "both outputs favor the same source",
        )
    return record
