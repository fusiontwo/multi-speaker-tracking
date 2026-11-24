"""Spatial feature log (deck slides 9-12): X[T, S=10, K=4, F=10] float16 per 5-min capture chunk.

T: one tick per 100 ms (1600 samples); tick k summarises the trailing 200 ms ending at sample (k+1)*1600
   (context from the previous chunk; no future samples). S: near-field steering to the 10 ring slots
   S01..S10 at the azimuths measured by tonight's probe. K: FULL16 / SPREAD8 / CORNERS4 / INNER4.
STFT 512 Hann, hop 160, 300-3200 Hz. Input is the raw capture only (no transcript, identity, A/B arm).
Ticks whose band power is < idle + 6 dB: every feature except beam_power_db is NaN.
"""
import json
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf

VERSION = "recover16-spatial10-v2"
FS, NFFT, HOP, TICK, CTX = 16000, 512, 160, 1600, 20
FMIN, FMAX, C, R = 300.0, 3200.0, 343.0, 0.30
SUBSETS = {"FULL16": list(range(1, 17)), "SPREAD8": [2, 4, 7, 8, 9, 11, 15, 16],
           "CORNERS4": [2, 8, 9, 15], "INNER4": [3, 5, 12, 14]}
FEATURES = ["beam_power_db", "beam_contrast_db", "srp_phat_score", "doa_offset_deg", "ipd_residual_rad",
            "ild_residual_db", "tdoa_residual_us", "gcc_peak_score", "mean_msc", "scm_alignment"]
UNITS = ["dBFS", "dB vs mean of the other 9 beams", "-1..1", "deg, + = counter-clockwise (UMA frame), i.e. towards the lower slot number",
         "rad, 0..pi", "dB", "us", "0..1, PHAT-normalised GCC peak height within 1 sample of the expected delay",
         "0..1, direction-independent", "0..1"]
LOCAL = np.arange(-18, 19, 2)  # doa_offset scan (deg)
RANGES = {2: (-1, 1), 3: (-18, 18), 4: (0, np.pi), 8: (0, 1), 9: (0, 1)}  # slide 12: SRP, DOA, IPD, MSC, SCM
TAUS = np.arange(-34, 35) / (FS * 4)  # GCC lag grid


def stft(x):
    """x (N, M) -> X (frames, band bins, M), frame j = samples [j*HOP, j*HOP + NFFT)."""
    n = (len(x) - NFFT) // HOP + 1
    idx = np.arange(NFFT)[None] + HOP * np.arange(n)[:, None]
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    band = (f >= FMIN) & (f <= FMAX)
    return np.fft.rfft(x[idx] * np.hanning(NFFT).astype(np.float32)[None, :, None], axis=1)[:, band].astype(np.complex64), f[band]


def delays(az_deg):
    from .qc import POS
    az = np.deg2rad(np.atleast_1d(az_deg))
    d = np.linalg.norm(R * np.stack([np.cos(az), np.sin(az)], -1)[:, None] - POS[None], axis=-1)
    return d / C, d


def ticks(X, f, jj, az, gain_db, thr_db):
    """Features for ticks whose last STFT frame is jj: (len(jj), 10, 4, 10)."""
    R_ = np.stack([np.einsum("jfm,jfn->fmn", X[j - CTX + 1:j + 1], X[j - CTX + 1:j + 1].conj()) / CTX for j in jj])
    T, nf = len(jj), len(f)
    out = np.full((T, 10, 4, 10), np.nan, np.float32)
    valid = 10 * np.log10(np.real(np.einsum("tfmm->t", R_)) / (16 * nf) + 1e-30) >= thr_db
    tau_s, d_s = delays(az)
    tau_g, _ = delays((az[:, None] + LOCAL[None]).ravel())
    wnorm = (np.hanning(NFFT) ** 2).sum()
    for k, chans in enumerate(SUBSETS.values()):
        ch = np.array(chans) - 1
        M, (i0, i1) = len(ch), np.triu_indices(len(ch), 1)
        Rs = R_[:, :, ch][:, :, :, ch]
        Rp = Rs[:, :, i0, i1]
        mag = np.abs(Rp) + 1e-30
        Rn, P = Rp / mag, Rp.shape[-1]
        phase = lambda tau: np.exp(2j * np.pi * f[None, :, None] * (tau[:, ch][:, i0] - tau[:, ch][:, i1])[:, None])  # noqa: E731
        Es, Eg = phase(tau_s), phase(tau_g)
        srp = np.real(Rn.reshape(T, -1) @ Es.reshape(10, -1).T) / (nf * P)
        srp_g = (np.real(Rn.reshape(T, -1) @ Eg.reshape(len(Eg), -1).T) / (nf * P)).reshape(T, 10, len(LOCAL))
        doa = LOCAL[np.argmax(srp_g, 2)].astype(np.float32)
        A = np.exp(-2j * np.pi * f[None, :, None] * tau_s[:, ch][:, None])  # (10, F, M)
        RA = np.einsum("tfmn,sfn->tsfm", Rs, A)
        bp = np.real(np.einsum("sfm,tsfm->ts", A.conj(), RA)) / M ** 2 * 2 / (NFFT * wnorm)
        bp_db = 10 * np.log10(np.maximum(bp, 1e-30))
        contrast = bp_db - 10 * np.log10(np.maximum((bp.sum(1, keepdims=True) - bp) / 9, 1e-30))
        num = np.real(np.einsum("sfm,tsfm->tsf", A.conj(), RA))
        scm = (num / (M * np.maximum(np.real(np.einsum("tfmm->tf", Rs))[:, None], 1e-30))).mean(2)
        res = np.abs(np.mod(np.angle(Rp)[:, None] + np.angle(Es)[None] + np.pi, 2 * np.pi) - np.pi)
        ipd = (res * (mag / mag.sum(1, keepdims=True))[:, None]).sum(2).mean(-1)
        auto = np.real(np.einsum("tfmm->tm", Rs))
        ild_m = 10 * np.log10(np.maximum(auto[:, i0], 1e-30) / np.maximum(auto[:, i1], 1e-30)) - (gain_db[ch][i0] - gain_db[ch][i1])
        ild = np.abs(ild_m[:, None] - 20 * np.log10(d_s[:, ch][:, i1] / d_s[:, ch][:, i0])[None]).mean(-1)
        cc = np.real(np.einsum("tfp,fk->tpk", Rn, np.exp(2j * np.pi * f[:, None] * TAUS[None]))) / nf
        dts = tau_s[:, ch][:, i0] - tau_s[:, ch][:, i1]
        tdoa = np.abs(TAUS[np.argmax(cc, 2)][:, None] - dts[None]).mean(-1) * 1e6
        near = np.abs(TAUS[None, None] - dts[:, :, None]) <= 1 / FS
        gcc = np.clip(np.where(near[None], cc[:, None], -np.inf).max(-1), 0, 1).mean(-1)
        msc = (mag ** 2 / np.maximum(np.real(Rs[:, :, i0, i0]) * np.real(Rs[:, :, i1, i1]), 1e-30)).mean((1, 2))
        for q, v in enumerate([bp_db, contrast, srp, doa, ipd, ild, tdoa, gcc, np.repeat(msc[:, None], 10, 1), scm]):
            out[:, :, k, q] = v
    out[~valid, :, :, 1:] = np.nan
    return out, valid


def extract(ep, probe):
    """Write <ep>/features/<chunk>.h5 for every capture chunk of an episode (skips existing ones)."""
    az = np.array([probe["slot_az"][f"S{k + 1:02d}"] for k in range(10)], float)
    gain, thr = np.array(probe["mic_gain_db"]), probe["idle_band_db"] + 6
    files = sorted(Path(ep).glob("uma16*.wav"))
    (Path(ep) / "features").mkdir(exist_ok=True)
    first = 0
    for i, w in enumerate(files):
        h5 = Path(ep) / "features" / (w.stem + ".h5")
        x, _ = sf.read(w, dtype="float32", always_2d=True)
        n = len(x)
        if not h5.exists():
            pre = sf.read(files[i - 1], start=-22 * HOP, dtype="float32", always_2d=True)[0] if i else np.zeros((0, 16), np.float32)
            xx, nt = np.concatenate([pre, x]), n // TICK
            jj = ((np.arange(nt) + 1) * TICK + len(pre) - NFFT) // HOP
            ok = jj >= CTX - 1
            feats, valid = np.full((nt, 10, 4, 10), np.nan, np.float32), np.zeros(nt, bool)
            for b in range(0, nt, 300):  # 30 s at a time keeps memory low (this PC reboots on OOM)
                sel = np.arange(b, min(nt, b + 300))
                sel = sel[ok[sel]]
                if len(sel):
                    j0 = jj[sel[0]] - CTX + 1
                    X, f = stft(xx[j0 * HOP:jj[sel[-1]] * HOP + NFFT])
                    feats[sel], valid[sel] = ticks(X, f, jj[sel] - j0, az, gain, thr)
            out_of_range = sum(int(np.sum((feats[..., q] < lo - 1e-3) | (feats[..., q] > hi + 1e-3)))
                               for q, (lo, hi) in RANGES.items())  # NaN compares False
            zero_blocks = int(np.all(x[:n // 160 * 160].reshape(-1, 160, 16) == 0, axis=(1, 2)).sum())
            tmp = h5.with_suffix(".tmp")
            with h5py.File(tmp, "w") as h:
                d = h.create_dataset("X", data=feats.astype(np.float16), compression="gzip", compression_opts=4,
                                     shuffle=True, chunks=(min(300, nt), 10, 4, 10))
                h.create_dataset("sample_offset", data=(np.arange(nt) + 1) * TICK)  # end sample of the tick in the WAV
                h.create_dataset("capture_frame", data=first + (np.arange(nt) + 1) * TICK)
                h.create_dataset("energy_valid", data=valid)
                d.attrs.update(axes='["T 100 ms tick (trailing 200 ms)", "S slot S01..S10", "K mic subset", "F feature"]',
                               features=json.dumps(FEATURES), units=json.dumps(UNITS), subsets_1based=json.dumps(SUBSETS),
                               slot_az_uma_deg=json.dumps(az.tolist()))
                h.attrs.update(version=VERSION, wav=w.name, wav_first_frame=first, nan_threshold_db=thr,
                               wav_peak_dbfs=round(20 * np.log10(max(float(np.abs(x).max()), 1e-9)), 2),
                               wav_zero_blocks_10ms=zero_blocks, features_out_of_range=out_of_range)
            tmp.rename(h5)
        first += n
