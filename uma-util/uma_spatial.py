#!/usr/bin/env python3
"""Offline UMA-16 spatial diagnostics using the upstream pyroomacoustics SRP.

Geometry: Acoular's corrected minidsp_uma-16.xml (see references/).
The array plane is XY. Azimuth is counterclockwise from +X. Elevation is
reported as an unsigned angle above the array plane: a planar array cannot
distinguish +Z from -Z. Directions are hypotheses, not speaker identities.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import re
import sys
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyroomacoustics as pra
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parent
GEOMETRY = ROOT / "references/acoular-minidsp_uma-16.xml"


def db(value):
    return 20 * np.log10(np.maximum(value, 1e-15))


def geometry(path=GEOMETRY):
    """Return channel-ordered coordinates (3, 16), in meters."""
    root = ET.parse(path).getroot()
    nodes = root.findall("pos")
    if len(nodes) != 16:
        raise ValueError("Geometry must contain exactly 16 <pos> entries in channel order")
    pos = np.array([[float(p.attrib[k]) for p in nodes] for k in ("x", "y", "z")])
    if not np.isfinite(pos).all() or np.unique(pos.T, axis=0).shape[0] != 16:
        raise ValueError("Geometry has nonfinite or duplicate positions")
    if not np.allclose(pos[2], pos[2, 0]):
        raise ValueError("This hemisphere/unsigned-elevation visualization expects an XY planar array")
    return pos - pos.mean(axis=1, keepdims=True)


def load_audio(path):
    """Accept one 16-channel WAV or channel_01 ... channel_16 mono WAVs.

    Never truncate, resample, align, average or normalize channels silently.
    """
    path = Path(path)
    if path.is_file():
        files = [path]
        x, fs = sf.read(path, dtype="float64", always_2d=True)
        if x.shape[1] != 16:
            raise ValueError("Input WAV must have 16 channels")
    elif path.is_dir():
        by_channel = {}
        for f in sorted(path.glob("*.wav")):
            match = re.search(r"channel_(\d+)(?:_|\.)", f.name)
            if not match:
                raise ValueError(f"Unrecognized channel filename: {f.name}")
            ch = int(match[1])
            if ch in by_channel:
                raise ValueError(f"Duplicate channel {ch}")
            by_channel[ch] = f
        if set(by_channel) != set(range(1, 17)):
            raise ValueError("Directory must contain exactly channels 01 through 16")
        files = [by_channel[i] for i in range(1, 17)]
        arrays = []
        fs, frames = None, None
        for f in files:
            a, rate = sf.read(f, dtype="float64", always_2d=True)
            if a.shape[1] != 1:
                raise ValueError(f"Expected mono: {f}")
            if fs is not None and (rate != fs or len(a) != frames):
                raise ValueError(f"Sample rate or frame count mismatch: {f}")
            fs, frames = rate, len(a)
            arrays.append(a[:, 0])
        x = np.column_stack(arrays)
    else:
        raise ValueError(f"Input does not exist: {path}")
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Audio is empty or contains NaN/Inf")
    return x, fs, files


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def level_stats(x, fs):
    n = max(1, round(fs * 0.1))
    # Include final short window with its actual length.
    blocks = np.array([db(np.sqrt(np.mean(x[i:i+n] ** 2, axis=0)))
                       for i in range(0, len(x), n)])
    rows = []
    for ch in range(16):
        q = np.percentile(blocks[:, ch], [10, 50, 90, 95, 99])
        rows.append(dict(channel=ch+1, rms_dbfs=float(db(np.sqrt(np.mean(x[:, ch]**2)))),
                         peak_dbfs=float(db(np.max(np.abs(x[:, ch])))),
                         dc_mean=float(x[:, ch].mean()),
                         near_clip_samples=int(np.count_nonzero(np.abs(x[:, ch]) >= .999)),
                         zero_fraction=float(np.mean(x[:, ch] == 0)),
                         p10_100ms_dbfs=float(q[0]), p50_100ms_dbfs=float(q[1]),
                         p90_100ms_dbfs=float(q[2]), p95_100ms_dbfs=float(q[3]),
                         p99_100ms_dbfs=float(q[4]), max_100ms_dbfs=float(blocks[:, ch].max())))
    return rows, blocks


def stft(x, fs, nfft):
    # Shape: microphones x frequency x snapshots; no edge padding.
    _, _, X = signal.stft(x.T, fs=fs, nperseg=nfft, noverlap=3*nfft//4,
                          nfft=nfft, boundary=None, padded=False, axis=-1)
    return X


def make_srp(pos, fs, nfft, az_step=5, el_step=15, c=343.):
    az = np.deg2rad(np.arange(0, 360, az_step))
    el = np.deg2rad(np.arange(0, 90 + el_step/2, el_step))
    return pra.doa.SRP(pos, fs, nfft, c=c, dim=3, mode="far", num_src=1,
                       azimuth=az, colatitude=np.pi/2-el)


def pair_features(X, pos, fs, nfft, bins, c=343., interp=8):
    """GCC-PHAT delay t_i - t_j, constrained by microphone distance/c.

    Cross-spectra are PHAT-normalized per snapshot, then averaged. Positive
    lag means channel i receives the signal later than channel j.
    Coherence is averaged over the selected frequency bins.
    """
    pairs = np.array(list(combinations(range(16), 2)))
    cross = X[pairs[:, 0]] * X[pairs[:, 1]].conj()
    mag = np.abs(cross)
    phat = np.divide(cross, mag, out=np.zeros_like(cross), where=mag > 1e-30).mean(axis=-1)
    band = np.zeros_like(phat)
    band[:, bins] = phat[:, bins]
    corr = np.fft.fftshift(np.fft.irfft(band, n=nfft*interp, axis=1), axes=1)
    lags = (np.arange(nfft*interp)-nfft*interp//2) / (fs*interp)
    limits = np.linalg.norm(pos[:, pairs[:, 0]]-pos[:, pairs[:, 1]], axis=0)/c
    allowed = np.abs(lags[None, :]) <= limits[:, None]+1e-12
    peaks = np.argmax(np.where(allowed, corr, -np.inf), axis=1)
    delays = lags[peaks]
    power = np.mean(np.abs(X)**2, axis=-1)
    den = power[pairs[:, 0]] * power[pairs[:, 1]]
    coherence = np.divide(np.abs(cross.mean(axis=-1))**2, den,
                          out=np.zeros_like(den), where=den > 1e-30)
    return pairs, delays, limits, coherence[:, bins].mean(axis=1)


def export_gain(x, fs, out, gain_db):
    gain = 10**(gain_db/20)
    peak = np.max(np.abs(x)) * gain
    if not np.isfinite(gain) or peak >= 1:
        raise ValueError(f"Gain would clip (peak={peak:.6g}); choose less than {-db(np.max(abs(x))):.3f} dB")
    y = x * gain
    sf.write(out / "listening_16ch.wav", y, fs, subtype="FLOAT")
    # A fixed single channel avoids the phase cancellation of array averaging.
    sf.write(out / "listening_ch01.wav", y[:, 0], fs, subtype="FLOAT")
    check, rate = sf.read(out / "listening_16ch.wav", always_2d=True)
    if rate != fs or check.shape != x.shape or not np.array_equal(check, y.astype(np.float32)):
        raise RuntimeError("Gain export verification failed")
    return dict(gain_db=gain_db, scalar=gain, peak_dbfs=float(db(peak)),
                frames=len(x), sample_rate=fs, subtype="FLOAT", time_offset_seconds=0,
                note="One common constant gain for all channels; no resampling/filtering; SNR unchanged")


def run(args):
    x, fs, files = load_audio(args.input)
    pos = geometry(args.geometry)
    context = json.loads(args.context_json.read_text()) if args.context_json else {}
    if args.verify_raw:
        raw, raw_fs, _ = load_audio(args.verify_raw)
        if fs != raw_fs or not np.array_equal(x, raw):
            raise ValueError("Raw WAV and split channels do not match exactly")
        print("Raw vs split: exact match", flush=True)
    if not (0 < args.fmin < args.fmax < fs/2):
        raise ValueError("Need 0 < fmin < fmax < Nyquist")
    if args.nfft < 64 or args.nfft % 4:
        raise ValueError("nfft must be >=64 and divisible by 4")
    if args.az_step <= 0 or 360 % args.az_step or args.el_step <= 0 or 90 % args.el_step:
        raise ValueError("az-step must divide 360; el-step must divide 90")
    if args.c <= 0 or args.window <= 0 or not 0 < args.hop <= args.window:
        raise ValueError("Need c>0 and 0 < hop <= window")
    start = round(args.start * fs)
    end = len(x) if args.duration is None else min(len(x), start+round(args.duration*fs))
    win, hop = round(args.window*fs), round(args.hop*fs)
    if start < 0 or end <= start or win < args.nfft or end-start < args.nfft:
        raise ValueError("Invalid excerpt or not enough samples for nfft")
    if args.export_gain_db is not None and (args.start != 0 or args.duration is not None):
        raise ValueError("Gain export requires full recording to preserve the annotation timeline")
    if args.export_gain_db is not None:
        peak = np.max(abs(x)) * 10**(args.export_gain_db/20)
        if not np.isfinite(peak) or peak >= 1:
            raise ValueError("Requested gain would clip; no outputs written")
    out = Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be new or empty (use a new name)")
    out.mkdir(parents=True, exist_ok=True)
    excerpt = x[start:end]
    rows, blocks = level_stats(excerpt, fs)
    write_csv(out / "channel_levels.csv", rows)
    doa = make_srp(pos, fs, args.nfft, args.az_step, args.el_step, args.c)
    az_deg = np.rad2deg(doa.grid.azimuth) % 360
    el_deg = 90 - np.rad2deg(doa.grid.colatitude)
    az_grid, az_index = np.unique(np.round(az_deg, 6), return_inverse=True)
    el_grid = np.unique(np.round(el_deg, 6))
    bins = np.flatnonzero((np.fft.rfftfreq(args.nfft, 1/fs) >= args.fmin) &
                          (np.fft.rfftfreq(args.nfft, 1/fs) <= args.fmax))
    if not len(bins):
        raise ValueError("No FFT bins inside selected band")
    sos = signal.butter(4, [args.fmin, args.fmax], btype="bandpass", fs=fs, output="sos")
    # Only the activity heuristic uses filtered samples. DOA uses the unaltered STFT.
    filtered = signal.sosfilt(sos, excerpt, axis=0)
    starts = np.arange(0, max(1, len(excerpt)-win+1), hop)
    # Include the end; each row records its actual time interval.
    if starts[-1]+win < len(excerpt):
        tail = starts[-1]+hop
        if len(excerpt)-tail >= args.nfft:
            starts = np.append(starts, tail)
    levels = np.array([db(np.sqrt(np.mean(filtered[s:min(s+win, len(excerpt))]**2))) for s in starts])
    floor = float(np.percentile(levels, 20))
    threshold = max(floor+args.activity_db, -120.)
    active = levels > threshold  # relative-energy heuristic, NOT speech VAD
    spectra, records, pair_rows, delays_all, coherences = [], [], [], [], []
    for k, s in enumerate(starts):
        stop = min(s+win, len(excerpt))
        frame = excerpt[s:stop]
        # One common scalar improves numerical conditioning without altering phase/ILD.
        scale = max(float(np.sqrt(np.mean(frame**2))), 1e-12)
        X = stft(frame/scale, fs, args.nfft)
        doa.locate_sources(X, freq_bins=bins)
        scores = np.array(doa.grid.values, copy=True)
        best = int(np.argmax(scores))
        prominence = float((scores[best]-np.median(scores))/max(abs(scores[best]), 1e-12))
        t0, t1 = (start+s)/fs, (start+stop)/fs
        usable = bool(active[k] and prominence >= args.min_prominence and el_deg[best] < 80)
        records.append(dict(start_s=t0, end_s=t1, center_s=(t0+t1)/2,
                            band_rms_dbfs=float(levels[k]), energy_active=bool(active[k]),
                            azimuth_candidate_deg=float(az_deg[best]),
                            abs_elevation_candidate_deg=float(el_deg[best]),
                            off_axis_from_array_normal_deg=float(90-el_deg[best]),
                            peak_srp=float(scores[best]), peak_prominence=prominence,
                            display_direction=usable))
        spectra.append(scores)
        pairs, delays, limits, coh = pair_features(X, pos, fs, args.nfft, bins, args.c)
        delays_all.append(delays)
        coherences.append(coh)
        for p, delay, limit, coherence in zip(pairs, delays, limits, coh):
            pair_rows.append(dict(center_s=(t0+t1)/2, channel_i=int(p[0])+1,
                                  channel_j=int(p[1])+1, t_i_minus_t_j_us=float(delay*1e6),
                                  physical_limit_us=float(limit*1e6),
                                  mean_magnitude_squared_coherence=float(coherence)))
        if k % 20 == 0 or k == len(starts)-1:
            print(f"SRP-PHAT {k+1}/{len(starts)} windows", flush=True)
    spectra, delays_all, coherences = map(np.asarray, (spectra, delays_all, coherences))
    times = np.array([r["center_s"] for r in records])
    write_csv(out / "directions.csv", records)
    write_csv(out / "pair_features.csv", pair_rows)
    np.savez_compressed(out / "spatial_features.npz", time_s=times, srp=spectra,
                        azimuth_deg=az_deg, abs_elevation_deg=el_deg, geometry_m=pos,
                        channel_pairs_1based=pairs+1, tdoa_seconds=delays_all,
                        coherence=coherences, energy_active=active, sample_rate=fs,
                        frequency_bins=bins)
    # Geometry, channel levels, azimuth/time, elevation/time and delay/time.
    fig, axes = plt.subplots(5, 1, figsize=(14, 17), layout="constrained")
    ax = axes[0]
    ax.scatter(pos[0]*1000, pos[1]*1000, s=80)
    for ch in range(16):
        ax.annotate(f"{ch+1:02d}", (pos[0, ch]*1000, pos[1, ch]*1000), xytext=(7, 5), textcoords="offset points")
    ax.set(xlabel="Array +X (mm); azimuth 0 deg", ylabel="Array +Y (mm); 90 deg",
           title="Acoular corrected UMA-16 channel geometry; physical orientation uncalibrated")
    ax.set_aspect("equal"); ax.grid(alpha=.25); ax.margins(.23)
    if context.get("array_pose") == "vertical":
        ax.set_title("Vertical UMA-16 (user report); XY = board plane, not the room floor; USB orientation unknown")
    axes[1].plot(start/fs+(np.arange(len(blocks))+.5)*.1, blocks, alpha=.65)
    axes[1].plot(times, levels, color="black", label=f"{args.fmin:g}-{args.fmax:g} Hz RMS (all channels)")
    axes[1].axhline(threshold, color="red", ls="--", label="Relative energy gate (not speech VAD)")
    axes[1].set(xlabel="Recording time (s)", ylabel="dBFS", title="100 ms channel RMS and analysis-band energy")
    axes[1].legend(loc="upper right")
    az_map = np.array([spectra[:, az_index == i].max(axis=1) for i in range(len(az_grid))])
    el_map = np.array([spectra[:, np.isclose(el_deg, el)].max(axis=1) for el in el_grid])
    for ax, data, grid, label in [(axes[2], az_map, az_grid, "Azimuth (deg)"),
                                  (axes[3], el_map, el_grid, "Unsigned elevation (deg)")]:
        display = data.copy(); display[:, ~active] = np.nan
        im = ax.pcolormesh(times, grid, display, shading="nearest", cmap="magma")
        fig.colorbar(im, ax=ax, label="SRP score (not probability)")
        ax.set(xlabel="Recording time (s)", ylabel=label)
    good = np.array([r["display_direction"] for r in records])
    axes[2].scatter(times[good], [r["azimuth_candidate_deg"] for r in records if r["display_direction"]],
                    s=6, color="cyan", label="Energy/prominence gate passed; not ground truth")
    axes[2].legend(loc="upper right")
    axes[2].set_title("Azimuth SRP, maximized over elevation; blank = below energy gate")
    axes[3].set_title("Elevation SRP, maximized over azimuth; +Z / -Z are indistinguishable")
    axes[3].set_ylim(0, 90)
    secondary = axes[3].secondary_yaxis("left", functions=(lambda y:90-y, lambda y:90-y))
    secondary.spines["left"].set_position(("outward", 60))
    secondary.set_ylabel("Angle from board normal (deg)")
    for i, j in [(0, 14), (0, 6), (1, 8)]:
        index = np.flatnonzero(np.all(pairs == [i, j], axis=1))[0]
        line = delays_all[:, index]*1e6
        axes[4].plot(times, np.where(active, line, np.nan), label=f"CH{i+1:02d} - CH{j+1:02d}")
    axes[4].set(xlabel="Recording time (s)", ylabel="GCC-PHAT delay (microseconds)",
                title="Selected pair delays; estimates constrained by physical spacing")
    axes[4].legend()
    for ax in axes[1:]:
        ax.set_xlim(start/fs, end/fs)
    fig.savefig(out / "spatial_overview.png", dpi=150)
    plt.close(fig)
    stats = dict(sample_rate=fs, frames=len(x), duration_seconds=len(x)/fs,
                 analyzed_start_seconds=start/fs, analyzed_end_seconds=end/fs,
                 recording_context=context,
                 raw_split_exact_verified=bool(args.verify_raw),
                 global_peak_dbfs=float(db(np.max(abs(x)))),
                 max_common_gain_for_minus3_dbfs=float(-3-db(np.max(abs(x)))),
                 geometry_file=str(Path(args.geometry).resolve()), geometry_sha256=digest(args.geometry),
                 sources=[dict(path=str(f.resolve()), sha256=digest(f)) for f in files],
                 parameters={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                 packages={p:importlib.metadata.version(p) for p in ("numpy", "scipy", "soundfile", "matplotlib", "pyroomacoustics")},
                 window_count=len(records), energy_active_windows=int(active.sum()),
                 displayed_direction_windows=int(good.sum()),
                 band_energy_p20_dbfs=floor, activity_threshold_dbfs=threshold,
                 limitations=["Energy gate is not a speech detector; prominence is not calibrated confidence.",
                              "One dominant far-field direction per window; no speaker identity or separation.",
                              "Planar array has front/back ambiguity; elevation sign and source distance unknown.",
                              "Channel geometry and physical board orientation require calibration.",
                              "A 30 cm source may violate the far-field approximation; do not infer distance from these outputs.",
                              "Longer microphone baselines can alias even below the adjacent-spacing limit."])
    if args.verify_raw:
        stats["verified_raw"] = dict(path=str(Path(args.verify_raw).resolve()), sha256=digest(args.verify_raw))
    if args.export_gain_db is not None:
        stats["listening_copy"] = export_gain(x, fs, out, args.export_gain_db)
    (out / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k:stats[k] for k in ("duration_seconds", "global_peak_dbfs", "energy_active_windows", "displayed_direction_windows")}, indent=2))
    print(f"Outputs: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="16 mono WAV directory or one 16-channel WAV")
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--geometry", type=Path, default=GEOMETRY)
    parser.add_argument("--context-json", type=Path, help="Optional user-provided setup metadata; does not assign speakers")
    parser.add_argument("--verify-raw", type=Path, help="Require exact equality to this raw 16-channel WAV")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--window", type=float, default=.5)
    parser.add_argument("--hop", type=float, default=.25)
    parser.add_argument("--nfft", type=int, default=512)
    parser.add_argument("--fmin", type=float, default=300)
    parser.add_argument("--fmax", type=float, default=3500)
    parser.add_argument("--az-step", type=int, default=5)
    parser.add_argument("--el-step", type=int, default=15)
    parser.add_argument("--c", type=float, default=343., help="Speed of sound (m/s)")
    parser.add_argument("--activity-db", type=float, default=6, help="Energy gate above recording p20; NOT VAD")
    parser.add_argument("--min-prominence", type=float, default=.15, help="Peak-vs-median heuristic, NOT confidence")
    parser.add_argument("--export-gain-db", type=float, help="Also export FLOAT WAV copies with common gain; reject clipping")
    args = parser.parse_args()
    try:
        if not all(np.isfinite(v) for v in vars(args).values() if isinstance(v, (float, int))):
            raise ValueError("Numeric parameters must be finite")
        run(args)
    except (ValueError, OSError) as e:
        parser.exit(2, f"error: {e}\n")


if __name__ == "__main__":
    main()
