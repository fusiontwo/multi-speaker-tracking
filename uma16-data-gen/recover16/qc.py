"""Checks: speaker probe (audible, direction -> S-slot), per-episode sync-marker QC, night summary."""
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, fftconvolve, sosfilt

from . import features, rig
from .program import sweep

FS, C, R_SPK = rig.FS_MIC, 343.0, 0.30
# miniDSP UMA-16 mic positions (Acoular xml, x/y in m, mics 1..16), centred
POS = np.array([[.021, -.063], [.063, -.063], [.021, -.021], [.063, -.021], [.021, .021], [.063, .021], [.021, .063],
                [.063, .063], [-.063, .063], [-.021, .063], [-.063, .021], [-.021, .021], [-.063, -.021],
                [-.021, -.021], [-.063, -.063], [-.021, -.063]])
POS -= POS.mean(0)
REF = sweep(FS)
PROBE_T0, PROBE_STEP = 2.0, 1.6
EARLY_MS = 5  # a speaker starting this much before the others' median gets delayed by its lead


def db(p):
    return 10 * np.log10(np.maximum(p, 1e-20))


class Capture:
    """The chunk files of one capture (uma16.wav, or uma16-01.wav ... once arecord split it), read as one
    continuous 16-channel stream."""

    def __init__(self, d):
        self.files = sorted(Path(d).glob("uma16*.wav"))
        self.frames = [sf.info(f).frames for f in self.files]
        self.first = np.cumsum([0] + self.frames)

    def read(self, a, b):
        out = []
        for f, lo, n in zip(self.files, self.first, self.frames):
            s, e = max(a, lo), min(b, lo + n)
            if e > s:
                out.append(sf.read(f, start=s - lo, stop=e - lo, dtype="float64", always_2d=True)[0])
        return np.concatenate(out) if out else np.zeros((0, 16))


def azimuth(seg, fmin=300, fmax=3500, nfft=1024):
    """SRP-PHAT azimuth (deg, UMA frame) of a source on the r = 0.30 m speaker ring."""
    win = np.hanning(nfft)[:, None]
    X = np.fft.rfft(np.stack([seg[i:i + nfft] * win for i in range(0, len(seg) - nfft, nfft // 2)]), axis=1)
    f = np.fft.rfftfreq(nfft, 1 / FS)
    X, f = X[:, (f >= fmin) & (f <= fmax)], f[(f >= fmin) & (f <= fmax)]
    R = np.einsum("tfm,tfn->fmn", X, X.conj())
    R /= np.maximum(np.abs(R), 1e-20)
    az = np.deg2rad(np.arange(360))
    tau = np.linalg.norm(R_SPK * np.stack([np.cos(az), np.sin(az)], 1)[:, None] - POS[None], axis=2) / C
    A = np.exp(-2j * np.pi * f[None, :, None] * tau[:, None, :])
    return int(np.argmax(np.einsum("afm,fmn,afn->a", A.conj(), R, A).real))


def angdiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def find(cap, origin, times, lag_lo, lag_hi, tol=0.03):
    """Sweeps expected at capture frame origin + lag + times*FS for one unknown lag in [lag_lo, lag_hi] s:
    find the lag by comb matched filtering, then refine each sweep within +-tol s."""
    times = np.asarray(times, float)
    origin, times = origin + int(times.min() * FS), times - times.min()
    a = max(0, origin + int(lag_lo * FS))
    x = cap.read(a, origin + int((lag_hi + times.max() + 1) * FS))
    cc = np.abs(fftconvolve(x.mean(1), REF[::-1], "valid"))
    T, idx = int(tol * FS), (times * FS).astype(int)
    pooled = maximum_filter1d(cc, 2 * T + 1)
    lags = np.arange(len(cc) - idx.max())
    lag = lags[np.argmax(pooled[lags[:, None] + idx[None]].sum(1))]
    med, out = np.median(cc), []
    for i in idx:
        lo = max(0, lag + i - T)
        j = lo + int(np.argmax(cc[lo:lag + i + T + 1]))
        seg = x[j:j + len(REF)]
        out.append({"frame": int(a + j), "peak_ratio": round(float(cc[j] / med), 1), "az": azimuth(seg),
                    "level_db": round(float(db((seg ** 2).mean())), 2)})
    return out


def probe(d, spk, az0):
    """Each connected speaker in turn: sweep + band noise. Measures audibility, direction (-> S-slot by the
    36-degree ring, S01 at az0 in the UMA frame), start offset (-> playback delay of an early speaker), mic health
    and the feature calibration. Writes probe.json."""
    if not spk:
        raise RuntimeError("no Jieli playback speakers detected")
    d.mkdir(parents=True)
    n, fs = len(spk), rig.FS_SPK
    sw, i = sweep(fs), np.arange(int(0.8 * fs))
    noise = sosfilt(butter(4, [200, 6000], "bandpass", fs=fs, output="sos"), np.random.default_rng(0).standard_normal(len(i)))
    noise *= 10 ** (-15 / 20) / noise.std() * np.minimum(1, np.minimum(i, len(i) - i) / (0.01 * fs))
    inputs = [d / f"probe{k}.flac" for k in range(n)]
    for k, f in enumerate(inputs):
        x, t = np.zeros(int((PROBE_T0 + PROBE_STEP * n + 1) * fs)), int((PROBE_T0 + PROBE_STEP * k) * fs)
        x[t:t + len(sw)], x[t + int(0.6 * fs):t + int(0.6 * fs) + len(i)] = sw, noise
        sf.write(f, np.round(x * 32767).astype(np.int16), fs)
    rig.alsa_conf(d / "ring.conf", spk)
    rec, t_rec = rig.record(d / "uma16.wav", chunk_s=3600)
    try:
        time.sleep(1.5)
        res = rig.play({"conf": str(d / "ring.conf"), "inputs": [str(f) for f in inputs]},
                       timeout=PROBE_T0 + PROBE_STEP * n + 30)
        time.sleep(1.0)
    finally:
        rig.stop(rec)
    for f in inputs:
        f.unlink()
    cap, problems = Capture(d), []
    if res["aplay_rc"] != 0 or res["aplay_stderr"]:
        problems.append(f"aplay: {res}")
    ev = find(cap, int((res.get("spawn_mono", t_rec) - t_rec) * FS), PROBE_T0 + PROBE_STEP * np.arange(n), -0.5, 3.5, tol=0.1)
    lat = np.array([e["frame"] - k * PROBE_STEP * FS for k, e in enumerate(ev)])
    offset_ms = (lat - np.median(lat)) / FS * 1e3
    t0 = ev[0]["frame"] - int(PROBE_T0 * FS)
    idle = cap.read(t0 + int(0.3 * FS), t0 + int(1.7 * FS))
    idle_db = db((idle ** 2).mean(0))
    band = lambda seg: (np.abs(features.stft(seg.astype(np.float32))[0]) ** 2).mean((0, 1))  # noqa: E731
    rows, gains = [], []
    for s, e, off in zip(spk, ev, offset_ms):
        seg = cap.read(e["frame"] + int(0.7 * FS), e["frame"] + int(1.3 * FS))
        az = azimuth(seg)
        k = round(((az0 - az) % 360) / 36) % 10
        rows.append({**s, "slot": f"S{k + 1:02d}", "az": az, "az_err": angdiff(az, az0 - 36 * k),
                     "snr_db": round(float(db((seg ** 2).mean()) - db((idle ** 2).mean())), 1),
                     "sweep_peak_ratio": e["peak_ratio"], "start_offset_ms": round(float(off), 2),
                     "delay_frames": int(round(-off * rig.FS_SPK / 1e3)) if off < -EARLY_MS else 0})
        gains.append(db(band(seg)))
    g = np.mean(gains, 0)
    for r in rows:
        if r["snr_db"] < 20 or r["az_err"] > 15 or r["sweep_peak_ratio"] < 20:
            problems.append(f"speaker {r['usb']} -> {r['slot']}: snr {r['snr_db']} dB, az err {r['az_err']} deg")
        if r["start_offset_ms"] > EARLY_MS:  # only an early speaker can be lined up (by delaying it)
            problems.append(f"speaker {r['usb']} -> {r['slot']} starts {r['start_offset_ms']} ms after the others")
    dup = {r["slot"] for r in rows if sum(q["slot"] == r["slot"] for q in rows) > 1}
    if dup:
        problems.append(f"two speakers in one slot: {sorted(dup)}")
    if not (np.all(idle_db > -100) and np.all(idle_db < -50)):
        problems.append(f"UMA-16 idle level out of range: {np.round(idle_db, 1).tolist()}")
    peak = max(float(np.abs(cap.read(0, cap.first[-1])).max()), 1e-9)
    if peak > 0.99:
        problems.append("UMA-16 clipping")
    if "overrun" in (d / "uma16.log").read_text():
        problems.append("UMA-16 overrun")
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "speakers": rows, "problems": problems,
           "idle_dbfs": np.round(idle_db, 1).tolist(), "peak_dbfs": round(20 * np.log10(peak), 1),
           "slot_az": {f"S{k + 1:02d}": (az0 - 36 * k) % 360 for k in range(10)} | {r["slot"]: r["az"] for r in rows},
           "mic_gain_db": np.round(g - g.mean(), 3).tolist(), "idle_band_db": round(float(db(band(idle).mean())), 2)}
    (d / "probe.json").write_text(json.dumps(out, indent=1))
    return out


def episode(ep, prog, slot_az):
    """Sync-marker QC of one episode: every speaker's audible start/end sweep found at its direction, start
    spread, playback-vs-capture clock drift, capture overruns and dead mics."""
    meta = json.loads((ep / "episode.json").read_text())
    cap, P, issues = Capture(ep), {p["id"]: p for p in prog["participants"]}, []
    ring = [(s, p, rig.gain(np.array(P[p]["markers_s"]), meta["gains"].get(str(k), []))) for k, (s, p, _) in enumerate(meta["ring"])]
    audible = [(s, p, P[p]["markers_s"], g > 1e-3) for s, p, g in ring]  # a muted slot plays no sweep
    st_ = [(s, p, m[0]) for s, p, m, on in audible if on[0]]
    st = find(cap, int((meta["play"]["spawn_mono"] - meta["rec_mono"]) * FS), [t for *_, t in st_], -0.5, 3.5)
    zero = int(np.median([e["frame"] - t * FS for e, (*_, t) in zip(st, st_)]))  # capture frame of program t=0
    full = meta["play"].get("frames") == prog["frames"]
    en_ = [(s, p, m[1]) for s, p, m, on in audible if on[1] and full]
    en = find(cap, zero, [t for *_, t in en_], -0.3, 0.3) if en_ else []
    rows = {s: {"slot": s, "participant": p} for s, p, _ in ring}
    for key, ev, lst in (("start", st, st_), ("end", en, en_)):
        for e, (s, p, t) in zip(ev, lst):
            rows[s][key] = e
            rows[s][f"{key}_latency_ms"] = round((e["frame"] - zero) / FS * 1e3 - t * 1e3, 2)
            if e["peak_ratio"] < 20 or angdiff(e["az"], slot_az[s]) > 15:
                issues.append(f"{s} {key} sweep weak or from the wrong direction: {e}")
    for r in rows.values():
        if "start" in r and "end" in r:
            p = P[r["participant"]]["markers_s"]
            r["drift_ppm"] = round(((r["end"]["frame"] - r["start"]["frame"]) / FS / (p[1] - p[0]) - 1) * 1e6, 1)
    lat = [r["start_latency_ms"] for r in rows.values() if "start_latency_ms" in r]
    spread = max(lat) - min(lat)
    if spread > 10:
        issues.append(f"start spread {spread:.1f} ms")
    if meta["play"].get("frames") != prog["frames"]:
        issues.append("playback incomplete")
    overruns = (ep / "uma16.log").read_text().count("overrun")
    if overruns:
        issues.append(f"{overruns} capture overruns")
    for f, lo, n in zip(cap.files, cap.first, cap.frames):
        lvl = db((cap.read(lo + n // 2 - 5 * FS, lo + n // 2 + 5 * FS) ** 2).mean(0))
        if (bad := np.where(lvl < np.median(lvl) - 10)[0] + 1).size:
            issues.append(f"{f.name}: dead/low mics {bad.tolist()}")
    qc = {"verdict": "pass" if not issues else "check", "issues": issues, "start_spread_ms": round(spread, 2),
          "content_start_frame": zero + int(prog["content_start_s"] * FS), "capture_frames": int(cap.first[-1]),
          "slots": list(rows.values())}
    (ep / "qc.json").write_text(json.dumps(qc, indent=1))
    return qc


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def summary(nd):
    """manifest.json (WAV/H5 hashes, episode status, usable pairs, A/B repeatability) and SUMMARY.md."""
    eps = {}
    for ep in sorted((nd / "episodes").iterdir()):
        m = json.loads((ep / "episode.json").read_text())
        q = json.loads((ep / "qc.json").read_text()) if (ep / "qc.json").exists() else None
        chunk_issues = []  # slides 12 and 30: clipping, capture dropouts, feature ranges
        for f in sorted((ep / "features").glob("*.h5")):
            with h5py.File(f) as h:
                a = h.attrs
                if a["wav_peak_dbfs"] > -0.1 or a["wav_zero_blocks_10ms"] or a["features_out_of_range"]:
                    chunk_issues.append(f"{f.stem}: peak {a['wav_peak_dbfs']} dBFS, zero 10-ms blocks "
                                        f"{a['wav_zero_blocks_10ms']}, features out of range {a['features_out_of_range']}")
        eps[ep.name] = {"status": m["status"], "qc": q and {k: q[k] for k in ("verdict", "issues", "start_spread_ms")},
                        "chunk_issues": chunk_issues, "stream_sha256": m.get("play", {}).get("stream_sha256"),
                        "started": m["started"], "files": {str(f.relative_to(ep)): sha256(f) for f in
                                                           sorted(ep.glob("uma16*.wav")) + sorted(ep.glob("features/*.h5"))}}
    pairs = []
    for k in sorted({int(n[1:]) for n in eps}):
        a, b = eps.get(f"A{k}"), eps.get(f"B{k}")
        ok = all(e and e["status"] == "recorded" and e["qc"] and e["qc"]["verdict"] == "pass" and not e["chunk_issues"]
                 for e in (a, b))
        pr = {"pair": k, "usable": ok}
        if ok:
            qa, qb = ({r["slot"]: r for r in json.loads((nd / "episodes" / f"{c}{k}" / "qc.json").read_text())["slots"]
                       if "start" in r} for c in "AB")
            pr["level_diff_db"] = {s: round(qb[s]["start"]["level_db"] - qa[s]["start"]["level_db"], 2) for s in qa if s in qb}
            pr["latency_diff_ms"] = {s: round(qb[s]["start_latency_ms"] - qa[s]["start_latency_ms"], 2) for s in qa if s in qb}
        pairs.append(pr)
    streams = {c: {e["stream_sha256"] for n, e in eps.items() if n[0] == c and e["status"] == "recorded"} for c in "AB"}
    identical = all(len(v) <= 1 for v in streams.values())
    if identical and not all(streams.values()):
        identical = None
    man = {"night": nd.name, "episodes": eps, "pairs": pairs,  # every A (and every B) must have played the same stream
           "identical_streams_per_condition": identical}
    (nd / "manifest.json").write_text(json.dumps(man, indent=1))
    lines = [f"# {nd.name}", "", f"- identical streams per condition: {identical if identical is not None else 'insufficient recordings'}"] + [
        f"- {n}: {e['status']}, QC {e['qc'] and e['qc']['verdict']} {e['qc'] and e['qc']['issues'] or ''} {e['chunk_issues'] or ''}"
        for n, e in eps.items()]
    lines += [f"- pair {p['pair']}: {'USABLE' if p['usable'] else 'quarantined'} "
              f"{p.get('level_diff_db', '')} {p.get('latency_diff_ms', '')}" for p in pairs]
    (nd / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return man
