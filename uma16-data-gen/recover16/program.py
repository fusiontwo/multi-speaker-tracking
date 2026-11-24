"""Source admission and playback programs.

A source is ONE continuous conversation with one own close-talk channel per participant:
  ICSI meeting  - speech segments from the original MRT transcript (lexical / non-lexical),
  WOLF game     - speech segments from an energy VAD on the head-mounted mics (no transcript).
admit() picks the window (2700 s ICSI, 1800 s WOLF) with the most active participants (8..10), then the
most balanced speech; ICSI windows must be digit-free with < 5 s of speech from people without an own channel.

build() writes <pid>.flac per participant (mono S16 48 kHz; the exact signal played, i.e. the ground truth):
the participant's own mic, DC/50 Hz high-passed (zero phase), gated with their segments +-0.2 s (40 ms raised-cosine edges,
removes headset crosstalk), with ONE constant gain: active-speech RMS -27 dBFS (= 0 dB). The few loud events
(pops, bumps, laughs) that would then exceed -1 dBFS are turned down locally by a smooth limiter, instead of
turning the whole participant down.
Timeline: participant i's 0.5 s sync sweep at 3.0 + 0.8 i s, content from 12.0 s, the sweeps again 2 s
after the content.
"""
import hashlib
import io
import json
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import binary_closing, binary_opening, minimum_filter1d
from scipy.signal import butter, fftconvolve, oaconvolve, resample_poly, sosfilt, sosfiltfilt

ICSI = Path("/home/yereum/proj/multi-speaker/ICSI")
WOLF = Path("/home/yereum/proj/multi-speaker/wolf-dataset")
FS = 48000
PAD, TARGET_DBFS, PEAK_DBFS = 0.2, -27.0, -1.0
MARK0, MARK_STEP, CONTENT0 = 3.0, 0.8, 12.0
FR = 10  # admission frame rate (Hz)


def sweep(fs, dur=0.5, f0=300.0, f1=6000.0, level_db=-12.0):
    t = np.arange(int(dur * fs)) / fs
    k = np.log(f1 / f0)
    fade = np.minimum(1, np.minimum(t, dur - t) / 0.01)
    return np.sin(2 * np.pi * f0 * dur / k * (np.exp(t / dur * k) - 1)) * fade * 10 ** (level_db / 20)


def dbfs(x):
    return 20 * np.log10(max(float(x), 1e-12))


def limiter(y, ceil_dbfs=PEAK_DBFS):
    """Gain envelope <= 1 keeping |y * env| <= ceiling: the minimum over +-5 ms, smoothed by a 10 ms Hann window
    (every smoothed value averages minima that include the sample itself, so the ceiling holds exactly)."""
    w = np.hanning(int(0.01 * FS) + 1)
    need = np.minimum(1.0, 10 ** (ceil_dbfs / 20) / np.maximum(np.abs(y), 1e-12)).astype(np.float32)
    return 1 - oaconvolve(1 - minimum_filter1d(need, len(w)), w / w.sum(), "same")


# ------------------------------------------------------------------------------------------ sources
def icsi(meeting):
    """{pid: {audio, fs, segments [[s, e, lex]], words [[s, e, text]]}} for participants with an own close-talk
    channel, plus intervals that disqualify a window (digits task, speech not reproducible from an own channel)."""
    with zipfile.ZipFile(ICSI / "annotations/ICSI_original_transcripts.zip") as z:
        root = ET.fromstring(z.read(f"transcripts/{meeting}.mrt"))
    pre = root.find("Preamble")
    ch = {c.get("Name"): c for c in pre.find("Channels")}
    owner = {p.get("Name"): p.get("Channel") for p in pre.find("Participants")}
    shared = {c for c in owner.values() if list(owner.values()).count(c) > 1}
    own = {p: c for p, c in owner.items() if c in ch and c not in shared and ch[c].get("Mic") not in ("c2", "u3")
           and (ICSI / "Signals" / meeting / ch[c].get("AudioFile")).exists()}
    parts = {p: {"audio": str(ICSI / "Signals" / meeting / ch[c].get("AudioFile")), "fs": 16000, "segments": [],
                 "words": []} for p, c in own.items()}
    bad = []
    for s in root.find("Transcript").iter("Segment"):
        p, a, b = s.get("Participant"), float(s.get("StartTime")), float(s.get("EndTime"))
        text = " ".join("".join(s.itertext()).split())  # vocal/non-vocal sounds carry no text
        lex = bool(re.search(r"[A-Za-z0-9]", text))
        if s.get("DigitTask") == "true" or (lex and (p not in own or s.get("CloseMic") == "false"
                                                     or s.get("Channel", own.get(p)) != own.get(p))):
            bad.append([a, b])
        elif p in parts and b > a:
            parts[p]["segments"].append([a, b, lex])
            if lex:
                parts[p]["words"].append([a, b, text])
    return parts, bad


def wolf(game):
    """Head-mounted mics of a WOLF game; segments from a 10 ms energy VAD: active when > own floor + 20 dB and,
    relative to each mic's own speech level, within 3 dB of the loudest headset (else it is crosstalk);
    closed over 0.3 s gaps, >= 0.2 s long."""
    files = sorted((WOLF / game / "audio").glob(f"{game}_[A-L].wav"))
    hp = butter(2, 80, "highpass", fs=FS, output="sos")
    n = min(sf.info(f).frames for f in files) // 480
    e = np.array([10 * np.log10((sosfilt(hp, sf.read(f, frames=n * 480, dtype="float32")[0]) ** 2)
                                .reshape(n, 480).mean(1) + 1e-12) for f in files])
    r = e - np.percentile(e, 97, axis=1, keepdims=True)
    act = (e > np.percentile(e, 10, axis=1, keepdims=True) + 20) & (r > r.max(0) - 3)
    parts = {}
    for f, a in zip(files, act):
        a = binary_opening(binary_closing(a, np.ones(31)), np.ones(21))
        d = np.diff(np.concatenate([[0], a.astype(int), [0]]))
        segs = [[s / 100, t / 100, True] for s, t in zip(np.where(d == 1)[0], np.where(d == -1)[0])]
        parts[f.stem.split("_")[-1]] = {"audio": str(f), "fs": FS, "segments": segs}
    return parts, []


def admit(parts, bad, W):
    """Choose the W-second window: most active participants (8..10), then most balanced speech (entropy).
    Returns {window_s, N, balance} or None."""
    dur = min([duration(p) for p in parts.values()] or [0])
    n = int(dur * FR)

    def frames(segs):
        m = np.zeros(n + 1, bool)
        for s in segs:
            m[int(s[0] * FR):int(s[1] * FR)] = True
        return np.cumsum(np.concatenate([[0], m[:n]]))

    t0 = np.arange(0, n - int(W * FR), 10 * FR)
    sp = np.stack([(c := frames([s for s in p["segments"] if s[2]]))[t0 + int(W * FR)] - c[t0] for p in parts.values()])
    cb = frames(bad)
    ok = ((sp > 0).sum(0) >= 8) & ((sp > 0).sum(0) <= 10) & (cb[t0 + int(W * FR)] - cb[t0] <= 5 * FR)
    if not ok.any():
        return None
    p = sp / np.maximum(sp.sum(0), 1)
    ent = -(np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0)).sum(0)
    k = np.argmax(np.where(ok, (sp > 0).sum(0) * 10 + ent, -1))
    return {"window_s": [float(t0[k] / FR), float(t0[k] / FR + W)], "N": int((sp[:, k] > 0).sum()),
            "balance": round(float(ent[k]), 3)}


def rank(W=2700.0):
    """Admission of every ICSI meeting (slides 4 and 31), best first: N, then balance; failures last."""
    with zipfile.ZipFile(ICSI / "annotations/ICSI_original_transcripts.zip") as z:
        meetings = sorted(re.findall(r"transcripts/(\w+)\.mrt", " ".join(z.namelist())))
    rows = [{"meeting": m, **(admit(*icsi(m), W) or {"window_s": None, "N": 0, "balance": 0.0})}
            for m in meetings if (ICSI / "Signals" / m).exists()]
    return sorted(rows, key=lambda r: (-r["N"], -r["balance"]))


# ------------------------------------------------------------------------------------------ program
def duration(p):
    if p["audio"].endswith(".sph"):  # shorten-compressed NIST SPHERE: read the header
        return int(re.search(rb"sample_count -i (\d+)", open(p["audio"], "rb").read(1024)).group(1)) / p["fs"]
    return sf.info(p["audio"]).duration


def load(p, w0, w1):
    if p["audio"].endswith(".sph"):
        wav = subprocess.run([str(ICSI / "tools/sph2pipe-2.5/sph2pipe"), "-f", "wav", p["audio"]],
                             capture_output=True, check=True).stdout
        x, fs = sf.read(io.BytesIO(wav), dtype="float64")
        return x[int(round(w0 * fs)):int(round(w1 * fs))]
    return sf.read(p["audio"], start=int(round(w0 * p["fs"])), stop=int(round(w1 * p["fs"])), dtype="float64")[0]


def build(src, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parts, bad = icsi(src["icsi"]) if "icsi" in src else wolf(src["wolf"])
    w0, w1 = src.get("window_s") or admit(parts, bad, src["length_s"])["window_s"]
    L = w1 - w0
    act = {pid: [[max(a, w0) - w0, min(b, w1) - w0, lex] for a, b, lex in p["segments"] if b > w0 and a < w1]
           for pid, p in parts.items()}
    pids = sorted(pid for pid in parts if any(s[2] for s in act[pid]))
    n = int(round((CONTENT0 + L + 2 + MARK_STEP * len(pids) + 1.5) * FS))
    mark, h = np.round(sweep(FS) * 32767).astype(np.int16), hashlib.sha256()
    meta = {"source": src, "window_s": [w0, w1], "content_start_s": CONTENT0, "content_len_s": L, "fs": FS,
            "frames": n, "duration_s": n / FS, "participants": []}
    for i, pid in enumerate(pids):
        fs = parts[pid]["fs"]
        x = load(parts[pid], w0, w1)[:int(round(L * fs))]
        if len(x) != int(round(L * fs)):
            raise ValueError(f"{pid}: audio ends before the window")
        x = sosfiltfilt(butter(2, 50, "highpass", fs=fs, output="sos"), x - x.mean())
        own, gate = np.zeros(len(x), bool), np.zeros(len(x))
        for a, b, _ in act[pid]:
            own[int(a * fs):int(b * fs)] = True
            gate[max(0, int((a - PAD) * fs)):int((b + PAD) * fs)] = 1
        ramp = np.hanning(int(0.04 * fs))
        y = x * np.clip(fftconvolve(gate, ramp / ramp.sum(), "same"), 0, 1)
        leak = np.zeros(len(x), bool)  # others talking, this mic's gate closed: what it would have leaked
        for a, b, _ in (s for q in pids if q != pid for s in act[q]):
            leak[int(a * fs):int(b * fs)] = True
        leak &= gate == 0
        y48, own48, ch = resample_poly(y, FS, fs), np.repeat(own, FS // fs), np.zeros(n, np.int16)
        g = TARGET_DBFS - dbfs(np.sqrt(np.mean(y48[own48] ** 2)))
        for _ in range(4):  # limiting lowers a burst-dominated channel: re-aim at -27 dBFS after it
            env = limiter(y48 * 10 ** (g / 20))
            g += TARGET_DBFS - dbfs(np.sqrt(np.mean((y48 * env)[own48] ** 2)) * 10 ** (g / 20))
        env = limiter(y48 * 10 ** (g / 20))
        y48 *= env * 10 ** (g / 20)
        ch[int(CONTENT0 * FS):int(CONTENT0 * FS) + len(y48)] = np.clip(np.round(y48 * 32767), -32768, 32767)
        marks = [MARK0 + MARK_STEP * i, CONTENT0 + L + 2 + MARK_STEP * i]
        for t in marks:
            ch[int(t * FS):int(t * FS) + len(mark)] = mark
        sf.write(out / f"{pid}.flac", ch, FS, subtype="PCM_16")
        h.update(ch.tobytes())
        meta["participants"].append({"id": pid, "channel": i, "audio": parts[pid]["audio"], "gain_db": round(g, 2),
                                     "limited_ms": round(float((env < 0.989).sum()) / FS * 1e3),  # > 0.1 dB down
                                     "limit_max_db": round(dbfs(env.min()), 1),
                                     "speech_s": round(sum(b - a for a, b, lex in act[pid] if lex), 1),
                                     "crosstalk_db": round(dbfs(np.sqrt(np.mean(x[leak] ** 2))) - dbfs(np.sqrt(np.mean(x[own] ** 2))), 1)
                                     if leak.any() else None,
                                     "markers_s": marks, "segments_s": act[pid],
                                     "words_s": [[a - w0, b - w0, t] for a, b, t in parts[pid].get("words", []) if b > w0 and a < w1]})
        print(src.get("icsi") or src["wolf"], pid, round(g, 2), flush=True)
    meta["sha256"] = h.hexdigest()  # of the decoded samples, all participants in order
    (out / "program.json").write_text(json.dumps(meta, indent=1))
    return meta
