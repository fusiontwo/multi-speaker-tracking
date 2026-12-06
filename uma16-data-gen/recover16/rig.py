"""Audio hardware: Jieli USB speakers (identified by USB port path), UMA-16 capture, synchronized playback.

All speakers play from ONE aplay on an ALSA `multi` PCM, so they start together; Jieli endpoints are
USB-adaptive (host clock), so they never drift apart. A Jieli model with a shorter internal buffer starts earlier
(the "USB Composite Device" by ~47 ms): the probe measures that, and playback delays such a speaker to match.
Playback is fed from a separate mlock'ed process with a 30 s read-ahead, so page-cache stalls under memory
pressure cannot underrun aplay.
"""
import ctypes
import hashlib
import json
import os
import queue
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

UMA = "hw:CARD=UMA16v2,DEV=0"
FS_SPK, FS_MIC, N_MIC = 48000, 16000, 16
HW_VOLUME = 147  # Jieli PCM maximum raw value (-0.94 dB), identical on every speaker
PREFETCH_S = 30
RAMP_S = 0.01


def speakers():
    """Every connected Jieli speaker (any model) as {card, pcm, usb, model}, sorted by USB port path."""
    out = []
    for d in Path("/proc/asound").glob("card[0-9]*"):
        f = d / "stream0"
        head = f.read_text().splitlines()[0] if f.exists() else ""
        if head.startswith("Jieli Technology "):
            cid = (d / "id").read_text().strip()
            usb = re.search(r"at usb-[0-9a-f:.]+-([0-9.]+),", head).group(1)
            out.append({"card": int(d.name[4:]), "pcm": f"hw:CARD={cid},DEV=0", "usb": usb,
                        "model": head.split(" at usb-")[0].removeprefix("Jieli Technology ")})
    return sorted(out, key=lambda s: [int(p) for p in s["usb"].split(".")])


def uma_ready():
    """UMA-16 enumerated and its capture device openable by this user."""
    d = next((d for d in Path("/proc/asound").glob("card[0-9]*") if (d / "id").read_text().strip() == "UMA16v2"), None)
    return d is not None and os.access(f"/dev/snd/pcmC{d.name[4:]}D0c", os.R_OK | os.W_OK)


def prepare(spk):
    """Take the rig away from PipeWire and set every speaker to the same unmuted hardware volume.
    Returns the problems found (empty list = ready)."""
    cards = subprocess.run(["pactl", "list", "short", "cards"], capture_output=True, text=True).stdout
    for name in (l.split("\t")[1] for l in cards.splitlines()):
        if "UMA16" in name or "Jieli" in name:
            subprocess.run(["pactl", "set-card-profile", name, "off"], capture_output=True)
    problems = []
    for s in spk:
        subprocess.run(["amixer", "-q", "-c", str(s["card"]), "sset", "PCM", str(HW_VOLUME), "unmute"], capture_output=True)
        st = subprocess.run(["amixer", "-c", str(s["card"]), "sget", "PCM"], capture_output=True, text=True).stdout
        if st.count(f"Playback {HW_VOLUME} [") != 2 or "[off]" in st:
            problems.append(f"mixer not set on speaker {s['usb']}")
    return problems


def alsa_conf(path, spk):
    """ALSA config with pcm `ring`: channels 2i, 2i+1 = speaker i (L, R)."""
    lines = ["</usr/share/alsa/alsa.conf>", "pcm.ring {", "  type multi"]
    lines += [f'  slaves.s{i}.pcm "{s["pcm"]}"\n  slaves.s{i}.channels 2' for i, s in enumerate(spk)]
    lines += [f"  bindings.{2 * i + c}.slave s{i}\n  bindings.{2 * i + c}.channel {c}"
              for i in range(len(spk)) for c in (0, 1)]
    Path(path).write_text("\n".join(lines + ["}", ""]))


def record(wav, chunk_s=300):
    """Start continuous UMA-16 capture (raw hw, 16 kHz, 16 ch, S32_LE) into sample-exact chunks: <wav> while
    shorter than chunk_s, else <wav>-01.wav, -02.wav, ... Stop with stop(). Returns (process, spawn time)."""
    with open(Path(wav).with_suffix(".log"), "w") as log:
        p = subprocess.Popen(["arecord", "-q", "-D", UMA, "-f", "S32_LE", "-r", str(FS_MIC), "-c", str(N_MIC),
                              "--buffer-time=2000000", f"--max-file-time={chunk_s}", "-t", "wav", str(wav)],
                             stderr=log, stdin=subprocess.DEVNULL)
    return p, time.monotonic()


def stop(p):
    p.send_signal(2)
    p.wait(timeout=15)


def wav_header(frames):
    """The 44-byte header arecord writes for a capture chunk of `frames` frames."""
    n = frames * 4 * N_MIC
    return (b"RIFF" + struct.pack("<I", 36 + n) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, N_MIC, FS_MIC, 4 * N_MIC * FS_MIC, 4 * N_MIC, 32)
            + b"data" + struct.pack("<I", n))


def samples(wv):
    """The raw S32_LE samples of a WavPack capture chunk, streamed in 16 MB blocks."""
    with subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(wv), "-f", "s32le", "-"], stdout=subprocess.PIPE) as p:
        yield from iter(lambda: p.stdout.read(1 << 24), b"")
    if p.returncode:
        raise RuntimeError(f"ffmpeg could not decode {wv}")


def play(spec, *, timeout=None):
    """Play in a child process that locks its memory. spec: conf, inputs (one mono 48 kHz S16 file per ring
    speaker), gains {ring index: [[t0, t1, dB], ...]} in program seconds, delays {ring index: frames} (silence
    before that speaker's input, to line up a speaker that starts early).
    Returns aplay rc/stderr, spawn/end monotonic time, program frames played (the delay tail not counted)
    and SHA-256 of the exact stream played."""
    r = subprocess.run([sys.executable, __file__, json.dumps(spec)], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        return {"aplay_rc": -1, "aplay_stderr": r.stderr[-2000:]}
    return json.loads(r.stdout)


def gain(t, spans):
    """Linear gain at sample times t from [[t0, t1, dB]] spans, with 10 ms dB ramps at the edges."""
    db = np.zeros_like(t)
    for t0, t1, d in spans:
        if t0 - RAMP_S < t[-1] and t1 + RAMP_S > t[0]:
            db += d * np.clip(np.minimum(t - t0, t1 - t) / RAMP_S + 0.5, 0, 1)
    return 10 ** (db / 20)


def _feed(spec):
    import soundfile as sf
    locked = ctypes.CDLL("libc.so.6").mlockall(3) == 0  # MCL_CURRENT | MCL_FUTURE: no page faults while playing
    gains = {int(k): v for k, v in spec.get("gains", {}).items()}
    delays = [int(spec.get("delays", {}).get(str(j), 0)) for j in range(len(spec["inputs"]))]
    q = queue.Queue(maxsize=PREFETCH_S)

    def reader():
        fs, i = [sf.SoundFile(f) for f in spec["inputs"]], 0
        pending = [np.zeros(d, np.int16) for d in delays]
        while True:
            cols = []
            for j, f in enumerate(fs):
                x = np.concatenate([pending[j], f.read(max(0, FS_SPK - len(pending[j])), dtype="int16")])
                cols.append(x[:FS_SPK])
                pending[j] = x[FS_SPK:]
            if not (n := max(len(c) for c in cols)):
                break
            q.put((i, np.stack([np.pad(c, (0, n - len(c))) for c in cols], 1)))
            i += n
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    cmd = ["aplay", "-q", "-D", "ring", "-t", "raw", "-f", "S16_LE", "-r", str(FS_SPK), "-c", str(2 * len(spec["inputs"])),
           "--buffer-time=2000000", "--period-time=50000"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                         env={**os.environ, "ALSA_CONFIG_PATH": spec["conf"]})
    t0, h, frames = time.monotonic(), hashlib.sha256(), 0
    while (item := q.get()) is not None:
        i, a = item
        y = a
        for j, spans in gains.items():
            g = gain((i - delays[j] + np.arange(len(a))) / FS_SPK, spans)
            y[:, j] = np.clip(np.round(y[:, j] * g), -32768, 32767)
        b = np.repeat(y, 2, axis=1).tobytes()
        h.update(b)
        try:
            p.stdin.write(b)
        except BrokenPipeError:
            break
        frames += len(a)
    try:
        p.stdin.close()
    except BrokenPipeError:
        pass
    rc = p.wait()
    print(json.dumps({"aplay_rc": rc, "aplay_stderr": p.stderr.read().decode(errors="replace").strip(),
                      "spawn_mono": t0, "end_mono": time.monotonic(), "frames": max(0, frames - max(delays, default=0)),
                      "stream_sha256": h.hexdigest(), "mlockall": locked}))


if __name__ == "__main__":
    _feed(json.loads(sys.argv[1]))
