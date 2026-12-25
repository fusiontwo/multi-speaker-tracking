"""Eight-channel input for Multi-Talker-SD, Idiap WOLF and local recordings."""

import hashlib
import time
import wave
from dataclasses import dataclass
from urllib.request import urlopen

import numpy as np
import torch

from preprocess import arrays, wolf
from tools.paths import DATA_DIR

SR, MICS, STEP, HISTORY = 16000, 8, 3840, 353
BASE = "https://huggingface.co/datasets/yihao005/Multi-Talker-SD/resolve/"
REV = "be2d372003fd880ac80a34aca41ce848ec6d2eed"
DATA = DATA_DIR / "mtsd"
SESSIONS = {
    "01_00015_dis": (
        618043180,
        "f1c1ed3a34c996af9946e1d656e83a3b7521dcbfbb2397b1d26ee7681268dd87",
    ),
    "01_00007_pre": (
        707014700,
        "62059f1be25f92740dc737e523f3e360cfa9f86016ecb298ec550c46c2b65702",
    ),
}

DATASETS = {"mtsd": tuple(SESSIONS), "wolf": wolf.SESSIONS, "local": ("local",)}
DEFAULT_MEETINGS = {"mtsd": tuple(SESSIONS), "wolf": ("wolf_4",), "local": ("local",)}


for dataset, session in arrays.SAMPLES.items():
    DATASETS[dataset] = DEFAULT_MEETINGS[dataset] = (session,)


def geometry(meeting):
    if meeting in arrays.CORPUS:
        return arrays.coordinates(arrays.CORPUS[meeting])
    if meeting == "local":
        xyz = np.loadtxt(
            DATA_DIR / "local" / "xyz.csv", delimiter=",", dtype=np.float32
        )
    elif meeting in wolf.SESSIONS:
        xyz = wolf.array_positions()
    elif meeting in SESSIONS:
        # Upstream config/noise/config.yaml, random_linear_array(phi=pi/2).
        y = np.cumsum([0, 0.15, 0.10, 0.05, 0.20, 0.05, 0.10, 0.15])
        xyz = np.zeros((8, 3), np.float32)
        xyz[:, 1] = y - y.mean()
    else:
        raise ValueError(f"Unknown recording: {meeting}")
    if (
        xyz.shape != (8, 3)
        or not np.isfinite(xyz).all()
        or len(np.unique(xyz, axis=0)) != 8
    ):
        raise ValueError("Expected 8 distinct microphone positions, x,y,z in meters")
    xyz = xyz - xyz.mean(0)
    return xyz


def checked(file, size, digest):
    if not file.is_file() or file.stat().st_size != size:
        return False
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def prepare_audio(meeting):
    if meeting in arrays.CORPUS:
        return arrays.prepare(meeting)
    if meeting in wolf.SESSIONS:
        return wolf.prepare(meeting)
    if meeting == "local":
        return DATA_DIR / "local" / "array.wav"
    size, digest = SESSIONS[meeting]
    file = DATA / f"{meeting}_array_2.wav"
    if file.exists():
        if checked(file, size, digest):
            return file
        raise ValueError(f"Invalid file, move it before retrying: {file}")
    previous = (
        DATA_DIR.parent.parent / "Array8_EncoderLab" / "data" / "mtsd" / file.name
    )
    if checked(previous, size, digest):
        print(f"Reusing {previous}", flush=True)
        return previous
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".wav.part")
    for i in range(4):
        version = (REV, "main")[i % 2]
        url = f"{BASE}{version}/test/multichannel-wavs/noisy/{file.name}"
        try:
            print(
                f"Downloading {file.name} ({size / 1e6:.0f} MB), attempt {i + 1}",
                flush=True,
            )
            with urlopen(url, timeout=180) as src, tmp.open("wb") as dst:
                last = 0
                while block := src.read(1024 * 1024):
                    dst.write(block)
                    pct = int(100 * dst.tell() / size)
                    if pct >= last + 10:
                        print(f"{file.name} {pct}%", flush=True)
                        last = pct
            if not checked(tmp, size, digest):
                raise ValueError("Size or SHA256 mismatch")
            tmp.replace(file)
            return file
        except (OSError, ValueError) as exc:
            print(f"Download failed: {exc}", flush=True)
            tmp.unlink(missing_ok=True)
            if i == 3:
                raise
            time.sleep(2**i)


@dataclass
class Chunk:
    index: int
    start: float
    pcm: torch.Tensor
    x: torch.Tensor
    past: torch.Tensor

    @property
    def end(self):
        return self.start + STEP / SR


def duration(path, channels=MICS):
    with wave.open(str(path), "rb") as w:
        if (
            w.getframerate() != SR
            or w.getnchannels() != channels
            or w.getsampwidth() not in (2, 4)
        ):
            raise ValueError(f"{path}: expected {channels}ch, 16kHz PCM16/32")
        return w.getnframes()


def stream(path, start, count, device, channels=MICS):
    with wave.open(str(path), "rb") as w:
        w.setpos(round(start * SR))
        width = w.getsampwidth()
        past = torch.zeros((channels, HISTORY), device=device)
        for i in range(count):
            pcm = (
                np.frombuffer(w.readframes(STEP), f"<i{width}")
                .reshape(-1, channels)
                .T.copy()
            )
            if pcm.shape[1] != STEP:
                raise EOFError("Truncated multichannel WAV")
            pcm = torch.from_numpy(pcm).to(device)
            x = pcm.float() / float(2 ** (8 * width - 1))
            yield Chunk(i, start + i * STEP / SR, pcm, x, past)
            past = x[:, -HISTORY:].clone()
