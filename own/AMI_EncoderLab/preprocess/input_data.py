"""AMI Array1만 사용한다. 한 번에 도착한 240 ms와 과거 353샘플을 반환한다."""

import wave
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.paths import SAMPLE_DIR, DATA_DIR
from preprocess.splits import split_of, partitions

SR, MICS, STEP = 16000, 8, 3840
HISTORY = 353  # 23*160 + 512 - 3840 + pre-emphasis용 직전 한 샘플
CLIPS = {"ES2002a": 64.8, "ES2011a": 72.0}


def geometry(csv=None):
    """배열 로컬 좌표. 실제 방위각이 필요하면 검증한 채널 순서의 CSV로 교체한다."""
    if csv:
        xyz = np.loadtxt(csv, delimiter=",", dtype=np.float32)
    else:
        phi = np.arange(MICS) * np.pi / 4
        xyz = 0.10 * np.stack([np.cos(phi), np.sin(phi), np.zeros(MICS)], 1)
    if xyz.shape != (MICS, 3) or not np.isfinite(xyz).all():
        raise ValueError("좌표 CSV에는 헤더 없이 x,y,z(미터) 8행이 필요합니다.")
    return xyz.astype(np.float32)


def paths(folder=None, meeting="ES2002a"):
    if folder is None:
        if meeting not in CLIPS:
            raise ValueError("다른 회의의 데이터 폴더를 지정하세요.")
        return [SAMPLE_DIR / f"{meeting}.Array1.wav"], CLIPS[meeting]
    root = Path(folder)
    name = f"{meeting}.Array1"
    for d in [
        root / split_of(meeting) / meeting / "audio",
        root / meeting / "audio",
        root / "amicorpus" / meeting / "audio",
        root / meeting,
        root,
    ]:
        if (d / f"{name}.wav").is_file():
            return [d / f"{name}.wav"], 0.0
        files = [d / f"{name}-{i:02d}.wav" for i in range(1, MICS + 1)]
        if all(f.is_file() for f in files):
            return files, 0.0
    raise FileNotFoundError(
        f"{meeting} Array1-01..08.wav 또는 Array1.wav(8ch) 세트를 찾지 못했습니다."
    )


@dataclass
class Chunk:
    index: int
    start: float
    pcm: np.ndarray  # [C,3840] signed integer
    x: np.ndarray  # [C,3840] float32
    past: np.ndarray  # [C,353] float32

    @property
    def end(self):
        return self.start + STEP / SR


def stream(folder=None, meeting="ES2002a", start=66.96, chunks=3):
    """청크마다 파일을 순차로 읽는다. 임의 시각에서 시작하면 과거를 0으로 초기화한다."""
    files, offset = paths(folder, meeting)
    start_sample = round((start - offset) * SR)
    with ExitStack() as scope:
        readers = [scope.enter_context(wave.open(str(p), "rb")) for p in files]
        specs = {
            (
                reader.getframerate(),
                reader.getnchannels(),
                reader.getsampwidth(),
                reader.getnframes(),
            )
            for reader in readers
        }
        if len(specs) != 1:
            raise ValueError(
                "8개 채널의 길이 또는 형식이 다릅니다. 동기화를 먼저 확인하세요."
            )
        rate, channels, width, length = specs.pop()
        if rate != SR or channels * len(readers) != MICS or width not in (2, 4):
            raise ValueError("AMI 16 kHz, 8채널 정수 PCM16/32만 지원합니다.")
        if start_sample < 0 or chunks < 1 or start_sample + chunks * STEP > length:
            raise ValueError(
                f"완전한 청크만 입력합니다. 파일 범위 {offset:.3f}~{offset + length / SR:.3f}초"
            )
        for reader in readers:
            reader.setpos(start_sample)
        history = np.zeros((MICS, HISTORY), np.float32)
        for i in range(chunks):
            raw = [
                np.frombuffer(reader.readframes(STEP), dtype=f"<i{width}").reshape(
                    -1, channels
                )
                for reader in readers
            ]
            if any(len(v) != STEP for v in raw):
                raise EOFError("WAV가 헤더에 적힌 길이보다 짧습니다.")
            pcm = np.ascontiguousarray(np.concatenate(raw, 1).T)
            # 녹음 전체 통계나 채널별 gain 보정은 쓰지 않는다.
            x = pcm.astype(np.float32) / np.float32(2 ** (8 * width - 1))
            chunk = Chunk(i, offset + (start_sample + i * STEP) / SR, pcm, x, history)
            history = x[:, -HISTORY:].copy()
            yield chunk


def split_streams(split):
    """Yield a fresh generator per recording, in manifest order. No random chunk split."""
    for meeting, seconds in partitions()[split].items():
        files, _ = paths(DATA_DIR, meeting)
        with wave.open(str(files[0]), "rb") as reader:
            samples = reader.getnframes()
        if abs(samples / SR - seconds) > 0.24:
            raise ValueError(f"Check duration of {meeting} against the UEM")
        yield meeting, stream(DATA_DIR, meeting, 0.0, samples // STEP)
