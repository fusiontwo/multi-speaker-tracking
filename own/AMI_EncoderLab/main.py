"""실행은 python main.py 한 줄. 필요한 설정만 아래에서 바꾼다."""

import gc
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from preprocess.input_data import HISTORY, MICS, SR, STEP, Chunk, stream
from tools.paths import DATA_DIR, ROOT
from tools.trace_io import Trace

ENCODER = "all"  # all, spatial, acoustic, context, input
MEETING = None  # None은 동봉 샘플. 회의 전체를 받았다면 "ES2002a"
START = 66.96  # 원본 회의 기준 시작 시각(초)
CHUNKS = 3  # 1개 = 240 ms
REF_MIC = 1  # 음향 및 문맥 경로의 기준 마이크 (1~8)

DETAIL = "layers"  # layers 또는 ops (블록 내부까지)
MATCH = ""  # 전체 출력. 예: ".embedding", "spatial.block01"
FULL = False  # True이면 모든 원소 출력
SAVE = None  # 예: "outputs/run1" 지정 시에만 레이어별 NPZ 저장


def load_encoders():
    """선택한 경로의 코드와 가중치만 로드한다."""
    if ENCODER not in ("all", "input", "spatial", "acoustic", "context"):
        raise ValueError(f"지원하지 않는 ENCODER: {ENCODER}")
    models = {}
    if ENCODER in ("all", "spatial"):
        from encoder.spatial_encoder import SpatialEncoder
        from preprocess.input_data import geometry

        models["spatial"] = SpatialEncoder(geometry())
    if ENCODER in ("all", "acoustic"):
        from encoder.acoustic_encoder import AcousticEncoder

        models["acoustic"] = AcousticEncoder(ref_mic=REF_MIC)
    if ENCODER in ("all", "context"):
        from encoder.context_encoder import ContextEncoder

        models["context"] = ContextEncoder(ref_mic=REF_MIC)
    return models


def warmup(models):
    """실제 음성을 읽기 전에 CPU 연산을 준비하고 문맥 상태를 비운다."""
    silence = np.zeros((MICS, STEP), np.float32)
    dummy = Chunk(0, 0.0, silence.astype(np.int16), silence, np.zeros((MICS, HISTORY), np.float32))
    quiet = Trace(active=False, detail=DETAIL)
    for model in models.values():
        model.step(dummy, quiet)
        model.step(dummy, quiet)
    if "context" in models:
        models["context"].reset()


def encode(model, chunk):
    trace = Trace(detail=DETAIL, match=MATCH, full=FULL, save=bool(SAVE))
    vector = model.step(chunk, trace)
    return vector, trace


def process(chunk, models, pool):
    """세 경로는 같은 PCM 청크만 공유한다. 다른 경로의 결과를 입력으로 받지 않는다."""
    jobs = {name: pool.submit(encode, model, chunk) for name, model in models.items()}
    print(f"\n◆ chunk {chunk.index + 1:03d} | {chunk.start:.3f} → {chunk.end:.3f} s")
    inputs = Trace(match=MATCH, full=FULL, save=bool(SAVE))
    inputs("input.pcm_to_float", chunk.pcm, chunk.x, "8 channels × 3840 samples")
    lines, tensors = inputs.lines, inputs.tensors
    embeddings = {}
    for name, job in jobs.items():
        vector, trace = job.result()
        embeddings[name] = vector
        lines.extend(trace.lines)
        tensors.update(trace.tensors)
    if lines:
        print("\n".join(lines))
    for name, vector in embeddings.items():
        print(f"  {name} embedding {vector.shape} {inputs.values(vector)}")
    if SAVE:
        with (ROOT / SAVE / f"chunk_{chunk.index + 1:03d}.npz").open("xb") as f:
            np.savez(f, **embeddings, **tensors)
    return embeddings


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if CHUNKS < 1 or DETAIL not in ("layers", "ops"):
        raise ValueError("CHUNKS와 DETAIL 설정을 확인하세요.")
    print(f"AMI {MEETING or 'ES2002a sample'} · 8ch · {SR} Hz · {ENCODER} 준비 중", flush=True)
    if SAVE:
        (ROOT / SAVE).mkdir(parents=True, exist_ok=False)
    models = load_encoders()
    warmup(models)
    gc.collect()  # 초기화 중 쌓인 임시 객체는 입력 시작 전에 정리한다.
    chunks = stream(DATA_DIR if MEETING else None, MEETING or "ES2002a", START, CHUNKS)
    period = STEP / SR
    misses = 0
    worst = 0.0
    print("240 ms마다 입력 · 미래 청크 0개 · CPU")
    with ThreadPoolExecutor(max_workers=max(1, len(models))) as pool:
        arrival = time.perf_counter()
        for _ in range(CHUNKS):
            # WAV를 실제 속도로 재생한다. 늦어진 경우에도 청크를 건너뛰지 않는다.
            arrival += period
            time.sleep(max(0.0, arrival - time.perf_counter()))
            process(next(chunks), models, pool)
            elapsed = time.perf_counter() - arrival
            worst = max(worst, elapsed)
            misses += elapsed > period
            print(f"  응답 {elapsed * 1000:.1f} ms / 240 ms", flush=True)
    print(f"완료 · {CHUNKS}개 청크 · 최대 {worst * 1000:.1f} ms · 마감 초과 {misses}회")


if __name__ == "__main__":
    main()
