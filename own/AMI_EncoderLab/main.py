"""AMI Array1 실습. python main.py --encoder input 으로 시작한다."""

import argparse
import os
from pathlib import Path

import numpy as np

from preprocess.input_data import geometry, reference, stream
from tools.paths import DATA_DIR, SAMPLE_DIR
from tools.trace_io import Trace


def parse(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--encoder",
        choices=["input", "spatial", "acoustic", "context", "all"],
        default="input",
        help="표시할 경로",
    )
    p.add_argument("--data-root", type=Path, help="외부 AMI 데이터 폴더")
    p.add_argument("--meeting", help="data/에 받은 회의 ID. 생략하면 동봉 샘플 사용")
    p.add_argument("--start", type=float, help="회의 시작 기준 초. 동봉 샘플 기본 66.96, 외부 0")
    p.add_argument("--chunks", type=int, default=3, help="240 ms 단위 개수")
    p.add_argument("--xyz", type=Path, help="x,y,z 단위 m, 8행 CSV")
    p.add_argument("--ref-mic", type=int, choices=range(1, 9), default=1)
    p.add_argument("--rttm", type=Path, help="모델 입력에 포함하지 않는 발화 시각 주석")
    p.add_argument("--diarization-model", type=Path, help="로컬 HF checkpoint 디렉터리")
    p.add_argument("--offline", action="store_true", help="모델 다운로드 금지")
    p.add_argument(
        "--detail", choices=["layers", "ops"], default="layers", help="ops로 Q/K/V와 FFN까지 추적"
    )
    p.add_argument("--preview", type=int, default=6, help="미리 볼 숫자 개수")
    p.add_argument(
        "--full", action="store_true", help="선택한 모든 입력과 출력 텐서의 모든 원소를 출력"
    )
    p.add_argument("--match", default="", help="레이어 이름의 일부. 예: block01")
    p.add_argument(
        "--show-chunk", type=int, nargs="+", help="1부터 세는 출력 청크. 앞 청크는 계속 연산"
    )
    p.add_argument("--pause", action="store_true", help="텐서별 Enter 대기")
    p.add_argument("--save", type=Path, help="청크별 npz와 index.jsonl을 저장하는 새 디렉터리")
    args = p.parse_args(argv)
    if (
        args.chunks < 1
        or args.preview < 1
        or any(c < 1 or c > args.chunks for c in args.show_chunk or [])
    ):
        p.error("chunks, preview, show-chunk 범위를 확인하세요.")
    if args.save and args.save.exists() and (not args.save.is_dir() or any(args.save.iterdir())):
        p.error("--save에는 비어 있는 새 경로를 사용하세요.")
    if args.meeting and args.data_root is None:
        args.data_root = DATA_DIR
    args.meeting = args.meeting or "ES2002a"
    return args


def run(args):
    """모델은 한 번만 로드한다. 각 청크에서 같은 화자 캐시를 이어 쓴다."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    start = args.start if args.start is not None else (0.0 if args.data_root else 66.96)
    rttm = args.rttm or (None if args.data_root else SAMPLE_DIR / "ES2002a.rttm")
    trace = Trace(
        mode=args.encoder,
        detail=args.detail,
        preview=args.preview,
        full=args.full,
        save=args.save,
        match=args.match,
        pause=args.pause,
    )
    print(f"AMI {args.meeting} | Array1 8ch | 16kHz | start={start:.3f}s | CPU | {args.encoder}")
    print("청크 240 ms · right context 0 · 3D 미리보기 [0,-1,:N], 나머지는 평탄화한 앞 N개")
    spatial = acoustic = None
    use_diarization = args.encoder in ("context", "acoustic", "all")
    if use_diarization:
        print(
            f"음향 입력은 Array1-{args.ref_mic:02d} 단일 채널입니다. context는 동일 모델의 캐시 경로입니다."
        )
    if args.encoder in ("spatial", "all"):
        from encoder.spatial_encoder import SpatialEncoder

        if not args.xyz:
            print("마이크 좌표는 반지름 10 cm 로컬 원형 좌표를 가정합니다. 방의 절대 방향 미보정.")
        spatial = SpatialEncoder(geometry(args.xyz))
    if use_diarization:
        from encoder.acoustic_encoder import AcousticEncoder

        acoustic = AcousticEncoder(args.diarization_model, args.ref_mic, args.offline)

    for chunk in stream(args.data_root, args.meeting, start, args.chunks):
        trace.begin(chunk, not args.show_chunk or chunk.index + 1 in args.show_chunk)
        trace("input.pcm_to_float", chunk.pcm, chunk.x, "C,S · 8 channels × 3840 samples")
        trace(
            "input.channel_rms", chunk.x, np.sqrt((chunk.x**2).mean(axis=1)), "channel RMS · 진단 전용"
        )
        if spatial:
            out = spatial.step(chunk, trace)
            trace.say("  Spatial 결과 | " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in out.items()))
        if acoustic:
            embedding, prob = acoustic.step(chunk, trace)
            if trace.active:
                print(
                    "  현재 acoustic",
                    tuple(embedding.shape),
                    "| speaker probability",
                    tuple(prob.shape),
                )
                print("  슬롯별 24프레임 최대 확률", np.round(prob[0].amax(0).numpy(), 5))
        if rttm and trace.active:
            labels = reference(rttm, args.meeting, chunk.start, chunk.end)
            print("  주석 (평가 전용) |", " / ".join(labels) or "표시된 단어 없음")
    if not trace.count:
        raise ValueError("조건에 일치하는 레이어가 없습니다. --match 또는 --detail ops를 확인하세요.")
    print(f"완료 | {args.chunks}개 청크 처리, {trace.count}개 연산 관찰")


if __name__ == "__main__":
    run(parse())
