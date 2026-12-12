# 재개 및 독립 평가

작업 디렉터리는 `own/baseline`이다. 원음과 Python 환경은 기존 [설치 및 입력 계약](../closure-20261212/commands.md)을 사용한다. 동결된 두 원장은 원래 커밋에 있고 아래 작업은 별도 출력 경로를 사용한다.

```bash
pc=local/by_model/phasecoder
base=audit/closure-20261212
py=.artifacts/env/phasecoder-gpu/bin/python
run="$PWD/.artifacts/outputs/phase-b512-continued"
legacy_cache=/dev/shm/phase-shuffle-cache-v1
cross_cache=/dev/shm/phase-b512-crossed-v1
mkdir -p "$run"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PHASE_SHOEBOX_LIB="$run/shoebox.so"
g++ -std=c++17 -O3 -march=native -ffp-contract=off -fPIC -shared "$pc/phase_shoebox.cpp" -o "$PHASE_SHOEBOX_LIB"
cpu () { env JAX_PLATFORMS=cpu "$py" -IBu "$@"; }
gpu () {
    env JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=.15 \
        XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true' \
        flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock "$py" -IBu "$@"
}
```

## 2,560 → 10,000

정확한 실행 소스는 `4410bc1aaf`다. 새 출력 디렉터리에 최초 한 번만 부모 상태와 설정을 복사한다. 이미 진행한 실행에는 덮어쓰지 않는다. 기존 임시 캐시가 없으면 확인용 블록을 기존 PRA 경로에서 생성한다.

```bash
mkdir "$run/scratch"
cp "$base/scratch/"{config.json,resume.npz} "$run/scratch/"
for block in 17 97 110; do
    cpu "$pc/phase_prepare_compact.py" "$legacy_cache" "$block" 1 --receipt "$run/cache-$block.json"
done
cpu "$pc/phase_rir_producer.py" "$run/scratch" "$legacy_cache" "$PHASE_SHOEBOX_LIB" \
    --check 17 97 110 --first-block 121 --until 10000 --workers 5 > "$run/producer.jsonl" &
gpu "$pc/phase_continue_b512.py" "$run/scratch" --until 10000 --cache "$legacy_cache" --workers 6
wait
```

런타임에는 50,000까지 하나의 작업으로 시작했고 10,000회의 모델·AdamW를 원자적으로 보존한 시점에서 sampler를 교체했다. 출력 종료 지점은 LR 계산에 쓰이지 않는다. 별도 worker의 생성 완료 순서는 훈련 draw를 결정하지 않는다. 표본은 절대 optimizer update와 microbatch 번호로 결정한다.

## 10,000 이후 clean

이 구간은 공개 JAX 구조와 세 head의 원래 loss로 같은 파라미터·optimizer 이력을 잇는 독립 재구성이다. 저자의 Small 전용 sampler는 미공개다. 새 데이터는 187,500개 방·배열에 각각 실제 음원 8개를 시뮬레이션하는 결정론적 모집단을 정의한다. 총 source RIR 150만 개와 렌더링된 250 ms 슬롯 400만 개는 **모집단 크기**다. 실측 노출은 draws로 집계한다. 8개 방 그룹 내에서 동일 dry 구간을 서로 다른 source·거리·배열에 교차 배치한다. 48개 블록의 유한 창을 8 update마다 전진시킨다. 기존 단계의 명목 RIR ID와 새 모집단의 ID는 별개다.

```bash
mkdir "$run/crossed"
cp "$run/scratch/"{config.json,resume.npz} "$run/crossed/"
cpu "$pc/phase_crossed_cache.py" "$run/crossed" "$cross_cache" \
    --start 10000 --until 50000 --workers 4 > "$run/crossed-cache.log" &
gpu "$pc/phase_continue_b512.py" "$run/crossed" --crossed-start 10000 \
    --until 50000 --cache "$cross_cache" --workers 6
wait
```

기존 실행 재개에는 위 복사를 생략한다. 동일한 출력 경로와 `--crossed-start 10000`을 사용한다. 파라미터·Adam count·이전 누적시간이 `resume.npz`에 있다. 128 update마다, 지정된 milestone과 정상 종료 때 저장한다. 중단 시 checkpoint 뒤의 draw는 같은 seed로 재구성한다. 생성 worker가 자기 호출에서 만든 임시 파일만 방문 창 뒤에서 회수한다. 다른 cache가 비어 있어도 동일 seed로 다시 만들 수 있다. 10,000 전후 SGD의 표본 선택 규칙이 다르므로 각 단계의 입력 계약을 함께 보존한다.

## 독립 검증

```bash
d=audit/continuation-20261212
n=5000
weights="$run/scratch/weights-$n.npz"   # 25,000·50,000은 crossed 디렉터리
cpu "$pc/phase_verify_endpoints.py" "$run/held-$n" --training-precision --batch-size 32 --weights "step$n" "$weights"
cpu "$pc/phase_measured_eval.py" "$run/ladder-$n" --extra "step$n" "$weights"
cpu "$pc/phase_ladder_verify.py" "$run/ladder-$n" --output "$run/ladder-$n/verified.json"
cpu "$pc/phase_small_endpoint.py" "$weights" locata test dev \
    --archive .artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz \
    --dev-probes audit/phase-learning-20261211/rsl-cache-verification.json --output "$run/real-$n"
cpu "$pc/phase_pipeline_compare.py" endpoint --folder "$run/real-$n" --checkpoint "$weights"
cpu "$pc/phase_check_history.py" "$run/scratch" "$legacy_cache" 100 "$run/history.json"
cpu "$pc/phase_crossed_control.py" "$cross_cache" "$run/crossed-control.json"
cpu "$pc/phase_noisy_contributions.py" "$base/distilled-noisy" /dev/shm/phase-multibearing-v1 "$run/noisy-gradients.json"
```

`phase_crossed_control.py`는 0번 블록을 사용한다. 캐시에서 회수된 경우 빈 임시 디렉터리와 `--prefill 1`로 0번부터 생성한다. CPU와 GPU 평가의 장치·정밀도·batch 크기를 명시한다. LOCATA 로컬 equal-split의 알려진 화자 수 조건과 실제 native 출력의 coverage 및 오검출은 서로 다른 집계다. 공식 6M 저장 예측과 Gemma의 로컬 훈련에는 이 명령들을 적용하지 않는다.

## 연구용 활동 검출 및 방향 출력

기존 연구용 noisy 12,288 체크포인트에 Silero의 16 kHz ONNX 활동 검출과 기존 train-derived GCC-PHAT 방향 readout scale을 적용했다. 윈도마다 상태를 초기화하고 첫 마이크의 512-sample chunk에서 한 번이라도 0.5 이상이면 speech로 판정한다. 전체 4,000 samples를 처리하고 마지막 chunk만 zero-pad한다. 원래 classifier 및 detection-only 대조군의 결과를 함께 저장한다. 평가용 음원이나 정답으로 threshold를 최적화하지 않았다. [Silero VAD](https://github.com/snakers4/silero-vad)

```bash
vadpy=.artifacts/env/dicow/bin/python
vad=.artifacts/env/dicow/lib/python3.11/site-packages/silero_vad/data/silero_vad.onnx
w="$base/distilled-noisy/weights-12288.npz"
cpu "$pc/phase_activity_decoder.py" "$w" "$vadpy" "$vad" "$run/noisy-dev.json" --seed 859130
cpu "$pc/phase_blind_rooms.py" /dev/shm/phase-b512-blind-2710000.npz
cpu "$pc/phase_activity_decoder.py" "$w" "$vadpy" "$vad" "$run/noisy-independent.json" \
    --seed 7125001 --fresh-rooms /dev/shm/phase-b512-blind-2710000.npz
cpu "$pc/phase_activity_real.py" "$w" "$vadpy" "$vad" "$run/research-real"
```
