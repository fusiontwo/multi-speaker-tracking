## 재실행 위치와 입력

모든 명령의 기준 디렉터리는 `own/baseline`이다. [공식 소스 준비](../../README.md#실행-및-검증), [모델·가중치 원장](../../evidence/ledgers/official_protocol_manifest.json), [환경 잠금](../../locks/environments/)과 기존 공유 자산이 필요하다. 공개 원음, LibriSpeech train-clean-100·dev-clean, ESC-50, 로컬 Orbax schema overlay, 보정 RIR 및 validation bank를 기존 실행과 같은 경로에 연결한다. 실행한 환경의 배포 패키지 버전을 모델별로 보관했다. [PhaseCoder](phase-environment.json) · [Nemotron](nemo-environment.json)

Nemotron 실행에는 NeMo `ca3f93a516ff172e32951928aea6f96a977a7600`, BF16과 체크포인트 SHA-256 `867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d`를 사용했다. 공식 지연별 chunk, FIFO, cache update, 기본 후처리 및 강제 정렬 참조는 각 실행의 command.json과 audio.jsonl에 있다. RTX 5080 실행은 batch 32, max_batch_dur 3000, compile_encoder=false다. 36000초 상한과 RTTM 동일성을 확인한 범위는 NOTSOFAR의 8쌍이다. [추론 명령과 raw RTTM](../ivan-20261212/ca3f93a/) · [소스·GPU 환경](../ivan-20261212/runtime.json) · [배치 대조](../ivan-20261212/nemotron-conditions.csv) · [라이선스 입고 후 명령](author-requests.md)

PhaseCoder의 upstream은 `7db2e47c4653041d5a526236f6f61e44debf3efa`이고 공식 v1 file roster의 SHA-256은 `53c4e4fa4618c54f8e656d82b8ab6d3543d04d5429788932a9c9ada776b5f707`이다. Small의 실제 로컬 모델은 1,533,253파라미터이며 저자 Small checkpoint는 미확보다. 등록 7조건의 ID는 [Practical 원장](../../evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv)에 있다. 저자 Gemma adapter와 projector, 공식 평가 세트·parser가 필요한 [24셀](../../evidence/ledgers/FINAL_GEMMA_METRICS.csv)은 로컬 Gemma 평가와 따로 관리한다. [로컬 Gemma 학습·복원](../final-20261206/gemma.sh) · [G3 원시 판정](../final-20261206/gemma/original-g3-11000/g3-verdict.json)

## 저장 예측의 독립 재채점

```bash
out=$(mktemp -d)
bash audit/completion-20261212/replay.sh "$out/replay"
p=.artifacts/env/phasecoder/bin/python
pc=local/by_model/phasecoder
archive=.artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz
OPENBLAS_NUM_THREADS=1 "$p" -IB "$pc/phase_rsl_inventory.py" "$archive" "$out"
```

RSL inventory는 WAV 헤더·PCM payload와 scored WAV 해시·변환 후 250 ms 창 수를 검증한다. 변환 해시는 로컬 리샘플러의 16 kHz 4채널 little-endian float32 전체 샘플로 계산한다. Release CSV의 group은 로컬 분류이고 filename과 원본 해시는 TAR의 값이다. RSL 창 CSV의 frame_start_ms는 창의 시작, LOCATA CSV의 timestamp는 초 단위 창 중심이다. LOCATA의 valid_mask는 참조가 유효한 발화, aggregation_weight는 실제 출력이 있어 local macro에 기여하는 가중치다. active_source_ids와 reference_azimuths는 같은 순서다. angular_error가 빈 칸인 경우는 0° 적중으로 집계하지 않는다. [우세 화자 에너지 추정](../../local/by_model/phasecoder/phase_dominant_reference.py) · [LOCATA 원시 좌표·시각·VAD·logits](../protocol-recovery-20261211/locata-heads.npz)

## Small 학습과 상태 복원

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=.15
export XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0'
py=.artifacts/env/phasecoder-gpu/bin/python
pc=local/by_model/phasecoder
run=audit/phase-learning-20261211
archive=.artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz
"$py" -IB "$pc/phase_room_continue.py" --fresh-transfer --until 8192
"$py" -IB "$pc/phase_room_continue.py" --fresh-progressive --until 8192
env JAX_PLATFORMS=cpu "$py" -IB "$pc/phase_joint_rotation.py" --prepare
"$py" -IB "$pc/phase_joint_rotation.py" --until 21504
"$py" -IB "$pc/phase_native_noisy.py" --paired-clean --until 3072
```

각 디렉터리의 resume.npz에 파라미터·AdamW·절대 update·누적 구간 시간이 들어 있다. 위 명령은 저장된 상태에서 이어간다. 최초 상태부터 비교하려면 별도 checkout에서 새 실험 디렉터리로 시작하고 공유 입력 및 parent checkpoint를 연결한다. 직접 축소 분기의 실제 학습 코드 버전은 `f638317160`, 점진 전이 가중치의 AdamW 재초기화와 새 noisy 분기는 `41ae13c90f`다. 무작위 대조는 `c45c69ef0c`의 scratch-rooms이다. paired-rotation은 13,312 clean에서 Adam 상태까지 복원한다. 모든 분기의 가중치·상태 해시는 [matched 비교](matched-small.json)와 [회전·noisy 표본 원장](rotation-exposure.json)에 있다.

```bash
evaluate () {
    local folder=$1 step=$2
    flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock \
      "$py" -IB "$pc/phase_small_endpoint.py" "$run/$folder/weights-$step.npz" locata test dev \
      --archive "$archive" --dev-probes "$run/rsl-cache-verification.json" --output "$run/$folder/real"
    env JAX_PLATFORMS=cpu "$py" -IB "$pc/phase_pipeline_compare.py" endpoint \
      --folder "$run/$folder/real" --checkpoint "$run/$folder/weights-$step.npz"
}
evaluate fresh-release-small 8192
evaluate fresh-progressive-small 8192
evaluate paired-rotation 21504
evaluate paired-noisy 3072
```

Small endpoint는 방위를 강제한 RSL 평가와 LOCATA 정답 화자 수 대응 점수, 실제 no-source 선택을 따로 저장한다. 동일 Dev 원음에서 두 Small을 실행할 때는 `--also-native SECOND_WEIGHTS SECOND_OUTPUT`을 사용할 수 있다. 이미 계산된 원시 예측에는 endpoint 단계만 필요하다.

```bash
out=$(mktemp -d)
"$py" -IB "$pc/phase_representation_probe.py" "$out"
env JAX_PLATFORMS=cpu "$py" -IB "$pc/phase_noisy_pair.py" "$out/noisy-pair.json" --paired
env JAX_PLATFORMS=cpu "$py" -IB "$pc/phase_rir_throughput.py" "$out/rir-workers.json"
"$py" -IB "$pc/phase_prefetch_benchmark.py" "$out/batch512.json"
env JAX_PLATFORMS=cpu "$py" -IB "$pc/phase_rotation_receipt.py" "$out/exposure.json"
```

B512 학습의 실제 진입점은 `phase_pipeline_train.py clean --until ABS_STEP --minutes MINUTES --prefetch-microbatch`다. 기존 학습 상태에서 재개되며 시드, RIR 생성, 세 head CE, gradient 합산 순서, LR와 AdamW를 유지한다. 실제 benchmark는 동일한 update 순서로 파라미터와 optimizer SHA-256을 대조한다. [코드](../../local/by_model/phasecoder/phase_pipeline_train.py) · [cold RIR 32개](rir-workers.json) · [캐시가 준비된 clean B512 재실행](batch512-prefetch-replay.json)

## GPU 학습 및 파형 독립 검산

저장 가중치의 평가와 분리하여, 원래 13,312회 시점의 가중치·optimizer에서 새 임시 디렉터리에 1,024회씩 두 번 학습한다. XLA 결정적 연산 설정은 아래 재학습 두 건에 적용했다. 기존 21,504회 체크포인트는 원래 설정으로 생성했다. 각 실행이 남긴 파라미터·AdamW 해시와 고정된 source draw 목록을 검산한다. 별도의 NeMo checkout으로 위 재채점 스크립트를 실행할 때는 `NEMO_EVAL_SRC`를 [고정 revision 준비 절차](author-requests.md)의 `src` 절대 경로로 설정한다.

```bash
out=$(mktemp -d)
replay=local/by_model/phasecoder/phase_replay_rotation.py
"$py" -IB "$replay" --wave-only "$out/wave-original.json"
export XLA_FLAGS="$XLA_FLAGS --xla_gpu_deterministic_ops=true"
"$py" -IB "$replay" --wave-only "$out/wave-deterministic.json"
"$py" -IB "$replay" "$out/first.json"
"$py" -IB "$replay" "$out/second.json" --compare "$out/first.json"
sha256sum --quiet -c audit/completion-20261212/SHA256SUMS
```

측정한 파형 반복은 고정된 16개 발화·5개 마이크·직접파와 여섯 초기반사를 사용한다. `--wave-only`의 14개 값은 같은 입력의 첫 출력과 각각 다시 렌더한 파형 간 최대 절대차다. [이전 GPU 설정](wave-original.json) · [결정적 연산](wave-deterministic.json) · [두 독립 실험의 상태 비교](rotation-replay.json)
