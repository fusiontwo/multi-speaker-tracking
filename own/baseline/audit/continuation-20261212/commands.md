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

## 저장된 가중치 사용

`package`의 각 단계는 번호순으로 연결하는 gzip tar 스트림이다. 새 디렉터리에서 복원하면 현재 진행 중인 optimizer 상태를 보존할 수 있다. 첫 단계에는 5,000·10,000회의 inference 가중치, 10,000회의 AdamW 상태, 발화·offset·RIR hash와 실제 optimizer draw가 있다. 10,000회 이후 실행 프로그램은 `0e28c67660`의 `phase_continue_b512.py`다. 초기 캐시 producer는 `e05edbc8df`이고 진행 중인 trainer의 lookahead까지 고려한 producer는 `0e28c67660`이다. 이 변경은 worker가 미리 계산하는 블록 선택에 적용된다.

```bash
d=audit/continuation-20261212
restore=$(mktemp -d)
cat "$d"/package/clean-02560-10000.tgz.part* | tar -xz -C "$restore"
sha256sum "$restore/scratch/resume.npz" "$restore/scratch/weights-10000.npz"
```

10,000회 AdamW 상태 SHA-256은 `db3c82423244d9f5a7867c51c399b712ad6e9b510f0c4f21068f12fd91670f41`, 추론 가중치는 `44c4fa4d05903ba0d66c4f71725c0e03223889d53be81b21a6554716437ad4a2`다. 연구용 활동 검출기의 ONNX는 `$d/activity-model/silero_vad.onnx`, 라이선스는 같은 폴더의 `LICENSE`다. 위의 `vad` 변수를 이 경로로 지정할 수 있다. 학습과 별도 CPU 추론 환경의 설치 버전은 [environment.json](environment.json)에 있다. 데이터 및 원 모델의 기존 소스·버전은 [환경 lock](../../locks/environments/)과 [모델 자산 원장](../../evidence/ledgers/official_protocol_manifest.json)에 있다.

## 기관 데이터와 저자 답변

기관의 승인 경로와 발송 수신처가 없다는 확인을 받았다. 기관에서 승인하는 읽기 전용 배포 루트를 `DIHARD_ROOT`(LDC2022S14)와 `CALLHOME_ROOT`(LDC2001S97)에 연결하고 결과는 승인된 비공개 `PRIVATE_RESULTS` 아래에 둔다. DIHARD는 추가 원음 258개와 대응 reference/UEM, CALLHOME은 Part 2 원음 250개가 필요하다. [기관 요청문](../closure-20261212/requests.md) · [DIHARD 259개 ID](../ivan-20261212/manifests/dihard3_eval.json) · [CALLHOME 250개 ID](../ivan-20261212/manifests/callhome_part2_eval.json) · [네 latency 실행 명령](../closure-20261212/commands.md)

Ivan의 12월 11일 회신에 나온 `sox -m`은 기억에 따른 설명이다. AliMeeting Near와 NOTSOFAR MHM은 녹음별 track ID, gain·resampling·PCM을 포함한 명령 또는 prepared mono hash가 필요하다. AliMeeting Near 30.4 s, MHM 0.64 s, SC 30.4/1.04/0.32 s에는 회의별 ref/pred 수, UEM 적용 범위, 짧은 슬롯과 후처리 설정이 필요하다. 비교 사례 R8009_M8028은 reference 2명, prediction 3명으로 추가 슬롯이 3.47초다. 사용자가 후속 문의 발송을 보류했다.

PhaseCoder는 12월 10일 보낸 기존 요청의 회신을 기다리기로 했다. Small Orbax와 전용 설정, RSL Dev 명단과 Test 분모, LOCATA 1·2·3 명단(Task 2의 14개 ID 포함), 250 ms VAD·no-source·지배 화자·중첩·시각 정렬·집계 scorer, Gemma backbone revision·LoRA·projector·token 정렬·공식 질문/정답·parser·generation config가 미수령 상태다. 이 자료를 수령하면 저장 예측으로 해당 조건을 채점할 수 있다.

## 잔향 끝의 no-source 표본 수정

새 crossed sampler의 최초 6,000 update 전체에서 방향이 한 번도 활성화되지 않은 슬롯을 찾아 실제 발화, RIR, 각 microbatch의 표본 추출과 dropout을 복원했다. 유효 RIR 탭이 모두 끝난 후에도 JAX FFT의 반올림 잔여가 phase feature에 들어갔다. 11개 물리적 무음 슬롯의 236회 노출 중 228회가 dropout을 통과했다. 코드가 no-source로 판정한 clean 슬롯에는 실제 영파형의 feature를 공급한다. 음성 잔향이 실제로 남으면 원래 방향 레이블과 feature를 사용한다.

```bash
cpu "$pc/phase_crossed_cache.py" "$run/empty-proof-directory" /dev/shm/phase-boundary-0 \
  --start 10000 --until 50000 --workers 4 --prefill 1
cpu "$pc/phase_window_boundary.py" /dev/shm/phase-boundary-0 "$run/crossed/block-0.json" "$run/boundary.json"
cpu "$pc/phase_null_windows.py" "$run/crossed" --until 16000 --output "$run/replayed-null.json"
gpu "$pc/phase_continue_b512.py" "$run/crossed" --crossed-start 10000 --exact-null-from 19216 \
  --until 50000 --cache "$cross_cache" --workers 6
```

19,216회의 동일 AdamW 상태에서 수정본으로 전환했다. 최초 `support-parent-19216.npz`의 SHA-256은 `1baaeb7e98c1cbce88aeb54193aa1d8ba0473d048d30f9993a71fb45b312bf1d`이다. 빈 디렉터리에서 전체 과정을 재실행하는 경우 10,000~19,216회 구간은 `0e28c67660`의 runner로 실행하고, optimizer 상태가 보존된 같은 경로에서 위 명령으로 잇는다. 발화·RIR·방문 순서·LR는 해당 지점에서 연속이다. 수치적으로 매우 드문 입력 수정이므로 이 변화만으로 실제 방위 일반화 개선을 설명할 수 없다.

## 연구용 검출기의 두 운용점

네 입력 값을 사용한다. Silero의 최대 speech probability, 원 encoder의 방위·고도·거리 no-source 확률을 각각 logit으로 바꾼다. LibriSpeech train-clean-100과 ESC folds 1~4로만 회귀계수를 적합하고 다른 train 방과 발화에서 임계값을 구했다. 낮은 오경보 운용점은 Silero 기본 오경보 수, 높은 recall 운용점은 원 encoder가 검출한 active 창 수를 기준으로 한다. 두 임계값을 독립 데이터에 그대로 사용한다. 실제 RSL/LOCATA에는 저자 평가 규칙이 확인되기 전까지 로컬 마스크를 쓴다.

```bash
c="$d/calibration"
w="$base/distilled-noisy/weights-12288.npz"
vad="$d/activity-model/silero_vad.onnx"
rooms=audit/phase-learning-20261211/native-rooms
cpu "$pc/phase_activity_decoder.py" "$w" "$vadpy" "$vad" "$run/fit.json" \
  --seed 31004 --batches 120 --train-partition --fresh-rooms "$rooms/rooms-0.npz"
cpu "$pc/phase_activity_decoder.py" "$w" "$vadpy" "$vad" "$run/operating-point.json" \
  --seed 31005 --batches 60 --train-partition --fresh-rooms "$rooms/rooms-2.npz"
cpu "$pc/phase_detection_calibration.py" fit "$c/fit.npz" "$c/operating-point.npz" "$run/native-recall.json" --match-native-recall
cpu "$pc/phase_detection_calibration.py" evaluate "$run/native-recall.json" "$d/noisy-independent.npz" "$run/independent-scores.json"
cpu "$pc/phase_activity_real.py" "$w" "$vadpy" "$vad" "$run/real-recall" --calibration "$run/native-recall.json"
cpu "$pc/phase_activity_verify.py" "$run/real-recall" "$w" "$vadpy" "$vad" --calibration "$run/native-recall.json"
cpu "$pc/phase_activity_real.py" "$w" "$vadpy" "$vad" "$run/research-dev" \
  --rsl-dev-archive .artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz \
  --dev-probes audit/phase-learning-20261211/rsl-cache-verification.json
```

기본 낮은 오경보 모델을 복원할 때는 `fit`의 `--match-native-recall`을 생략한다. 두 JSON 모두 저장된 training 예측으로 byte 단위 재생성을 확인했다. LOCATA는 별도 프로세스에서 녹음별 방향을 재생성해 이전의 frame 오류 목록과 맞췄고, RSL Test는 저장 class를 고정된 독립 reference로 계산했다.

## 250 ms 음향 특성을 사용한 연구용 검출기

같은 noisy Small과 GCC-PHAT 방향 출력에 시간·주파수 단서가 있는 CPU 검출기를 붙였다. 각 창의 RMS를 공통 정규화한 뒤 32개 mel 대역의 평균·표준편차·프레임 간 변화, 자기상관과 주기 통계, Silero 점수를 사용한다. 128개 train 방에서 생성한 30,720창 중 실질적으로 무음인 distractor-only 11창을 제외하고 30,709창으로 적합했다. 별도의 train 방 32개에서 기존 noisy encoder의 speech recall과 같은 운용점을 설정했다. 250 ms 창의 생성, fit, 독립 평가 본문에 공급되는 클래스에 평가 reference는 입력되지 않는다.

```bash
s="$d/short-speech"
for entry in '31004 0' '31006 1' '31007 3' '31008 4' '31005 2'; do
  read -r seed idx <<< "$entry"
  n=120
  align=()
  if [ "$seed" = 31004 ]; then align=(--align "$d/calibration/fit.npz"); fi
  if [ "$seed" = 31005 ]; then n=60; align=(--align "$d/calibration/operating-point.npz"); fi
  cpu "$pc/phase_short_speech_data.py" "$run/train-$seed.npz" "$vadpy" "$vad" \
    --split train --rooms "$rooms/rooms-$idx.npz" --seed "$seed" --batches "$n" "${align[@]}"
done
"$vadpy" -IB "$pc/phase_short_speech_fit.py" fit "$s/train-31005.npz" \
  "$d/calibration/operating-point.npz" "$run/speech-model.npz" "$s"/train-{31004,31006,31007,31008}.npz
cpu "$pc/phase_blind_rooms.py" /dev/shm/phase-speech-blind-9100000.npz --first 9100000
cpu "$pc/phase_activity_decoder.py" "$w" "$vadpy" "$vad" "$run/blind-directions.json" \
  --fresh-rooms /dev/shm/phase-speech-blind-9100000.npz --seed 9100241
cpu "$pc/phase_short_speech_data.py" "$run/blind.npz" "$vadpy" "$vad" --split test \
  --rooms /dev/shm/phase-speech-blind-9100000.npz --seed 9100241 --align "$run/blind-directions.npz"
"$vadpy" -IB "$pc/phase_short_speech_fit.py" score "$s/model.npz" "$s/blind.npz" \
  "$s/blind-directions.npz" "$run/blind-scores.json"
cpu "$pc/phase_activity_real.py" "$w" "$vadpy" "$vad" "$run/real-spectral" --speech-classifier "$s/model.npz"
cpu "$pc/phase_activity_verify.py" "$run/real-spectral" "$w" "$vadpy" "$vad" --speech-classifier "$s/model.npz"
```

배포 모델은 학습 환경의 Python 객체를 역직렬화하지 않고 NPZ의 수치 배열로 추론한다. fit에 사용한 scikit-learn과 배포 추론의 확률을 전체 운용점 결정 표본에서 대조했다. 제3 독립 방은 ID 9,100,000부터 48개, speech는 test-clean, 간섭은 ESC fold 5다. [배포 가중치](short-speech/model.npz) · [운용점](short-speech/model.json) · [제3 독립 방 결과](short-speech/blind-scores.json) · [실녹음 독립 검산](short-speech/real/verified-detection.json)

## 물리 성분을 확인한 독립 검출 평가

동일한 RIR·좌표·SNR에서 입력 음원과 혼합 뒤 성분의 평균제곱이 각각 기준을 통과하도록 dry crop을 결정론적으로 다시 뽑는다. 제3 독립 패널 전체에서 3개 성분을 다시 뽑았다. 아래 낮은 오경보 임계값은 별도 train 방에서 정한다. 연구용 방향 모델과 검출기의 입력은 동일한 파형이며, 평가 정답은 점수 계산 때만 사용한다.

```bash
s="$d/short-speech"
bank=/dev/shm/phase-speech-blind-9100000.npz
cpu "$pc/phase_activity_decoder.py" "$w" "$vadpy" "$vad" "$run/valid-directions.json" \
  --fresh-rooms "$bank" --seed 9100241 --require-components
cpu "$pc/phase_short_speech_data.py" "$run/valid.npz" "$vadpy" "$vad" --split test \
  --rooms "$bank" --seed 9100241 --align "$run/valid-directions.npz" --require-components
"$vadpy" -IB "$pc/phase_short_speech_fit.py" match-fpr "$s/model.npz" "$s/train-31005.npz" "$run/low-fpr-point.json"
"$vadpy" -IB "$pc/phase_short_speech_fit.py" score "$s/model.npz" "$run/valid.npz" "$run/valid-directions.npz" "$run/valid-low-fpr.json" \
  --operating-point "$run/low-fpr-point.json"
cpu "$pc/phase_activity_rescore.py" "$run/real-spectral" "$s/model.npz" "$run/low-fpr-point.json" "$vadpy" "$vad"
```

## 19,216회 이후 재개와 임시 캐시

19,216회에서 물리적 RIR 지지구간 밖의 잔향만 정확한 0으로 복원했다. 이 전환 시점의 이전 학습 상태가 `support-parent-19216.npz`다. 이전 구간을 새로 재생할 때는 `0e28c67660`의 소스로 19,216회까지 실행하고, 이후 `4e8a2692ed`의 trainer에 `--exact-null-from 19216`을 전달한다. 패키지에서 복원한 학습에는 이전 구간을 다시 실행할 필요가 없다. 23,320회부터 CPU worker 8개가 6개 블록을 동시에 준비했다. 각 블록의 생성 순서와 학습 표본 선택 seed는 개별 worker의 완료 순서와 독립적이다.

```bash
cat "$d"/package/clean-10000-50000.tgz.part* | tar -xz -C "$restore"
# 50,000회까지 재실행하거나 이후 단일 AdamW 상태에서 연장할 때 사용
target=670000
cpu "$pc/phase_crossed_cache.py" "$restore/crossed" "$cross_cache" \
  --start 10000 --until "$target" --workers 8 --pipeline 6 > "$run/next-producer.log" &
gpu "$pc/phase_continue_b512.py" "$restore/crossed" --crossed-start 10000 \
  --exact-null-from 19216 --until "$target" --cache "$cross_cache" --workers 6
wait
```

`phase_backend_replay.py`는 CPU에서 만든 동일 파형과 feature를 양쪽 장치에 공급한다. 아래 디렉터리는 동일 실행에서 만들어 재사용한다. 공유한 feature의 방향 class와 장치마다 새로 렌더링한 방의 방향 class를 각각 비교할 수 있다.

```bash
fixture=$(mktemp -d)
cpu "$pc/phase_backend_replay.py" "$fixture"
states=("$restore/scratch/weights-10000.npz" "$restore/crossed/weights-50000.npz")
cpu "$pc/phase_backend_replay.py" "$fixture" --weights "${states[@]}" --output "$run/backend-cpu.json"
gpu "$pc/phase_backend_replay.py" "$fixture" --weights "${states[@]}" --output "$run/backend-gpu.json"
```

## 간섭 속 방향 추정과 실제 WAV 입력

25,000회 native 모델에 시간·주파수별 음성 비중을 학습한 방향 readout을 적용한 연구용 모델이다. 독립적인 LibriSpeech·ESC 학습 음원을 128개 train 방에 배치하고 혼합 전 두 성분의 시간·주파수 전력으로 ratio mask를 감독했다. 배포 시에는 관측한 혼합 파형과 마이크 좌표만 입력한다. 방향 후처리의 검출 운용점은 앞서 동결한 낮은 오경보점이다. 학습 데이터와 held-out 평가의 room ID, 음원 목록, 가중치 digest는 [speech-mask](speech-mask/)에 있다.

```bash
m="$d/speech-mask"
w="$restore/crossed/weights-25000.npz"
cpu "$pc/phase_masked_direction.py" collect "$rooms" "$run/mask-training.npz"
cpu "$pc/phase_masked_direction.py" fit "$run/mask-training.npz" "$run/mask.npz"
cpu "$pc/phase_masked_direction.py" evaluate "$w" "$m/mask.npz" \
  /dev/shm/phase-speech-blind-9100000.npz 9100241 "$run/mask-eval.json"
cpu "$pc/phase_activity_real.py" "$w" "$vadpy" "$vad" "$run/masked-real" \
  --speech-classifier "$s/model.npz" --speech-operating-point "$s/low-fpr-point.json" --direction-mask "$m/mask.npz"
cpu "$pc/phase_activity_verify.py" "$run/masked-real" "$w" "$vadpy" "$vad" \
  --speech-classifier "$s/model.npz" --speech-operating-point "$s/low-fpr-point.json" --direction-mask "$m/mask.npz"
cpu "$pc/phase_localize_clip.py" recording.wav microphone-xyz-metres.json "$w" "$m/mask.npz" \
  "$s/model.npz" "$s/low-fpr-point.json" "$vad" "$vadpy" output.json
```

좌표 파일은 녹음 채널 순서의 `[[x,y,z], ...]`이다. 3–8채널 WAV를 공통 시간축에서 16 kHz로 변환하고 완전한 비중첩 250 ms 창마다 speech probability와 방위각을 출력한다. 미검출은 JSON `null`이며 남은 끝부분의 길이를 기록한다. LOCATA 첫 녹음에서 독립 평가기와 파일 인터페이스가 12/12창의 방향·미검출 결과를 동일하게 출력했다. [검증에 사용한 출력](speech-mask/clip-example.json)

## 공유 호스트에서 같은 optimizer 상태로 재개

35,600회 이후 11 GiB 호스트 메모리 하한에 도달했다. 최초 중단 직전의 64회와 복구 후 같은 구간에 공급한 32,768개 표본의 slot·label 및 micro-loss가 일치했다. 보호 기준은 원래 설정을 사용한다. GPU lease 획득과 일시적 자원 중단 후 재시도는 아래 진입점으로 처리할 수 있다. 설정 불일치나 학습 수치 오류는 즉시 호출자에게 반환한다.

```bash
export PHASE_SHOEBOX_LIB="$run/shoebox.so" JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=.15
export XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true'
"$py" -IBu "$pc/phase_resume_when_available.py" "$restore/crossed" "$cross_cache" \
  "$run/resume.log" "$run/restarts.jsonl" .artifacts --until "$target" --workers 6 --trace "$run/processes.jsonl"
```

CPU RIR producer는 위의 동일한 target으로 실행한다. 호스트 메모리 하한에서 새 trainer는 그 시점까지 마친 update를 원자적으로 저장하고 종료한다. CPU simulator worker 수와 GPU 메모리 점유율은 각자 별도 설정이다. [중단과 재생 검증](memory-handoff.json) · [호스트 임시 캐시 이전](host-cache-handoff.json) · [승인된 레거시 파일 처리](storage-recovery.json)

학습에 실제 노출된 RIR의 주파수대별 마이크 간 coherence를 재계산하려면 [CSV](rir-spatial.csv)의 block ID를 사용한다. `--rebuild`는 비어 있는 임시 캐시에 실제 학습 seed와 동일한 C++ 시뮬레이터로 필요한 블록만 생성한다. CSV의 RIR SHA-256을 학습 manifest의 개별 source RIR과 대조한다.

```bash
cpu "$pc/phase_rir_spatial_distribution.py" "$run/physics-blocks" "$restore/crossed" "$run/rir-spatial.json" \
  1663 1683 1708 3218 3228 3239 3249 3260 --rebuild
```

## 50,000회 Nyquist 위상 수정 구간

50000회의 모델과 AdamW 상태에서 이어간다. 실제 16 kHz 신호의 Nyquist coefficient는 실수다. 음의 실수에 대한 +π와 −π를 같은 +π로 표현한다. 기존 크기·나머지 주파수·공식 JAX network·세 head objective·sampler·LR을 유지한다. 공개 upstream의 GPU 출력과 달라질 수 있는 독립 재구성 전처리다. `phase_canonical_eval.py`는 동결된 평가 파일을 그대로 읽어 새 전처리로 실행하며 evaluation 소스·frontend 해시를 기록한다.

```bash
mkdir "$run/canonical"
cp "$restore/crossed/"{resume.npz,config.json,crossed-parent.json,exact-null-parent.json} "$run/canonical/"
target=75000
cpu "$pc/phase_crossed_cache.py" "$run/canonical" "$cross_cache" \
  --start 10000 --until "$target" --workers 8 --pipeline 6 > "$run/canonical-cache.log" &
"$py" -IBu "$pc/phase_resume_when_available.py" "$run/canonical" "$cross_cache" \
  "$run/canonical.log" "$run/canonical-restarts.jsonl" .artifacts --until "$target" \
  --canonical-nyquist-from 50000 --workers 6 --trace "$run/canonical-process-samples.jsonl"
wait
cpu "$pc/phase_canonical_eval.py" --receipt "$run/held-frontend.json" held "$run/held-75000" \
  --training-precision --batch-size 32 --weights step75000 "$run/canonical/weights-75000.npz"
cpu "$pc/phase_canonical_eval.py" --receipt "$run/real-frontend.json" real "$run/canonical/weights-75000.npz" locata test dev \
  --archive .artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz \
  --dev-probes audit/phase-learning-20261211/rsl-cache-verification.json --output "$run/real-75000"
cpu "$pc/phase_pipeline_compare.py" endpoint --folder "$run/real-75000" --checkpoint "$run/canonical/weights-75000.npz"
```

`cpu` 함수는 내부에서 JAX backend를 지정한다. supervisor에는 앞 절의 CUDA backend·XLA 옵션·0.15 할당률을 적용한다. 기존 50,000회 가중치에서 같은 파형을 사용한 장치 간 방향 불일치가 150/192→0/192였으며, 각 장치가 별도로 파형을 시뮬레이션한 경우에는 150/192→6/192였다. [전환 상태](canonical/transition.json) · [동일 파형/feature 검산](canonical-comparison-50000.json)

## 75,000회 상태에서 재개

위의 `py`, `pc`, `run`, `cross_cache`와 CUDA 환경 설정을 사용한다. 새 복원 디렉터리를 지정한다. 압축 분할 파일 순서는 파일명의 두 자리 접미사 순서다.

```bash
d=audit/continuation-20261212
restore=$(mktemp -d)
cat "$d"/package/clean-50000-75000.tgz.part* | tar -xz -C "$restore"
gpu "$pc/phase_continue_b512.py" "$restore/canonical" --until 75000 \
  --crossed-start 10000 --exact-null-from 19216 --canonical-nyquist-from 50000 \
  --cache "$cross_cache" --workers 6
```

이 명령은 저장된 모델·AdamW·설정을 읽고 완료된 step에서 반환한다. 후속 학습에는 실제 목표 optimizer update를 `target`에 지정하고 아래 명령을 실행한다. `target`은 cosine horizon 설정에 영향을 주지 않는다.

```bash
cpu "$pc/phase_crossed_cache.py" "$restore/canonical" "$cross_cache" \
  --start 10000 --until "$target" --workers 8 --pipeline 6 > "$restore/producer.log" &
"$py" -IBu "$pc/phase_resume_when_available.py" "$restore/canonical" "$cross_cache" \
  "$restore/train.log" "$restore/restarts.jsonl" .artifacts --until "$target" \
  --canonical-nyquist-from 50000 --workers 6 --trace "$restore/processes.jsonl"
wait
```

54,544회에서 사용자 요청으로 GPU를 반환했다. 재개 직후 24회에서 이전과 같은 12,288개 표본, 라벨, microbatch loss를 확인했다. [재생 검증](canonical/pause-replay.json)
