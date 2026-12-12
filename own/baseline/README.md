# 음성 베이스라인

**모델을 찾을 때는 [models/](models/), 우리가 작성한 코드를 수정할 때는 [local/](local/), 실험 점수를 확인할 때는 [평가 원장](evidence/ledgers/)에서 시작한다.** 모델 이름은 공식 프로토콜에 등록한 10개를 사용한다.

## Nemotron 및 PhaseCoder 등록 평가와 Small 학습 · 2026-12-12

후속 실험은 5개 Nemotron 조건의 녹음별 화자 수, PhaseCoder Task 3의 시간축, Small의 독립 잔향 방·측정 RIR 평가와 재개 가능한 학습 상태를 제공한다. [최종 평가·학습 결과](audit/closure-20261212/README.md) · [재실행 명령](audit/closure-20261212/commands.md) · [외부 자료 요청 초안](audit/closure-20261212/requests.md)

Nemotron 공개 24조건의 DER가 모두 공차를 충족했고, 부가 지표를 포함하면 88개 셀 중 80개가 충족했다. RSL2019 공개 발화 25,920개 중 한 녹음이 스테레오여서 4마이크 평가에서 빠진 이유를 확인했다. 점진 전이 Small의 미사용 배열 적중은 22/64에서 45/64로 개선됐고, 독립 잔향 방은 32/188에서 30/188이었다. 공식 원장은 Nemotron 12/24·16/32, PhaseCoder encoder 0/7, Gemma 0/24다. [A–F 전체 대조표·원시 결과](audit/completion-20261212/README.md) · [학습·재채점·복원 명령](audit/completion-20261212/commands.md)

## PhaseCoder Small GPU 학습 및 실녹음 평가 · 2026-12-12

공개 6M에서 Small로 전이하고 3–8채널 배열과 새 방에서 학습한 clean 체크포인트는 RSL Dev **27.54° / 29.58%**, Test **42.11° / 32.89%**를 기록했다. 외부 VAD가 선택한 창에 방향 하나를 요구한 독립 평가다. Clean은 누적 13,312 update, 후속 noisy는 3,072 update를 실행했다. 끝의 8,192회에 사용한 131,072개 장면을 그대로 학습한 무작위 초기화 Small의 실측은 Dev 90.00° / 6.97%, Test 89.33° / 3.21%였다. 세 평가셋에서 두 지표를 함께 충족한 Small은 없었다. [A–G 전체 판정과 재개 명령](audit/ivan-20261212/README.md) · [clean 가중치와 채점](audit/phase-learning-20261211/native-rooms/) · [noisy 가중치와 채점](audit/phase-learning-20261211/native-noisy/)

## Nemotron 저자 제공 평가 명단과 PhaseCoder 표 1 · 2026-12-12

NVIDIA가 보낸 DIHARD III Eval 259개와 CALLHOME Part 2 250개를 녹음 ID별로 대조했다. 저자 지정 NeMo 커밋 `ca3f93a`, 공식 BF16 체크포인트, SoX 헤드셋 혼합음으로 실행한 공개 조건에서 논문 18/18개가 DER ±0.5%p 안에 들었다(중앙 절대차 0.030%p). 네 번째 지연의 모델 카드 6개도 같은 기준을 충족했다. 같은 입력의 현재 NeMo main과 12쌍을 비교한 최대 차이는 0.000118%p였다. PhaseCoder 공개 6M은 RSL Test 80개에서 모델이 방향을 출력한 11,841창 기준 **11.15° / 82.13%**로 논문의 **11.63° / 82.31%**에 근접했다. [실험 조건과 두 모델의 결과표](audit/ivan-20261212/README.md) · [Nemotron 조건별 DER](audit/ivan-20261212/nemotron-conditions.csv)

## PhaseCoder 고정 표본 학습, 연속 학습 및 실녹음 평가 · 2026-12-11

| 무작위 초기화 모델 | 초기 적중 | 고정 표본 학습 후 | 새 발화 | 새 배열 | 새 방 | GPU update |
|---|---:|---:|---:|---:|---:|---:|
| 공식 구조 Small, 1.53M | 9/64 | 64/64 | 3/64 | 7/64 | 41/64 | 64 |
| 공식 구조 Medium, 6.14M | 8/64 | 64/64 | 8/64 | 6/64 | 40/64 | 96 |

두 모델 모두 학습 후 방위·고도·거리 각각 64/64, 방위 MAE 0°, no-source 0/64를 기록했다. 서로 다른 두 발화를 같은 32개 위치에서 녹음한 직접파 모사다. 같은 화자의 새 발화 두 개로 바꾸면 방향 적중이 즉시 떨어진다. 새 방 열에는 기존 발화·배열에 1차 반사를 적용했다. 반사 기준 방과 변경한 방을 직접 비교하면 Small은 46→41개, Medium은 45→40개다. 표의 각 적중은 연속 정답과의 원형 오차 ≤10°로 계산했다. 초기값은 이번 seed 712의 값이며, 이전 독립 학습 체크포인트의 5/64와 0/64는 별도 결과다. [Small 학습·13개 패널](audit/phase-learning-20261211/fixed-small/) · [Medium](audit/phase-learning-20261211/fixed-medium/)

각 조건은 64개다. 새 방·RIR은 반사가 있는 기준 방과 비교한다. 새 화자는 언어 내용도 달라지며, 마지막 복합 패널에서는 발화·배열·방향·거리·방을 함께 변경했다. 새 방위는 학습한 여덟 방위의 중간에 놓았다.

| 모델 | 새 발화 | 새 방위 | 새 거리 | 간격 | 순열 | 새 배열 | 기준 방 | 새 방 | 새 RIR | 새 화자 | 0 dB 간섭 | 복합 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 3 | 0 | 13 | 11 | 57 | 7 | 46 | 41 | 30 | 8 | 8 | 0 |
| Medium | 8 | 0 | 11 | 11 | 57 | 6 | 45 | 40 | 34 | 7 | 10 | 0 |

고정 실험에서 배치 64를 16개씩 네 번 누적하고 3개 head의 가중 교차엔트로피로 AdamW를 한 번 갱신했다. 진단 LR은 3×10⁻⁴로 고정했다. Small의 마지막 방위·고도·거리 CE는 0.00508/0.00153/0.00348, 6M은 0.01398/0.00699/0.01104였다. 학습과 추론 호출의 mode를 명시했다. 이 공개 모델에서는 mode 전환에 따른 확률적 레이어 차이를 확인하지 못했다. 직접파 생성 조건에서 절대 gain을 주지 않고도 32개 후보 위치의 상대 위상 또는 채널별 상대 크기로 방위·고도·거리를 모두 식별했다. CPU 독립 반복도 Small 64회, 6M 96회에서 세 head 모두 64/64에 도달했다. [근거리 물리 대조](audit/phase-learning-20261211/range-control.json) · [CPU Small](audit/phase-learning-20261211/cpu-fixed-small/) · [CPU Medium](audit/phase-learning-20261211/cpu-fixed-medium/)

### 공식 구조 Small 연속 학습과 독립 개발 결과

| 조건 | 실제 update | 배치 | 누적 노출 | 고유 음원 RIR | GPU 기록시간 | 미사용 개발 결과 |
|---|---:|---:|---:|---:|---:|---|
| Small 고정 직접파 | 64 | 64 | 4,096 | 32 | 0.0070 h | 새 발화 3/64 |
| Medium 고정 직접파 | 96 | 64 | 6,144 | 32 | 0.0031 h | 새 발화 8/64 |
| Small clean, 무작위 초기화 | 2,048 | 512 | 1,048,576 | 8,192 | 1.1721 h | 깨끗한 방 12/188, MAE 94.07°. 간섭 방 7/172, MAE 88.74° |

공간 배열 4,096개, 화자 251명, 원본 발화 16,495개, 서로 다른 dry crop 24,576개를 확인했다. 하나의 RIR에 평균 128회, 같은 crop·RIR 장면에 평균 42.67회의 노출이 있었다. 4백만 개의 후보 장면 중 실제 사용량은 24,576개였다. 기존 Small은 786,432회 노출에서 786,303개의 서로 다른 dry crop을 썼다. 이번에는 고유 RIR 수가 5,504→8,192개로 늘었지만 각 RIR과 묶어 제시하는 발화 구간의 다양성이 줄었다. 발화 부재인 4개 clean 창에서 오경보는 0개였고, 간섭 방의 부재 20개에서는 모두 오경보였다. 표의 GPU 시간은 저장된 업데이트까지의 벽시계 실측이며 학습 중 입력 대기를 포함한다. 체크포인트 사이에 실패한 시도와 재시작 준비 시간은 별도다. 같은 처리율을 단순 외삽한 clean 670,000회의 규모는 약 383 GPU 점유시간이다. noisy 30,000회와 저자 장비·데이터 파이프라인의 처리율은 이 추정에 포함하지 않았다. [가중치·Adam·전체 업데이트 기록](audit/phase-pipeline-20261211/training/clean/) · [사용한 crop과 개발 성능](audit/phase-learning-20261211/clean-2048/receipt.json)

32회 간격의 동일 개발 평가를 512회씩 묶으면 학습 총 loss는 7.18→6.37→6.05→5.87로 떨어졌다. 반면 고정된 미사용 clean 방의 방위 CE는 3.68→3.78→3.94→4.03, 평균 적중은 11.19→12.00→10.56→11.50/188이었다. warm-up 뒤 첫 독립 평가 체크포인트를 실녹음 추론 전에 2,048회로 지정했다. 독립 방향 성능이 개선되지 않아 clean을 이 지점에 저장했다. [사전 선택과 채점 기준](audit/phase-learning-20261211/endpoint-plan.json)

저장소 루트에서 다음 명령을 사용하면 2,048회까지 저장된 파라미터·Adam·step·사용 이력에서 이어진다. `--until`은 절대 목표 step이며, `--minutes`는 이번 실행 구간의 시간 한도다.

```bash
taskset -c 0-11 env JAX_PLATFORMS=cuda OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  own/baseline/.artifacts/env/phasecoder-gpu/bin/python -IBu \
  own/baseline/local/by_model/phasecoder/phase_pipeline_train.py clean --until 4096 --minutes 55
```

### 실녹음 평가와 논문 표 1

| 데이터 | 논문 MAE / Acc@10 | 독립 Small 2,048회 MAE / Acc@10 | 차이(독립 − 논문) | 독립 평가 분모 |
|---|---:|---:|---:|---|
| RSL Dev | 22.12° / 28.03% | 89.82° / 6.93% | +67.70° / -21.10%p | 25,919개 녹음 전체를 추론, 활성 창이 있는 25,843개 녹음·160,746창으로 채점 |
| RSL Test | 27.77° / 45.73% | 89.69° / 8.45% | +61.92° / -37.28%p | 80개 녹음·13,135개 활성 창 |
| LOCATA | 12.87° / 40.00% | 90.52° / 5.05% | +77.65° / -34.95%p | 31개 녹음·522개 활성 창, Dev/Eval 동일 가중 |

RSL의 208,721개 Dev 창과 35,064개 Test 창 전체를 추론했다. Dev는 SHA-256 검증을 마친 원본을 스트리밍했고 이전 캐시의 여섯 위치에서 PCM 바이트가 일치했다. RSL 주 지표는 기존 WebRTC 활성 마스크·외부 화자 수를 쓴 녹음별 macro다. LOCATA 주 지표는 기존 외부 화자 수와 할당 규칙을 사용했다. 같은 실녹음의 native 출력으로 보아도 Test의 quiet 16,659개 중 16,627개를 활성으로 예측했다. 논문은 RSL 26,199개와 LOCATA 30개를 기술한다. 저자의 정확한 파일 목록·활성 마스크·scorer와 Small 가중치는 미확보다. RSL·LOCATA 모두 Practical 공차(MAE ±1°, Acc@10 ±2%p) 밖이다. 공식 PhaseCoder 0/7, 전체 Practical 69/126·Strict 35/126, Nemotron Table 1 12/24·확장 16/32, Gemma G3 8/8·Adam 11,000을 유지한다. [논문 표 1](https://arxiv.org/html/2601.21124v2#S4) · [실제 출력과 분모](audit/phase-learning-20261211/clean-2048/real/endpoint.json) · [체크포인트별 차이](audit/phase-learning-20261211/clean-2048/comparison.json)

연속 관찰한 방 묶음 51개 모두에서 미사용 clean 방에 가장 자주 출력한 방향이 그 묶음 학습 표본의 상위 사분위 빈도에 속했다. 37개 방향의 두 빈도 벡터 간 Pearson 상관계수 중앙값은 0.774였다. 해당 학습 빈도는 각 update에서 실제로 뽑은 위치를 speech dropout 전 기준으로 계산한 값이다. [묶음별 입력·출력 히스토그램](audit/phase-learning-20261211/block-priors/)

실녹음 재채점은 다음 명령으로 재실행할 수 있다. 임시 Dev PCM 캐시 없이 원본 TAR에서 읽는다.

```bash
py=own/baseline/.artifacts/env/phasecoder-gpu/bin/python
pc=own/baseline/local/by_model/phasecoder
run=own/baseline/audit/phase-learning-20261211
ckpt=own/baseline/audit/phase-pipeline-20261211/training/clean/weights-2048.npz
archive=own/baseline/.artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz
env JAX_PLATFORMS=cpu "$py" -IBu "$pc/phase_small_endpoint.py" "$ckpt" dev test locata \
  --archive "$archive" --dev-probes "$run/rsl-cache-verification.json" --output "$run/clean-2048/real"
env JAX_PLATFORMS=cpu "$py" -IB "$pc/phase_pipeline_compare.py" endpoint \
  --folder "$run/clean-2048/real" --checkpoint "$ckpt"
env JAX_PLATFORMS=cpu "$py" -IB "$pc/phase_training_receipt.py" --real-summary 2048
```

### 같은 표본과 예산에서 본 RIR·학습률 효과

네 조건을 같은 Small 초기값, 32개 학습 방, 512개 장면, 배치 16, 2,304 update로 비교했다. 음원·배열 좌표·crop·정답·배치 순서를 고정했다. 모든 조건의 평가에는 같은 독립 16개 방을 사용했다. 활성 185개와 음성 부재 7개를 별도 집계했다. 표의 학습 loss는 부재를 포함한 512개 전체의 가중 교차엔트로피다. [입력 쌍 검증](audit/phase-learning-20261211/factorial/data.json) · [방 단위 대응 구간](audit/phase-learning-20261211/factorial/paired-effects.json)

| RIR / LR | 학습 loss | 독립 방, 기존 RIR /185 | 독립 방, 보정 RIR /185 | 직접파 /64 | 새 배열 /64 | 반사 방 /64 | 보정 평가의 활성 누락 /185, 부재 오경보 /7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 기존 / 기존 | 0.011 | 12 | 5 | 9 | 7 | 8 | 0, 1 |
| 기존 / 수정 | 0.010 | 8 | 9 | 9 | 7 | 8 | 0, 1 |
| 보정 / 기존 | 0.010 | 10 | 11 | 8 | 4 | 6 | 1, 1 |
| 보정 / 수정 | 0.009 | 11 | 15 | 7 | 2 | 5 | 1, 1 |

수정 LR은 보정 RIR 평가에서 기존·보정 학습 RIR 양쪽 모두 +2.16%p였다. 16개 방을 단위로 한 대응 bootstrap 95% 구간은 각각 [+0.54, +3.85], [+0.53, +4.26]%p다. 기존 RIR 평가에서는 각각 −2.16, +0.54%p였다. 훈련 RIR을 보정한 효과는 보정 평가에서 두 LR 모두 +3.24%p였고 구간은 모두 0을 포함했다. 방향 적중은 37개 방향 출력에서 골랐고 활성 누락은 38번째 no-source까지 포함했다. 학습 단계 2,304에서는 기존 LR도 최고값에 가깝다. 과거 12,287번째 update에서 발생한 약 10배의 LR 차이가 장기 성능에 주는 효과는 이 대조로 정량화할 수 없다. [A](audit/phase-learning-20261211/factorial/A/endpoint.json) · [B](audit/phase-learning-20261211/factorial/B/endpoint.json) · [C](audit/phase-learning-20261211/factorial/C/endpoint.json) · [D](audit/phase-learning-20261211/factorial/D/endpoint.json)

고정 표본 학습을 마친 동일한 Small에서 24개 학습 발화와 16개 평가 발화를 분리했다. 화자, 6마이크 배열, 32개 위치를 유지했다. 발화당 한 구간을 반복하면 512회 후 학습 768/768, 미사용 발화 66/512였다. 같은 24개 발화에서 유성 구간 후보 31,237개 중 매 update에 두 구간을 뽑아 32개 위치에 균등하게 배치하면 1,536회 후 미사용 발화 70/512였다. 공통 초기값은 53/512, 여덟 방위 중 균등 선택의 기대 적중 수는 64/512다. [고정 구간](audit/phase-learning-20261211/utterance-small/step-00512.json) · [변경 구간](audit/phase-learning-20261211/utterance-fresh-small/step-01536.json)

방 묶음 제시 순서를 별도로 통제했다. GPU 544번째 Adam 상태에서 시작해 같은 65,536개 입력을 CPU에서 각각 128회 학습했다. 방 묶음을 연이어 보이는 조건과 네 묶음을 교차하는 조건에서 음성·RIR·dropout·정답·LR·각 미니배치 구성은 같았다. 교차 제시 시 미사용 깨끗한 방의 native 적중은 10→17/188, 원형 MAE는 92.03→88.16°였다. 간섭 방에서는 17→7/172, 84.33→89.57°였다. 본 학습 설정은 이 단일 대조로 바꾸지 않았다. [동일 출발 상태](audit/phase-learning-20261211/scene-order/inputs.json) · [개발 결과](audit/phase-learning-20261211/scene-order/comparison.json)

**실제 중단 원인도 수정했다.** 1,088회 다음 묶음의 방 2,179(4채널)에서 기존 생성기가 16개 배치 후보를 모두 소진했다. 첫 배치에서 기존 보정의 7번째 반복은 목표 1.41914초에 평균 1.41917초까지 맞췄지만, 두 음원의 T20은 각각 1.49413초와 1.34420초였다. 음원별 상한 1.42초를 첫 음원이 초과했다. 기존 보정이 성공한 경로는 같은 코드를 실행하고, 소진된 경우에만 벽 흡음률을 조정해 두 음원의 측정값을 함께 검사한다. 같은 방·마이크·음원·목표에서 1.37927초와 1.22918초가 나왔다. 방 번호와 원래 허용 범위를 유지해 1,088회 Adam 상태에서 재개했다. [기존 수렴 과정](audit/phase-learning-20261211/rir-boundary-original-trajectory.json) · [복구한 방 및 블록 SHA-256](audit/phase-learning-20261211/rir-boundary-recovery.json) · [빈 캐시에서 정상 진입점으로 재생성한 두 음원 RIR 해시](audit/phase-learning-20261211/rir-boundary-cold-replay.json)

승인한 Qwen GGUF 한 개(22,134,528,992바이트)를 NTFS에 보관했다. 원본과 보관본 SHA-256은 `ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61`로 일치한다. 원래 Qwen 경로는 마운트된 UUID `1897C4D00B061E53`의 보관본을 가리킨다. 재부팅 후 마운트가 필요하면 `udisksctl mount -b /dev/disk/by-uuid/1897C4D00B061E53`로 같은 보관 경로를 연다. 루트 여유는 이동 직후 8.44→30.57 GB였다. 12월 10일자 Git 임시 pack 14.04 GB와 loose 임시 객체 19개 3.39 GB도 확인했다. 이 파일들은 보존했다. [경로·해시·용량 원장](audit/phase-learning-20261211/storage.json)

## PhaseCoder 학습 데이터 검산과 재개 전 상태 · 2026-12-11

**공개 6M은 기존 학습 생성기의 직접파 154/160개, 잔향 음성 123/160개를 ±10° 안에서 식별했다. 같은 데이터를 본 독립 Small의 깨끗한 6채널 시험 성능은 5/64였다.** 좌표와 파형의 전반적인 불일치보다 고유 RIR의 재사용, 학습률 조기 감소, 실현 잔향과 목표값의 차이가 실측으로 확인됐다. 각각이 Small 성능 저하에 기여한 비율은 아직 모른다. 기준 커밋은 `2800f72799`다. 신규 GPU 업데이트는 0회이며 사용자 지정 재개 시점은 루트 여유 25 GB 확보 알림 이후다.

### 1. 학습 데이터와 recipe

논문 §3.1·3.2·4.1 및 Appendix A·B·G·H를 기준으로 삼았다. 공개 저장소에서 확인한 범위는 encoder, 특징 추출, 마이크 좌표 임베딩 및 6M 가중치다. Small 전용 optimizer 설정, 음원 목록 및 원래 simulator는 미공개다. 아래 후보 열에는 작성한 로컬 구현과 실제 검산 규모를 함께 적었다. [논문](https://arxiv.org/html/2601.21124v2) · [공식 코드](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa)

| 항목 | 논문 | 기존 독립 학습 | 재개 후보 및 이번 검산 | 차이와 조치 |
|---|---|---|---|---|
| 공간 장면과 250 ms 표본 | 고유 RIR 150만, 합성 후 snippet 400만 | 고유 음원별 다채널 RIR 5,504개, 방·물리 배열 2,752개. Small 분기당 서로 다른 dry crop 786,303개 | 음원 RIR과 dry crop을 고정한 400만 개 인덱스, 두 음원씩 75만 개 방을 결정론적으로 생성 가능. CPU 소형 검산에서 512회 추출, 실제 고유 장면 36개 | 이전에는 같은 RIR에 발화·좌표계·채널 순서를 계속 재추출했다. 400만은 정의한 표본 공간의 크기다. 전체 생성·학습은 대기 |
| 깨끗한 발화와 활동 | LibriSpeech, 세부 split·파일 수·voicing 규칙 미공개 | train-clean-100, Small 분기당 15,360발화·251화자. dev-clean 독립 화자 | 같은 split, 인덱스로 파일과 오프셋 고정. 고정 subset만 활동 구간을 선택 | 본 학습에는 RIR 지지와 5% dropout 적용. 목표 부재와 실제 조용한 음성을 구별 |
| 배열·마이크 | 3–8개, 지름 7–18 cm 구 안에 무작위 배치 | 8점 중 매번 3–8개 부분집합·순열, yaw 회전·반사. 360,928개 방별 부분집합 | 방마다 3–8개 배선과 전역 좌표 고정, 유효 중심 기준 거리 ≥0.1 m | 이전 부분집합 수에 같은 방 재사용 포함. 논문은 재배선·회전 증강을 특정하지 않음 |
| 방, 벽과 잔향 | 최대 10.5×10.5×5 m, 13종 재질, RT60 평균 0.47 s 및 범위 0.08–1.42 s | 3–10.5 × 3–10.5 × 2.5–5 m. 방마다 단일 역-Sabine 흡음률. 생성기 목표와 실제 T20 다름 | 13종 PRA 카탈로그에서 여섯 면별 추출, 1 kHz 흡음률 사용. 실제 RIR의 T20을 재측정하며 벽 손실 조정 | 재질명·대역·T20 계산법·면별 분포는 로컬 가정. 독립 방 12개 결과는 아래 표 |
| 음원 위치와 정답 | 무작위 위치, 최소 0.1 m. 사용 마이크 중심에서 방위·고도·거리 최근접 bin | 방 안 균일, 방위 atan2(y,x), 고도 atan2(z, 수평거리), 거리 m | 기존 생성기 160개에서 원래 방 좌표와 변환 좌표의 마이크별 거리 및 세 target 검산. 28/160개는 6 m 초과로 마지막 거리 bin | 마이크 임베딩의 polar angle과 정답 elevation은 별개. 거리 상한 초과는 Appendix B 최근접 bin 규칙 유지 |
| convolution·크기 | ISM RIR과 음성 합성. 원래 gain·초기 이력·RIR 절단 세부 미공개 | 16 kHz, 4,000샘플, FFT overlap-save, 과거 dry 이력, ISM order ≤100, RIR ≤1.792 s, float16 저장 후 float32 렌더 | 같은 파형 계약. 160장면의 원음·RIR·실제 JAX 혼합 파형 보존, 독립 float64 선형 합성과 비교 | 최대 절대 오차 3.95×10⁻⁵ 미만, 최대 상대 L2 7.44×10⁻⁵ 미만. 실녹음 gain 조정 없음 |
| 잡음·clean/noisy | Freesound, −5~+15 dB, 음성·잡음 독립 5% drop. clean 후 noisy | ESC-50 fold 1–4 사용, 별도 음원 위치와 RIR. 독립 Small 12,288회는 clean | 동일한 공개 대체 음원. 이번에 같은 16장면에서 음성·잡음·혼합 각각 16/16 비영, 둘 다 제거하면 16/16 영파형 확인 | 원본 Freesound 목록·실제 SNR 정규화 기준 필요 |
| optimizer·loss | AdamW, CE 방위/고도/거리 가중 1/1/0.5, global batch 512 | 공식 구조 Small·6M은 같은 CE. batch 64, 누적 1. 보조손실 변형은 별도 | 본 학습은 32×16 microbatch 평균 후 AdamW 1회. float32, clipping 없음. β=(0.9,0.999), ε=1e−8, weight decay=1e−4 | β·weight decay·정밀도는 로컬 가정. 동일한 512개 선형 CE 표본의 평균 gradient 차이 2.23×10⁻¹⁶ 미만, AdamW 상태·변화량 차이 0. 실제 encoder 누적 업데이트는 대기 |
| LR·warm-up | 2,000 warm-up. clean 1e−4→1e−5, 명목 cosine 150만 step. noisy 1e−5→9e−6 | warm-up 중에도 cosine 감소, 12,288회에 최저점. 실제 update 12,287에서 1.00000015e−5 | update 2,000에서 1e−4, 12,287에서 9.99895e−5, 670,000에서 6.26076e−5 | scheduler를 optimizer update 단위로 복원. noisy 2,000 warm-up과 단계별 Adam 초기화는 로컬 가정 |
| checkpoint·중단 | clean은 validation loss 상승 시 670k에서 종료, noisy 30k. TPU v5p 8개에서 14일+17시간 | Small 3개 각각 12,288회 종료. 무작위 6M은 4,096회 종료 | 같은 시드에서 독립 실행. Adam·step·샘플/RIR 사용 비트맵을 원자적으로 저장. clean→noisy는 선택한 clean step 명시 | 공개 recipe의 Small 적용 범위와 정확한 선택 규칙은 저자 확인 필요 |

독립 방 12개에서 위치, 음원 및 마이크 좌표를 고정했다. 아래 수치는 두 음원씩 24개 RIR이다. T20은 다채널 에너지 감쇠 −5~−25 dB의 기울기로 추정했고 T30은 −5~−35 dB에서 별도로 측정했다. 논문 범위는 실제 생성 결과와 비교했으며, 측정법 자체의 동등성은 미확인이다. [샘플별 결과](audit/phase-pipeline-20261211/held-materials.json)

| 벽 흡음 설정 | 목표 대비 T20 평균 절대오차 | 논문 범위 밖 T20 | 목표 대비 T30 평균 절대오차 |
|---|---:|---:|---:|
| 기존 단일 흡음률 | 0.107 s | 4/24 | 0.165 s |
| 첫 13재질 후보, 목표 흡음률만 적용 | 0.472 s | 8/24 | 0.553 s |
| 실현 RIR을 측정해 벽 손실을 조정한 후보 | **0.027 s** | **0/24** | **0.082 s** |

동일 dev-clean 발화 96개에 기존·수정 RIR을 각각 적용했다. 공개 6M 방향 적중은 62→69개, 방 단위 95% 구간은 −2.08~+17.71%p였다. 위상차 단독은 56→56개였다. 잔향 오차 감소는 확인됐고 모델 정확도 개선은 불확실하다. [대응 표본](audit/phase-pipeline-20261211/material-transfer.json) · [방 단위 구간](audit/phase-pipeline-20261211/material-transfer-paired.json)

### 2. 공간 정보와 학습 가능성

방위 정확도는 연속 정답과의 원형 거리 ≤10°다. 공개 6M의 ‘방향’은 37개 방향 bin 중 최댓값을 택한다. ‘실제 출력 적중’은 no-source가 최댓값인 활성 창도 분모에 넣는다. 기존 학습·미사용 방에서 각각 80개 장면을 추출했다. 미사용 방에서도 같은 학습 발화 풀을 사용해 방 효과를 분리했다. [원본·RIR·실제 혼합 파형](audit/phase-pipeline-20261211/physical/) · [장면별 정답과 예측](audit/phase-pipeline-20261211/physical.json)

| 입력 | 활성 창 | 위상차 방향 | 공개 6M 방향 | 공개 6M 실제 출력 적중 |
|---|---:|---:|---:|---:|
| 동일 장면 직접파 | 160 | 149 | 154 | 117 |
| 동일 장면 잔향 음성 | 160 | 122 | 123 | 115 |
| 생성기 실제 noisy 분포, dropout 포함 | 155 | 88 | 89 | 84 |

기존 Small의 실제 optimizer 입력도 별도로 복원했다. 0부터 센 step 5·3,087·6,144·9,219·12,258에서 64개씩 원래 순서로 재생하고 배치마다 같은 위치 16개를 저장했다. 활성 79개 중 위상차는 **56개**, 공개 6M은 **61개**를 ±10° 안에서 맞혔다. 공개 6M이 방향을 실제 출력한 창은 73개였다. 원래 sampler와 추적용 sampler의 모든 기존 반환 배열은 일치했고 JAX 파형과 독립 선형 합성의 최대 차이는 3.58×10⁻⁷이었다. [실제 배치·정답·예측](audit/phase-pipeline-20261211/consumed.json) · [실제 학습 파형](audit/phase-pipeline-20261211/consumed/)

직접파의 마이크 쌍 TDOA 중앙 절대오차는 학습 방 0.040, 미사용 방 0.037샘플이었다. 160개의 실제 target 중 활성으로 표시됐는데 해당 창에 음성이 도달하지 않은 사례는 0개였다. 기준 회전 배열은 공개 6M이 활성 118/118개 방향을 맞혔다. 이 기준의 활성 RMS 중앙값은 0.0252였다. 이번 잔향 학습 방은 0.0290, 실녹음 RSL Dev/Test 및 LOCATA는 각각 0.00434/0.00968/0.00195였다. 실녹음 표본은 Dev 320창, Test 320창, LOCATA 248창이며 로컬 활성 마스크를 사용했다. Dev는 보관된 원음 중 SHA-256이 일치한 거리별 표본이다. 공식 학습 gain 분포와 실녹음 RT60은 미공개다. [크기·clipping·STFT·위상·coherence·TDOA·배열 간격](audit/phase-pipeline-20261211/distributions.json) · [기준 배열](audit/phase-pipeline-20261211/known-yaw.json) · [음성·잡음 개입](audit/phase-pipeline-20261211/source-intervention.json)

| 모델 | 데이터 조건 | 누적 학습 노출 | Training 성능 | 독립 개발 성능 | 판정 |
|---|---|---:|---|---|---|
| 기존 Small, 전체 CE | 과거 고정 원형 배열, 1,152개 예제 | 750 update 시점 | 방위 exact 100%, MAE 0°, loss 0.0395 | 같은 음원이 위치별로 반복되고 단채널에서도 위치 식별 가능 | 암기 가능. 공간 일반화 근거 부족 |
| 기존 공식 구조 Small | 기존 다양한 방에서 학습, 이번 고정 6채널 직접파로 새 평가 | 786,432 | 마지막 학습 loss 6.811. 이번 고정 패널 **5/64**, 고도·거리 exact 각각 0/64 | 새 방·배열·화자 복합 패널 **6/64** | 고정 패널에 새로 적합하기 전의 전이 성능 |
| 기존 무작위 초기화 6M | 동일 비교 | 262,144 | 마지막 학습 loss 6.808. 고정 패널 **0/64**, 출력 방위 1종 | 복합 패널 **0/64** | 전이 실패 |
| 위상차 물리 추정 | 위와 같은 파형·좌표·scorer | 0 | 고정 패널 **64/64** | 복합 패널 **64/64**, 0 dB 방해음 **8/64** | 직접파의 방향 식별 가능성 확인 |
| 새 고정 subset Small·무작위 6M | 같은 비공면 6채널, 8방위×2고도×2거리×2발화 | **각 0** | 신규 학습 전 | 적합 후 개발 성능 미측정 | 저장 공간 알림 대기 |

고정 패널의 36방향 균등 무작위 기대값은 8.33%, 학습 label prior·고정 0°·다수 클래스는 각각 12.50%, 위상차 출력을 섞은 대조는 9.38%였다. 13개 패널에 입력 해시와 방향·고도·거리, logit 변화량, 출력률을 보존했다. 배선 변경은 같은 순열을 파형과 좌표에 함께 적용했다. 방 크기와 벽 반사는 잔향 anchor에서 각각 하나씩 바꿨다. 새 화자 비교에는 다른 녹음의 발화 내용 차이도 포함된다. 고정 subset을 새로 학습한 뒤 처음 무너지는 요인은 아직 결정할 수 없다. [고정 subset 정의](audit/phase-pipeline-20261211/subset-manifest.json) · [전체 패널과 대조군](audit/phase-pipeline-20261211/subset-controls.json)

### 3. 실제 학습량과 계산 비용

| 모델 | 실제 optimizer update | 유효 batch | 누적 노출 | 고유 음원 RIR | GPU 시간과 recipe |
|---|---:|---:|---:|---:|---|
| 논문 명목 clean | 670,000 | 512 | 343,040,000 | 전체 학습 데이터 1,500,000 | 8 TPU v5p, 14일 |
| 논문 명목 noisy | 30,000 | 512 | 15,360,000 | 단계별 고유 수 미공개 | 같은 TPU, 17시간 |
| 공식 구조 Small · 기존 | 12,288 | 64 | 786,432 | 5,504 | 개별 GPU시간 미기록, 로컬 |
| 위치 수정 Small · 기존 | 12,288 | 64 | 786,432 | 5,504 | 개별 GPU시간 미기록, 변형 |
| 위치 수정·보조손실 Small · 기존 | 12,288 | 64 | 786,432 | 5,504 | 개별 GPU시간 미기록, 변형 |
| 무작위 초기화 6M · 기존 | 4,096 | 64 | 262,144 | 5,504 | 개별 GPU시간 미기록, 로컬 |
| 새 고정 Small·6M / 연속 Small | 0 | 예정 64 / 512 | 0 | 학습 소비 0 | 신규 학습 0 GPU시간 |

Small 한 분기는 논문 명목 clean 노출의 0.229%다. 실제 고유 RIR은 한 분기에서 평균 142.88회 재사용됐다. 독립 6M은 5,120발화·251화자·262,103개 고유 dry crop, RIR당 평균 47.63회였다. 3개 Small 분기는 같은 추출 순서를 공유한다. 논문이 보고한 400만은 합성 결과의 snippet 수이며 논문 고유 원본 발화 수는 알 수 없다. [학습 샘플 선택 재생](audit/phase-pipeline-20261211/exposure.json)

2개 CPU worker가 검산용 독립 방 12개·음원 RIR 24개를 **10.81초**에 생성했다. 프로세스 시작을 포함하며 기존 단일 worker의 T20을 전부 동일하게 복구했다. 이 작은 측정값을 그대로 외삽하면 한 번의 75만 방 생성에 약 **188시간**이다. 64개 방을 32 update마다 교체하는 현 구현에서 700k update의 방 생성은 약 140만 회이며 같은 속도로 약 **350시간**이다. 이는 RIR 생성만의 규모 추정이다. 디코딩, 디스크, GPU 역전파 및 체크포인트 I/O를 포함한 끝단 시간은 미측정이다. 기존 캐시 기반 B512 12-step 벤치 결과를 이번 GPU 소요시간으로 외삽하지 않았다. 실제 학습기는 업데이트마다 표본 수, 벽시계 처리량, 생성·로더 대기, GPU/RAM, checkpoint 시간과 크기를 기록한다. [CPU 실측](audit/phase-pipeline-20261211/producer-timing.json) · [결정론·누적 연산 검산](audit/phase-pipeline-20261211/stream-check.json)

### 4. 공식 재현 상태

수치는 MAE° / Acc@10% 순이다. 최종 열의 숫자는 보존된 마지막 실측이다. 이번에는 공개 6M 실녹음 추론이나 기존 PASS 69조건을 재실행하지 않았다. 허용 공차는 MAE ±1°, Acc ±2%p, DER ±0.5%p다.

| 모델 · 조건 ID (`phasecoder-` 접두어) | 논문 | 기존 실측 = 마지막 실측 | 절대 차이 | 프로토콜 · 판정 |
|---|---:|---:|---:|---|
| 공개 6M · RSL Dev · 41534eecf1a97d19 | 4.33 / 95.54 | 4.67 / 97.67 | 0.34 / 2.13 | 저자 목록·활성 마스크 미확인. Acc 공차 0.13%p 초과 |
| 공개 6M · RSL Test · dc7ab2d6036ceff6 | 11.63 / 82.31 | 16.63 / 74.47 | 5.00 / 7.84 | 저자 활성 마스크·no-source 규칙 미확인 |
| 공개 6M · LOCATA Tasks 1·2 · 5ae45567aeca9d7a | 7.44 / 86.96 | 9.65 / 70.50 | 2.21 / 16.46 | Task 2의 14개 ID와 overlap decoder 미확인 |
| 공개 6M · LOCATA 이동 Task 3 · 43d14d5387a7d3bd | 9.85 | 10.98 | 1.13 | 8개 녹음, 발화 마스크·시간 집계 미확인 |
| 독립 Small · RSL Dev · 93edd60c57a3e67a | 22.12 / 28.03 | 90.07 / 7.01 | 67.95 / 21.02 | 공식 가중치 미확보, 독립 학습 공차 밖 |
| 독립 Small · RSL Test · 66dee0996bed961e | 27.77 / 45.73 | 90.38 / 8.86 | 62.61 / 36.87 | 동일 |
| 독립 Small · LOCATA · c683d08799e3d716 | 12.87 / 40.00 | 61.91 / 3.01 | 49.04 / 36.99 | 동일 |

위 6M의 앞 세 행은 외부 활성 및 정답 화자 수를 사용한 방향 점수다. 공개 native head의 출력은 단일 공간 표현에서 나온다. 실제 native 출력으로 전체 활성 중 방향을 맞힌 창은 Dev 155,454/160,746, Test 9,411/13,135, LOCATA 168/522였다. 출력한 활성 창에서의 조건부 매칭 MAE는 각각 4.55°, 12.01°, 6.58°다. native 출력률은 각각 98.65%, 88.17%, 39.66%, 정숙 창 FPR은 26.00%, 3.19%, 0.58%였다. 추정 VAD·화자 수를 적용한 LOCATA는 421/522, 정답 활성·화자 수 및 로컬 피크 매칭은 426/522였다. gain·위상차 결합 점수는 로컬 변형이다. 저자가 dominant source, 시간 분리, 복수 후보, 겹침 포함 여부 및 순열 매칭 중 무엇을 사용했는지 미확인이다. [저장된 native·oracle·추정·gain 결과](audit/phase-reference-20261211/real.json) · [조건별 원장](evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv)

Nemotron Table 1은 실측 18/24조건이 DER 공차 내, 공식 입력까지 확인한 Practical PASS는 12/24이며 확장 원장은 16/32다. AliMeeting Near·NOTSOFAR-1 MHM 6조건은 저자의 채널 목록·정렬·혼합 가중치·정규화·최종 mono 해시가 필요하다. DIHARD III/SRE2000 6조건은 LDC2022S14 및 LDC2001S97의 승인 음원·manifest가 필요하다. 로컬 DIHARD 목록에는 설명과 주석만 확인했고 기존 요청에 대한 새 답변은 확인되지 않았다. Gemma는 로컬 Adam 11,000회·평가 24/24·G3 8/8, 공식 0/24다. 저자 SFT 데이터·adapter·spatial projector·평가 자산이 필요하다. Practical **69/126**, Strict **35/126**, 공식 PhaseCoder **0/7**. 정본 원장 파일을 기준 커밋과 바이트 비교했고 기존 독립 체크포인트 해시를 대조했다. [보존 확인](audit/phase-pipeline-20261211/preservation.json) · [Nemotron 24조건별 실측](audit/protocol-recovery-20261211/conditions.csv)

### 5. 연구용 위상차 평가

새 방 32개, 활성 768창·정숙 576창에 동결된 같은 VAD와 화자 수 추정기를 사용했다. 방향 적중은 한 창에서 적어도 한 명, 두 화자 모두 적중은 서로 다른 예측·정답을 일대일로 매칭한 결과다.

| 모델 | 방향 적중 | 출력률 · noise FPR | 두 화자 모두 | 시스템 지연 | 공식 모델 여부 |
|---|---:|---:|---:|---:|---|
| 위상차 단독 | 463/768 | 92.58% · 6.77% | 9/192 | CPU 1.45 / GPU 0.79 ms | 연구 구현 |
| Small + 위상차 | 453/768 | 동일 | 10/192 | CPU 3.69 / GPU 0.99 ms | 연구 변형 |
| 공개 6M + 같은 검출·화자 수 | 406/768 | 동일 | 7/192 | 공개 encoder만 GPU 0.53 ms. 이 조합 전체 미측정 | 가중치 공개, 시스템 로컬 |
| 공개 6M + 위상차 | 475/768 | 동일 | 13/192 | CPU 7.18 / GPU 1.33 ms | 연구 변형 |

6M 결합 − 위상차 단독의 방 단위 paired bootstrap 10,000회 결과는 전체 **+1.56%p [−0.91, +4.09]**, 단일 화자 **+2.78 [+0.34, +5.50]** (335→351/576), 두 화자 중 한 명 이상 **−2.08 [−8.78, +4.65]** (128→124/192), 두 명 모두 **+2.08 [−1.71, +5.70]**이었다. 54개 별도 녹음 overlay에서도 전체 +0.58 [−1.44, +2.49], 단일 화자 +2.08 [+0.16, +3.97]이었다. 구간은 지표별이며 다중비교 보정은 적용하지 않았다. 두 시스템 모두 speech miss 57/768, false-positive 39/576, 화자 수 일치 911/1,344였다. 겹침 전체 복원과 전체 적중 이득은 입증되지 않았다. [대응 비교 원자료·구간](audit/phase-pipeline-20261211/paired.json)

4채널 batch 1 기준 위상차 단독·6M 결합의 방향 경로는 각각 약 0.003·1.960 GFLOPs, 별도 Silero VAD는 공통 5.44M MAC/창이다. 지연에는 VAD IPC·화자 수 추정·decode가 포함된다. GPU allocator peak는 각각 64.1·92.8 MiB다. 두 연산을 FLOP/MAC 하나로 맞추면 VAD는 약 0.0109 GFLOPs 추가이며, count·매칭 CPU 부동소수점 연산은 별도 계수하지 않았다. [단독 비용](audit/phase-reference-20261211/cost-gpu-physics.json) · [결합 비용](audit/phase-reference-20261211/cost-gpu-release_physics.json)

### 재개 명령

저장소 루트에서 같은 명령을 반복하면 완료한 optimizer step의 상태에서 이어진다. 첫 작업은 같은 고정 subset에서 두 모델을 각각 학습하는 것이다. 2,048은 진단 예산의 상한이며 공식 학습량이 아니다. 실제 성능과 전이 패널을 읽은 뒤 단일 Small clean 경로의 다음 구간을 실행한다. 각 명령은 기본 45분 세그먼트이며 가용 공간, 기존 20 GB 하한, RAM/PSI 및 GPU lease를 확인한다. 새 상태는 `audit/phase-pipeline-20261211/training/`에 저장한다. 완료한 데이터 검산에는 GPU가 사용되지 않았다. [배치·시뮬레이터 수정](local/recipes/phasecoder_1p5m_retrain_20261202.py) · [RIR·음성 샘플러](local/by_model/phasecoder/phase_pipeline_stream.py) · [학습과 재개](local/by_model/phasecoder/phase_pipeline_train.py) · [캐시 재개 검산](audit/phase-pipeline-20261211/cache-check.json)

```bash
py=own/baseline/.artifacts/env/phasecoder-gpu/bin/python
pc=own/baseline/local/by_model/phasecoder
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -IBu "$pc/phase_pipeline_train.py" fixed-small --until 2048 --minutes 45
"$py" -IBu "$pc/phase_pipeline_train.py" fixed-medium --until 2048 --minutes 45
```

고정 subset에서 방향 학습을 확인한 후의 첫 연속학습 구간은 `"$py" -IBu "$pc/phase_pipeline_train.py" clean --until 256 --minutes 45`다. 이후 동일 stage에서 `--until`을 늘린다. clean을 선택한 뒤에만 `noisy --parent-step <clean step> --until <noisy step>`을 사용한다. 저장한 Small은 기존 독립 평가기로 채점한다. 다음 명령의 디렉터리는 그때 생성되는 체크포인트마다 분리한다. RSL Dev에는 원본 아카이브에서 만든 검증 캐시가 필요하다. 캐시가 없으면 공개 아카이브가 읽기 전용으로 연결된 시점에 아래 준비 명령을 실행한다. 캐시에 약 13.36 GB가 필요하다.

```bash
stage=clean
step=256
run=own/baseline/audit/phase-pipeline-20261211/training/$stage
"$py" -IB "$pc/phase_small_endpoint.py" "$run/weights-$step.npz" test locata --output "$run/eval-$step"
cache=/dev/shm/phase-final-reference-rsl
if [ ! -f "$cache/complete.json" ]; then
  "$py" -IB "$pc/phase_rsl_cache.py" "$cache" --archive own/baseline/.artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz
fi
"$py" -IB "$pc/phase_small_endpoint.py" "$run/weights-$step.npz" dev --cache "$cache" --output "$run/eval-$step"
"$py" -IB "$pc/phase_pipeline_compare.py" endpoint --folder "$run/eval-$step" --checkpoint "$run/weights-$step.npz"
```

## PhaseCoder 공개 JAX 검증 및 독립 평가 · 2026-12-11

| 검증 항목 | 공식 JAX | 기존 로컬 | 수정 로컬 | 최초 차이 및 원인 | 수정 후 결과 |
|---|---|---|---|---|---|
| 마이크 위치와 패치 | 프레임 우선 패치, 마이크별 위치 반복 | 동일 | 매 프레임에 채널 순서대로 위치 배치 | 4채널 33프레임 중 96/132개 불일치 | 3·4·5·7·8채널의 원순서와 재배선에서 모두 0건 |
| QKV·Transformer | 2 heads, head당 256, QKV 각각 256×2×256, scale 1/16 | 동일 | 동일 | 측정한 attention·블록·MLP·헤드 출력 차이 0 | Small 1,533,253개 파라미터 |
| CE 입력·가중치 | 추론은 softmax 확률, 논문은 방위·고도·거리 CE에 1·1·0.5 | softmax 전 logits로 표본 평균 | 동일 | 독립 one-hot CE와 로컬 index CE 모두 7.655753. 이중 softmax 대조는 7.794898 | gradient 최대 절대차 5.96×10⁻⁸ |
| 고도·거리·부재 | 마이크 극각은 수평 90°, 음원 고도는 수평 0°, 거리는 m | 동일 | 동일 | 좌표계·단위 차이 미검출 | 경계, ±180°, 부재 클래스 37·17·12 통과 |
| 동일한 AdamW 첫 업데이트 | 공개 forward의 확률을 독립 미분 | log-softmax 미분 | 동일 설정 | 가장 큰 차이는 첫 블록 key bias의 10⁻⁹ 수준 gradient | 전체 업데이트 상대 L2 차이 0.104%, 최대 절대차 1.77×10⁻⁵ |

| 모델 | RSL Dev MAE/Acc | RSL Test MAE/Acc | LOCATA MAE/Acc | Speech coverage | Noise FPR | 비oracle 실행 여부 |
|---|---:|---:|---:|---:|---:|---|
| 논문 Small 목표 | 22.12 / 28.03 | 27.77 / 45.73 | 12.87 / 40.00 | 미보고 | 미보고 | 미확인 |
| 공식 구조 Small, 새 독립 학습 | 90.07 / 7.01 | 90.38 / 8.86 | 61.91 / 3.01 | 100.00% | 100.00% | 실행, native |
| 위치 대응 수정 Small | 90.06 / 6.94 | 89.46 / 12.03 | 63.59 / 3.13 | 100.00% | 100.00% | 실행, native |
| 위치 수정 + 보조 손실 warm-up | 89.95 / 6.99 | 89.88 / 12.78 | 76.44 / 1.80 | 100.00% | 100.00% | 실행, native |
| 6M 무작위 초기화 대조, 4,096회 | 89.96 / 6.96 | 90.00 / 20.00 | 89.23 / 0.00 | 100.00% | 100.00% | 실행, native |
| A. 기존 결합 모델의 Small 인코더 단독 | 89.77 / 6.92 | 89.35 / 4.98 | 108.43 / 1.94 | 0.45% | 0.47% | 실행, native |
| B. 위상차 단독 | 6.12 / 96.61 | 24.55 / 70.53 | 10.01 / 67.03 | 82.89% | 0.13% | 실행, 음성·화자 수 추정 |
| C. A + 위상차 | 6.26 / 95.94 | 24.93 / 70.25 | 9.61 / 74.20 | 82.89% | 0.13% | 실행, 음성·화자 수 추정 |
| D. 공개 6M | 4.67 / 97.67 | 16.63 / 74.47 | 9.65 / 70.50 | 88.17% | 3.19% | 실행, native |
| E. 공개 6M + 위상차 | 4.56 / 98.82 | 15.55 / 77.71 | 8.84 / 74.42 | 82.89% | 0.13% | 실행, 음성·화자 수 추정 |
| 공개 6M + 음성 구간 RMS gain | 4.60 / 98.48 | 16.31 / 74.93 | 9.76 / 71.27 | 89.04% | 3.27% | 실행, native |

MAE는 도, Acc는 ±10° 적중률(%)이다. 앞 세 열은 외부 활성 구간·정답 화자 수를 사용한 방향 점수다. RSL은 녹음별 평균이고 LOCATA는 Tasks 1·2의 녹음별 평균을 dev/eval에 같은 비중으로 합쳤다. 뒤 두 열은 같은 RSL Test 활성 13,135개와 비활성 16,659개 창에서 **정답 없이 실제 출력한 비율**이다. RSL의 비활성 기준은 현지에서 재구성한 WebRTC VAD다. A는 기존 위상차 결합에 사용한 `yaw_ce-5120` 가중치다. D의 다화자 외부 K 채점에는 공개 점수에 로컬 피크 판독을 적용했다. 원저자 Small 체크포인트, 학습 자산, 평가 목록·scorer는 미확보 상태다. Small의 논문 재현은 보류한다. Practical 69/126, Strict 35/126, Nemotron 16/32, Gemma Adam 11,000 및 G3 8/8을 보존했다. [전체 실녹음 결과](audit/phase-reference-20261211/real.json) · [원장·체크포인트 검증](audit/phase-reference-20261211/verification.json)

### 구현과 학습에서 확인한 원인

- 공개 JAX에 Appendix H 설정만 주입했다. 동일 가중치·동일 특징 주입과 원시 PCM부터 시작한 경로에서 CLS, Q/K/V, 출력 사상, 두 Transformer 블록, LayerNorm, 공간 MLP 및 세 헤드의 관측 출력은 일치했다. Attention 출력 커널은 2×256×256, 두 residual 뒤에 LayerNorm(ε=10⁻⁶), FFN은 ReLU다. Dense 계열 기본 커널은 LeCun normal, CLS는 Glorot uniform, bias 초기값은 0이다. 독립 SciPy STFT와 공식 STFT의 최대 magnitude 오차는 2.24×10⁻⁸, 유효 bin의 최대 wrapped phase 오차는 2.29×10⁻⁵ rad였다. 학습 창은 고정 길이로 표본별 동일 가중치를 주며, 시간축 STFT 패딩은 별도 분류 정답을 만들지 않는다. [공식 코드](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa) · [논문 §3.1·3.2, 부록 A·B·H](https://arxiv.org/html/2601.21124v2) · [텐서·AdamW 대조](audit/phase-reference-20261211/reference.json)
- 33프레임에서 공개 코드의 위치 불일치는 채널 수 3·4·5·7·8에 대해 66/99, 96/132, 132/165, 198/231, 224/264였다. frame-major 위치 배치를 적용해도 순차 위치 임베딩이 채널 순서를 구별한다. 기존 Adam 98,656의 익숙한 배열을 재배선하면 원형 Acc가 82.2%에서 14.4%로 떨어졌다. 위치 대응 수정과 순차 임베딩 제거를 함께 적용하면 재배선 전후 예측이 전부 같아졌지만 정확도는 양쪽 모두 6.8%였다. 공개 6M 원형은 100.0%와 97.5%였다. 공개 추론 소스만으로 저자 내부 학습기의 패치 순서는 확정할 수 없다. [전체 인덱스](audit/phase-reference-20261211/indices.json) · [배선과 순차 임베딩 교차 실험](audit/phase-reference-20261211/binding-ablation.json)
- Adam 98,657에서 방위·고도·가중 거리의 공유 파라미터 gradient norm은 202.7·1,167.4·142.4였다. 방위·고도 cosine은 입력 사상 −0.842, 블록 1 −0.768, 블록 2 +0.116, 최종 CLS 표현 +0.223이었다. 공유 전체 cosine은 첫 배치 −0.813, 다음 배치 +0.414였다. 같은 Adam 상태에서 간섭을 투영·정규화하면 기존 배열의 첫 두 업데이트 정확도가 61.0→72.9%, 30.5→44.1%로 개선됐지만 32회 후에는 6.8%였다. 보조 손실을 계속 사용하는 warm-up도 독립 배열 일반화를 복구하지 못했다. [gradient·Adam 방향·32회 개입](audit/phase-reference-20261211/task-gradients.json)
- 무작위 초기화에서 원형·위치 수정·warm-up Small을 각각 **12,288회 연속**, 배치 64로 학습했다. 분기당 786,432개 표본을 추출했다. 학습 시 3~8채널, 위치·간격·순서·방·발화를 바꿨다. 새 4채널 방의 최종 Acc는 4.9·5.7·4.1%, 같은 데이터의 Small/6M 4,096회 Acc는 8.2·6.6%였다. 채널만 원래 RIR의 인덱스순으로 정렬한 별도 4,096회 대조는 9.0%였다. 이 비교에서 Small 용량이나 채널 순서 하나로 실패를 설명할 근거는 부족하다. 선형 배열은 거울 방향, 평면 배열은 고도 부호의 물리적 모호성이 있다. 독립 검증에는 배열 간격과 형상 변화도 포함했다. 논문은 배치 512로 clean 670k회 및 noisy 30k회를 기술한다. 저자 Small에도 이 일정이 적용됐는지는 미확인이다. RTX 5080에서 유효 배치 512(128×4)를 12회 측정했고, 마지막 8회의 중앙값은 업데이트당 82.2 ms였다. [연속 학습·고정 패널](audit/phase-reference-20261211/scratch-curve.json) · [동일 장면의 고정 채널 순서 학습](audit/phase-reference-20261211/ordered-curve.json)

### 잡음 전환 및 음성 검출

학습 생성기에서 직접 렌더한 8,192개 중 음성 단독 392개, 음성+방향성 잡음 7,405개, 잡음 단독 377개, 완전 무음 18개였다. 잡음 단독 377개 모두 파형이 남았고, 음성 부재 395개 모두 세 헤드의 정답이 37·17·12였다. 음성과 잡음은 독립적으로 5% 드롭하며 SNR은 −5~15 dB다. 공식 학습 원음의 레벨 분포는 공개되지 않았다. [지도 신호·RMS·peak·STFT](audit/phase-reference-20261211/training-supervision.json)

noisy 단계는 새 방 4·7채널 방향 Acc 50.0·73.6%를 확보한 **위상차 연구용 clean 모델**에서만 시작했다. 같은 Adam 상태와 같은 65,536개 새 혼합 표본에서 원래 가중 CE와 활동 균형 BCE 추가를 비교했다. 아래 결과는 독립 합성 1,344개 창(활성 768, 음성 부재 576)이다. 방향 Acc는 검출에 관계없이 방향을 반환했을 때, 전체 적중은 native 검출을 통과하고 맞혔을 때의 값이다. [체크포인트별 곡선](audit/phase-reference-20261211/noisy-curve.json) · [잡음 유형별 지표·ROC·PR](audit/phase-reference-20261211/noisy-validation.json)

| 체크포인트 | 검출 AUROC / AUPRC | 평균 부재 확률 음성 / 부재 | 방향 엔트로피(nat) | 강제 방향 Acc / 전체 적중 | Coverage / FPR | 완전 무음 / 방향성 잡음 FPR |
|---|---:|---:|---:|---:|---:|---:|
| 위상차 clean 4,096회 | .702 / .702 | .0001 / .333 | 2.38 | 56.9 / 56.9% | 100.0 / 66.7% | 0.0 / 100.0% |
| + noisy CE 1,024회 | .698 / .697 | .068 / .377 | 2.38 | 58.1 / 57.2% | 96.1 / 64.8% | 0.0 / 96.9% |
| + noisy CE와 균형 BCE 1,024회 | .698 / .697 | .342 / .563 | 2.38 | 57.7 / 8.2% | 9.4 / 5.9% | 0.0 / 8.3% |

균형 BCE는 방향 분포를 유지하면서 native 검출 기준점을 크게 옮겼다. 이 분기에서 37개 방향 확률의 합으로 판정하면 coverage는 99.6%, FPR은 66.0%였다. 독립 음성 검출을 도입하자 전체 홀드아웃에서 AUROC/AUPRC가 .982/.991이었고 RSL Test에서 .972/.976이었다. [확률 기반 판정과 음성 검출기 비교](audit/phase-reference-20261211/acoustics-holdout.json)

### 독립 방향·화자 수·gain 평가

개발 세트 4,050창에서 Silero 음성 임계값 0.08844와 조건부 겹침 임계값 0.16280을 고정했다. 독립 평가는 8,748창 중 활성 또는 완전 비활성으로 채점 가능한 7,835창이다. 학습/개발용 LibriSpeech train-clean-100 및 ESC fold 1–4와 홀드아웃 dev-clean 및 ESC fold 5를 분리했다. 각각 20·54개 별도 합성 스트림과, 세트당 7가지 조건별 192창을 사용했다. 실행기는 250 ms 다채널 파형과 마이크 좌표만 받아 0~2개 방향을 출력한다. [고정 설정](audit/phase-reference-20261211/calibration.json) · [홀드아웃 판정](audit/phase-reference-20261211/acoustics-holdout.json)

| C의 판정 조건 | 전체 활성 중 ≥1명 적중 | 두 화자 중 ≥1명 / 모두 적중 | 화자 수 정확도 | 누락 / 거짓 소스(정답 소스당) | 매칭 MAE |
|---|---:|---:|---:|---:|---:|
| 외부 활성 + 실제 화자 수 | 3,643/5,032 | 500/741 · 103/741 | 100.0% | 35.1 / 35.1% | 21.46° |
| 추정 활성 + 실제 화자 수 | 3,360/5,032 | 469/741 · 97/741 | 93.7% | 40.1 / 30.8% | 20.74° |
| 추정 활성 + 추정 화자 수, 실제 end-to-end | 3,624/5,032 | 553/741 · 30/741 | 70.5% | 36.7 / 45.0% | 13.61° |

매칭 MAE는 대응된 소스만 포함한다. 거리가 10°를 넘는 매칭은 누락·거짓 소스에 각각 한 건씩 들어간다. 실제 화자 수 조건에서 비활성 창은 K=0이다. 비oracle의 조용한 음성 출력은 174/192, 완전 무음·확산 잡음 오검출은 각각 0/192, 방향성 환경 잡음은 45/192였다. RSL Test에서 C의 native 대비 gate 적용은 비활성 오검출 11,415→21/16,659, 활성 출력 12,229→10,888/13,135, 전체 활성 방향 적중 9,234→8,676/13,135였다. E의 동일 gate는 9,599/13,135를 맞혔다. [조건별 분모·매칭 오차](audit/phase-reference-20261211/acoustics-holdout.json) · [실녹음 프레임 채점](audit/phase-reference-20261211/real.json)

홀드아웃에서 비oracle ≥1명 적중률은 A 7.0%, B 72.9%, C 72.0%, D 63.7%, E 75.2%였다. A·D에도 이 비교에서는 같은 음성 검출·화자 수를 적용했다. Small 표현을 다른 창과 교환한 C는 71.8%, 표현을 0으로 만든 C는 72.6%였다. 54개 독립 스트림의 겹침 조건을 방 단위로 10,000회 재표집했을 때 C−B는 −0.78%p(95% 구간 −1.91~+0.29), E−D는 +12.39%p(+9.89~+15.02)였다. 이 평가에서 위상차에 Small을 추가한 일반적 이득은 입증되지 않았다. [짝지은 녹음별 신뢰구간](audit/phase-reference-20261211/paired-ablation.json)

설정을 잠근 뒤 RIR을 새로 생성한 32개 방에서도 확인했다. 이전 20·54개 스트림의 화자를 제외한 LibriSpeech test-clean 화자 28명으로 1,344창을 만들었다. 같은 검출·화자 수를 사용했을 때 활성 768창의 적중은 B 463, C 453, D 406, E 475개였다. C−B는 −1.30%p(방 단위 95% 구간 −2.93~+0.13), E−D는 +8.98%p(+5.90~+12.30)였다. 새 방의 두 화자 192창에서 C는 125창에서 한 명 이상, 10창에서 두 명을 모두 맞혔다. 공개 6M native에 추정 음성 RMS를 붙이면 전체 활성 적중이 370→388/768, 배경 FPR은 18.1→19.4%였다. [방·화자·설정 해시](audit/phase-reference-20261211/fresh-rooms.json) · [새 방 결과](audit/phase-reference-20261211/acoustics-fresh.json) · [방 단위 신뢰구간](audit/phase-reference-20261211/fresh-paired-ablation.json)

RSL 정수 PCM은 32768로 나누며 LOCATA 31개 녹음의 원본은 모두 부동소수 PCM이었다. 독립 학습 음성의 RMS 중앙값은 .0309, 실녹음 활성 창은 RSL Dev .00528, Test .00833, LOCATA .00209였다. +6 dB의 동일 음성 32창에서 wrapped phase 오차 99백분위는 2.34×10⁻⁵ rad였고 공개 6M의 강제 방향은 13창에서 바뀌었다. 개발 지표(전체 활성 적중률 − 배경 FPR)가 선택한 전처리는 추정 음성에만 RMS gain을 적용한다. 목표는 −25 dBFS, gain 범위는 ±20 dB다. 공개 모델의 입력 크기 민감도는 관찰됐고, 원저자의 학습 레벨 분포는 미확인이다. [같은 PCM의 gain 실험](audit/phase-reference-20261211/gain-sweep.json) · [개발 세트 선택](audit/phase-reference-20261211/acoustics-config.json)

| 6M 전처리 | 독립 활성 적중 native / 확률합 | 배경 FPR native / 확률합 | gain > 1인 배경 창 |
|---|---:|---:|---:|
| 원본 | 54.35 / 58.53% | 7.17 / 24.72% | 0/2,803 |
| 고정 +12 dB | 52.86 / 54.57% | 16.91 / 39.56% | 2,803/2,803 |
| RMS | 66.04 / 66.43% | 20.30 / 53.76% | 2,663/2,803 |
| Peak | 61.51 / 61.92% | 29.93 / 54.05% | 2,801/2,803 |
| 추정 음성에만 RMS | 64.59 / 65.48% | 7.67 / 25.15% | 51/2,803 |

부동소수 혼합 파형은 full scale을 넘더라도 hard clip하지 않았다. 원본과 추정 음성 RMS의 full-scale 초과 창은 각각 187개와 4개였다. 위 네 조합 중 원본 native에서 추정 음성 RMS native로의 적중 증가는 10.24%p, 여기에 확률합을 더한 증가는 0.89%p였다. RSL Test에서 같은 네 조합(원본, gain만, 합산만, 둘 다)의 전체 활성 적중률은 71.65·72.29·73.61·74.10%였고 FPR은 3.19·3.27·45.96·45.99%였다. [독립 gain·decoder 비교](audit/phase-reference-20261211/acoustics-holdout.json) · [실녹음 비교](audit/phase-reference-20261211/real.json)

### 실행과 비용

RTX 5080, AMD Ryzen 7 9800X3D, 4채널, 배치 1, 250 ms 입력 기준이다. CPU는 두 논리 코어에 고정했다. 아래 지연은 4회 예열 뒤 25회 동기 측정한 전체 경로 중앙값이다. 위상차 세 경로에는 CPU Silero·화자 수 판정이 포함된다. 음성 RMS에는 CPU Silero가 포함된다. GFLOPs는 CPU XLA가 계산한 방향 경로 추정치로 외부 VAD·FFT 구현의 실제 명령 수를 모두 포함하지 않는다. VAD는 243,585개 학습 파라미터와 고정 STFT 계수 66,048개, 창당 약 5.44M MAC이다. 화자 수 판정은 계수 9개, 결합 방향 판독에는 스칼라 1개를 쓴다. GPU peak는 해당 모델 전용 프로세스에서 채널 수를 순차 측정할 때 JAX allocator가 기록한 누적 최고치다. [비용 측정 코드](local/by_model/phasecoder/phase_cost.py) · [채널별 지연·임시 메모리·프로세스 RSS](audit/phase-reference-20261211/)

| 모델 | 방향 인코더 파라미터 | 방향 경로 GFLOPs | CPU / GPU ms | GPU allocator peak MiB |
|---|---:|---:|---:|---:|
| Small | 1,533,253 | .444 | 1.60 / .31 | 78.4 |
| 위상차 단독 + gate | 0 | .003 | 1.45 / .79 | 64.1 |
| Small + 위상차 + gate | 1,533,253 | .445 | 3.69 / .99 | 78.5 |
| 공개 6M | 6,138,437 | 1.959 | 6.02 / .53 | 92.7 |
| 공개 6M + 위상차 + gate | 6,138,437 | 1.960 | 7.18 / 1.33 | 92.8 |
| 공개 6M + 음성 RMS | 6,138,437 | 1.959 | 6.55 / 1.08 | 92.7 |

저장소 루트에서 실행한다. `mics.json`에는 WAV 채널 순서대로 미터 단위의 `[[x,y,z], …]`를 넣는다. `--model`은 `physics`, `small_physics`, `release_physics`를 지원한다. 출력 JSON에는 250 ms 창 시작 시각, 추정 화자 수, 방위각이 들어간다. 세 경로는 실제 RSL WAV 193창에서 일괄 평가의 화자 수와 방향을 모두 재현했다. [명령행 구현](local/by_model/phasecoder/phase_system.py) · [독립 검증](audit/phase-reference-20261211/verification.json)

```bash
py=own/baseline/.artifacts/env/phasecoder-gpu/bin/python
model_dir=own/baseline/local/by_model/phasecoder
"$py" -IB "$model_dir/phase_system.py" recording.wav mics.json directions.json --model release_physics
"$py" -IB "$model_dir/phase_verify_reference.py" --smoke
```

학습을 다시 실행할 때는 같은 환경에서 `phase_reference.py`로 공개 코드와 수치를 대조한 뒤 `phase_scratch.py`(clean), `phase_scratch.py --ordered`(채널 순서 대조), `phase_scratch.py --noisy` 순으로 실행한다. 분석은 `phase_acoustic_study.py`(개발 설정 고정 및 홀드아웃), `phase_acoustic_study.py --fresh-rooms`, `phase_noise_validation.py` 순이다. 실녹음 원시 평가에는 `phase_rsl_cache.py CACHE --archive RSL2019.tar.gz`로 검증한 임시 캐시를 사용한다. 이어서 `phase_real_system.py system --cache CACHE`, `phase_real_system.py trained --cache CACHE`, `phase_real_system.py score`로 프레임별 결과를 재생성한다. 이미 보존된 프레임을 채점할 때는 `phase_verify_reference.py`만 실행하면 된다. [학습 코드](local/by_model/phasecoder/phase_scratch.py) · [실녹음 채점 코드](local/by_model/phasecoder/phase_real_system.py) · [학습 가중치](local/by_model/phasecoder/training_runs/reference-20261211/)

## PhaseCoder Small 붕괴 추적 및 복구 실험 · 2026-12-11

**공개 구조 그대로의 Small은 세 실녹음에서 논문 수치를 재현하지 못했다.** 학습 파형의 위상에는 방위 정보가 남아 있었다. 이를 최종 방향 판정에 직접 제공한 연구용 모델은 RSL Test MAE를 24.93°로 낮췄다. 반면 VAD 비활성 구간의 오검출률은 68.5%였다. 기존 Small 107,727스텝, Gemma 체크포인트와 재현 원장을 보존했다. Nemotron은 Table 1에서 12/24, 기존 원장에서 16/32이며 전체 Practical 69/126, Strict 35/126이다. [실녹음 점수와 분모](audit/small-recovery-20261211/real-comparison.json)

### Small에서 무엇이 언제 무너졌나

- **새 배열로의 일반화는 98,656스텝 이전부터 약했다.** 이전 14,656·38,656·86,656스텝 체크포인트의 새 4채널 방 방향 Acc@10은 5.7·4.1·5.7%였다. 98,656에서 익숙한 회전 배열은 82.2%였지만, **파형과 좌표를 똑같이 재배선해 같은 물리적 장면을 유지**하자 17.8%로 하락했다. 공개 6M은 같은 118개 음성에서 100.0%와 97.5%였다. Small은 당시에도 마이크 순서에 의존했다. 새 방에서 한때 높았던 성능이 떨어진 시점은 관측되지 않았다. [물리적 대조 실험](audit/small-recovery-20261211/permutation.json) · [선행 체크포인트](audit/small-recovery-20261211/physical.json)
- **익숙한 배열에서의 망각은 첫 업데이트에 시작됐다.** 다른 고정 패널의 음성 59개에서 98,656 → 98,657 → 98,658의 Acc@10은 84.7 → 61.0 → 30.5%였다. 98,672에는 1.7%였고 좌표계를 90° 돌렸을 때 올바르게 반응한 비율은 0%였다. 새 방의 강제 방향 중 한 클래스가 처음 절반을 차지한 관측점도 98,672였다. 당시 최빈 방향은 +80°였다. 원래 CPU 설정으로 512회의 샘플 순서, 입력 특징 및 32·128·512회 Adam 해시를 복원했고 최종 파라미터 차이는 0이었다. [업데이트별 추적](audit/small-recovery-20261211/timeline-early.json) · [해시 대조](audit/small-recovery-20261211/early-validation.json)
- **고도·거리 손실이 초기 망각을 앞당겼다.** 첫 16개 표본의 가중 gradient L2는 방위 203.2, 고도 1,168.0, 거리 142.9였다. 같은 표본과 Adam에서 첫 업데이트 후 방위 손실만 사용하면 83.1%, 고도·거리만 사용하면 61.0%, 세 손실을 모두 사용하면 61.0%였다. 방위만 사용해도 16회 뒤 5.1%까지 하락했다. 초기 급락에 대한 인과 증거이며, 새 방에서의 전체 실패를 단일 손실로 설명할 수는 없다. [실제 첫 배치](audit/small-recovery-20261211/early-batches.json) · [64회 손실 개입](audit/small-recovery-20261211/transition-objective.json)
- **최종 무출력과 −20° 집중은 뒤의 noisy 단계에서 발생했다.** 실제 107,360 Adam부터 367회 전부 재실행한 파라미터 SHA-256이 보존된 107,727과 일치했다. 새 방 음성 122개에서 이 구간의 첫 무출력은 107,403, −20°가 지속적인 과반이 된 시점은 107,418, 처음 122개 모두 무출력이 된 시점은 107,719였다. 최종 강제 방향은 121/122가 −20°였다. 99,168부터 재생한 별도 8,559회 GPU 실행은 최종 파라미터가 달랐다. 그 실행의 중간값은 근사 추적값으로 취급한다. [매 업데이트의 직접 측정](audit/small-recovery-20261211/noisy-steps.json) · [장기 재생 정밀도](audit/small-recovery-20261211/replay-validation.json)
- **방향 후보 확률이 흩어지면서 no-source가 1위가 됐다.** 최종 새 방 음성의 평균 no-source 확률은 4.90%, 38개 후보의 평균 엔트로피는 3.61 nat였다. 방위 확률을 합치면 출력률은 100%가 되지만 적중률은 11.5%였다. −20° 정답은 3/122, classifier bias의 최댓값은 −130°였다. bias를 제거해도 −20° 강제 예측은 121/122였고, 평균 latent를 빼면 −20° 강제 예측은 0/122였다. 같은 파형에서 SRP-PHAT의 Acc@10은 53.3%, 최종 Small의 latent로 학습방에서 맞춘 선형 판독기는 새 방에서 4.9%였다. 최종 CPU 검사에서 마이크 순서나 좌표계 회전 후에도 새 방 122개 모두 강제 클래스가 그대로였다. 특정 Transformer 블록 하나의 비가역적 정보 손실까지 입증하지는 못했다. [프레임별 38개 logit·확률·정답](audit/small-recovery-20261211/probe-frames.npz) · [헤드·gradient·선형 판독](audit/small-recovery-20261211/probe.json)
- **잡음만 든 유효 음성 부재 표본이 최종 억제를 유발했다.** 같은 187,904개 입력에서 음성 부재 9,389개 중 8,884개에는 distractor가 남았다. 이 음성 부재 입력만 전부 0으로 만들면 새 방 음성 출력률이 0%에서 100%가 되고 지속적인 −20° 과반도 사라졌다. 그러나 강제 방향 Acc@10은 11.5%에서 5.7%로 내려갔다. 별도 방·화자·ESC-50 fold 5의 잡음 단독 91개에서 오검출은 0건에서 91건이 됐다. noisy 첫 배치에서 실제 부모의 방위 gradient L2는 음성 항 1.20, 부재 항 1.03이었다. 전체 붕괴는 높은 no-source 정답 비율이나 부재 gradient의 일관된 우세로 설명되지 않는다. [동일 표본 개입](audit/small-recovery-20261211/noisy-intervention.json) · [독립 잡음 2,048개](audit/small-recovery-20261211/noisy-holdout.json)

### 학습 입력과 논문 조건

논문의 방위·고도·거리 헤드는 각 38·18·13개 클래스에 대해 가중치 1·1·0.5의 범주형 교차엔트로피를 사용한다. 각 헤드의 마지막 클래스는 음성 부재다. 독립 학습은 250 ms당 활성 목표 음성 0개 또는 1개를 지정한다. 잡음은 별도 방위 정답으로 넣지 않는다. 복수 화자 평가에서 사용하는 외부 활성 화자 수 K는 채점 조건이다. 원 모델의 출력은 단일 방위 분포이며 화자 수 헤드가 없다. [논문 §3.2 및 부록 B](https://arxiv.org/html/2601.21124v2) · [고정한 공개 구현](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa)

로컬 생성기는 모델 입력과 좌표에 동일한 채널 선택·순서를 적용하고, 회전·반사를 음원 정답에도 적용한다. RIR을 통과해 4,000샘플 창에 도달하는 음성 지지를 확인했다. 이는 표본 존재 판정이며 인간의 지각 VAD와는 기준이 다르다. 고정 길이·채널 수별 배치에서 샘플별 CE를 평균하므로 ignore index나 패딩 프레임의 손실이 없다. 공식 STFT의 시간 경계 패딩은 사용한다. clean 384개에서 좌표로 다시 계산한 방위 label 불일치, 부재 표본의 비영 파형, 활성 표본의 완전 무음은 각각 0건이었다. 학습 4채널 배열의 실제 쌍 간 거리 중앙값은 6.0 cm, 새 방 4·7채널은 5.5·5.7 cm였다. 방향은 원 파형과 좌표만으로도 새 방 4·7채널에서 53.3·71.1% 맞혔다. 공개 구현의 시간·마이크 위치 임베딩 순서는 원본 경로에 유지했고 별도 회귀 검사로 대조했다. [측정값·파형 기반 방향](audit/small-recovery-20261211/physical.json) · [생성 및 학습 코드](local/recipes/phasecoder_1p5m_retrain_20261202.py)

논문은 합성 RIR 150만 개, 250 ms 클립 400만 개, 배치 512, clean 670k회와 noisy 30k회를 기술한다. 이 연구에서는 이미지 소스법으로 만든 학습 43개 shard와 별도 시드의 검증 64개 방, 서로 다른 LibriSpeech train-clean-100/dev-clean 화자, ESC-50 학습 fold 1–4와 검증 fold 5를 사용했다. 음성과 distractor의 독립 dropout은 각각 5%이며 SNR은 −5~15 dB다. 저자의 Freesound 표본, RIR, Small 가중치·실제 학습 이력은 미확보다. RSL 및 LOCATA의 저자 녹음 명단과 250 ms VAD 변환도 protocol unverified로 유지한다. [공식 설계](https://arxiv.org/html/2601.21124v2) · [검증 패널](local/by_model/phasecoder/phase_recovery_panels.py)

### 복구 후 실측

107,727에서 학습을 재개하지 않았다. 98,656 부모와 공개 6M을 축소한 초기값에서 같은 4,096 clean + 1,024 noisy 업데이트(각각 배치 64)를 비교했다. 추가로 배열 변화를 점진적으로 도입한 두 분기를 같은 6,144회로 비교했다. 마이크 좌표계 정렬은 익숙한 배열에서 최종 적중률을 5.1%에서 47.5%로 높였고 새 방 4채널은 5.7%에서 10.7%가 됐다. 같은 5,120회에 GCC-PHAT 방향 분포를 입력 토큰에 주입한 모델도 실측했다. 전체 음성 기준 적중률, 방향 출력률, 무음 오검출률, 강제 방향 MAE와 클래스별 빈도를 모두 저장했다. [동일 표본 학습 곡선](audit/small-recovery-20261211/training-curve.json) · [채널 정렬 곡선](audit/small-recovery-20261211/channel-curve.json) · [위상 특징 곡선](audit/small-recovery-20261211/spatial-curve.json)

| Small 체크포인트 또는 판정법 | RSL Dev MAE° / Acc@10% | RSL Test | LOCATA |
| --- | ---: | ---: | ---: |
| 논문 | 22.12 / 28.03 | 27.77 / 45.73 | 12.87 / 40.00 |
| 보존된 107,727 | 90.07 / 6.93 | 89.96 / 14.99 | 101.55 / 0.00 |
| 공개 구조, 점진적 배열 학습 6,144회 | 90.00 / 6.97 | 90.02 / 19.96 | 88.47 / 3.74 |
| 공개 구조, 축소 초기화 및 6M 증류 5,120회 | 88.58 / 7.89 | 89.65 / 9.10 | 79.22 / 1.25 |
| 연구용 마이크 좌표계 정렬 | 88.59 / 8.40 | 91.17 / 6.50 | 79.93 / 4.58 |
| 연구용 위상 분포 입력 토큰 | 48.05 / 23.68 | 48.16 / 30.51 | 48.40 / 14.71 |
| 연구용 위상 분포를 최종 방향 판정에 반영 | **6.26 / 95.94** | **24.93 / 70.25** | **9.61 / 74.20** |

표는 고정한 외부 활동·화자 수 기준의 녹음별 평균이며 LOCATA는 Dev·Eval 분할을 같은 비중으로 평균한다. 마지막 행은 새 방위 판정법의 결과다. 같은 1.5M 가중치를 고정하고 학습용 합성 8,192개 중 활성 7,793개로 계수 하나(1.4692)를 추정했다. 원래 음성·부재 확률은 유지하고 개별 후보 방향에 확률을 재분배했다. 독립 새 방 4·7채널의 출력률은 99.2·100%, 전체 음성 적중률은 49.2·71.9%였다. 다른 장면의 위상 분포를 무작위로 연결하면 적중률은 5.7·4.1%로 떨어졌다. 단독 SRP-PHAT의 53.3·71.1%도 같은 범위이므로 성능 개선을 Small 내부의 공간 표현 복구로 귀속할 수 없다. RSL Test에서 실제 출력 기반 적중은 9,234/13,135였고 VAD 0/25인 16,659프레임 중 11,415개에서 오검출했다. [학습방에서 맞춘 계수와 음성·무음 결과](audit/small-recovery-20261211/spatial-readout.json) · [실녹음 채점](audit/small-recovery-20261211/real-comparison.json)

### 공개 6M 디코더의 독립 검증

표는 **전체 활성 프레임 중 10° 이내 적중률(%)**이다. 개발용 20개 스트림과 독립 54개 스트림은 방·화자·생성 시드를 분리했다. 독립 조건에는 새로운 임의 마이크 배열 36개가 포함된다. 동시 발화는 같은 방에서 다른 시점의 발화를 합산하고 파일의 화자 ID까지 확인했다. 한 프레임에서 출력 가능한 방향은 하나이므로 두 화자 행은 둘 중 한 명을 맞혔는지 채점한다. 순환 MAE와 화자 인스턴스 분모도 프레임 기록에서 확인할 수 있다. [4가지 판정 규칙](audit/small-recovery-20261211/decoder.json) · [원본 확률과 화자별 정답](audit/small-recovery-20261211/decoder-stream-rows.npz)

| 평가 조건 | 원본 | gain만 | 방향 확률 합산만 | gain + 합산 |
| --- | ---: | ---: | ---: | ---: |
| 개발 단일 화자 · 674프레임 | 71.5 | 85.0 | 75.8 | 85.2 |
| 개발 서로 다른 두 화자 · 161프레임 | 62.1 | 73.9 | 66.5 | 73.9 |
| 독립 단일 화자 · 1,842프레임 | 55.2 | 71.7 | 59.9 | 72.4 |
| 독립 서로 다른 두 화자 · 549프레임 | 47.5 | 60.1 | 52.1 | 60.7 |
| 독립 임의 배열 · 합성 중첩 스트림의 활성 1,650프레임 | 45.9 | 59.9 | 49.9 | 61.3 |
| RSL Dev · 160,746프레임 | 94.5 | 92.2 | 96.8 | 95.3 |
| RSL Test · 13,135프레임 | 70.4 | 71.7 | 72.7 | 73.1 |
| RSL Test VAD 비활성 오검출 건수 / 16,659 | 146 | 530 | 2,126 | 2,555 |

독립 합성 중첩 스트림의 무발화 배경 786프레임에서 오검출은 같은 순서로 30·4·141·28건이었다. 4·7채널 완전 영 파형에서는 네 방식 모두 0/32건이었다. 같은 독립 단일 화자 스트림에 보존된 Small을 적용하면 원본은 1/1,842프레임에 방향을 냈고 적중은 0건이었다. 합산만 적용하면 모두 방향을 내지만 적중률은 3.85%였다. 6M과 Small의 무출력을 같은 원인으로 취급할 수 없다. 기존 LOCATA 보정 결과와 RSL Dev의 0.10%p 공차 초과 판정도 유지한다. [Small 동일 입력 대조](audit/small-recovery-20261211/small-matched-streams.json) · [기존 공식 비교](audit/protocol-recovery-20261211/conditions.csv)

`own/baseline`에서 아래 명령으로 저장된 결과를 다시 채점할 수 있다. 두 번째 검증기는 CPU에서 실행되며 외부 데이터나 GPU 추론이 필요하지 않다. 원시 음원과 학습 RIR이 있는 환경에서는 같은 디렉토리의 학습·평가 스크립트로 새 가중치도 생성할 수 있다. 초기 CPU 추적을 비트 단위로 재생한 실행 설정은 `taskset -c 8,9`, `JAX_PLATFORMS=cpu`, `OPENBLAS_NUM_THREADS=1`이다. 마지막 367회 GPU 재생은 기존 107,360 Adam을 사용한다. [체크포인트](local/by_model/phasecoder/training_runs/recovery-20261211/) · [재생 코드](local/by_model/phasecoder/phase_noisy_intervention.py)

```bash
pc=local/by_model/phasecoder
py=.artifacts/env/phasecoder-gpu/bin/python
"$py" -IB "$pc/phase_verify_recovery.py"
"$py" -IB "$pc/phase_verify_small_recovery.py"
```

## 논문 재현 판정 · 2026-12-11

Nemotron은 논문 Table 1의 **12/24조건**에서 입력·정답·채점과 DER 공차를 확인했다. 로컬 헤드셋 혼합을 사용한 6조건도 수치 공차 안에 들었고, 라이선스 음원이 필요한 6조건은 미측정이다. 기존 32조건 원장의 Nemotron Practical PASS는 **16/32**, 전체 원장은 **Practical 69/126, Strict 35/126**이다. PhaseCoder 6M의 LOCATA 무출력을 직접 분해했고, 독립 학습한 1.5M은 세 데이터셋 모두 논문 공차 밖이었다. [조건별 CSV](audit/protocol-recovery-20261211/conditions.csv) · [동결 원장](evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv)

### 조건별 실측

PhaseCoder의 두 값은 MAE(°) / Acc@10(%)이며 허용 절대 차이는 1° / 2%p다. Nemotron의 값은 DER(%), 공차는 0.5%p다. 반올림 전 수치로 판정했다. PhaseCoder의 ‘부분’은 채점 수식과 공개 데이터 조건을 확인했으나 저자의 VAD 또는 선택 녹음이 미확인이라는 뜻이다. 두 진단 행은 통과 수에서 제외한다. LOCATA Task 3은 논문 본문의 보충 실험으로 MAE만 보고한다. 공개 이동화자 8개 녹음의 유효 음성 439프레임을 모두 채점했다.

| 모델·평가 조건 | 논문값 | 최종 실측값 | 절대 차이 | Practical 공차 충족 | 공식 프로토콜 확인 | 최종 판정 |
| --- | --- | --- | --- | --- | --- | --- |
| PhaseCoder 6M · RSL Dev · 활성 화자 수 적용 | 4.33 / 95.54 | 4.69 / 97.64 | 0.36 / 2.10 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 6M · RSL Test · 활성 화자 수 적용 | 11.63 / 82.31 | 16.62 / 74.58 | 4.99 / 7.73 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 6M · LOCATA · 활성 화자 수 적용 | 7.44 / 86.96 | 10.02 / 69.71 | 2.58 / 17.25 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 6M · LOCATA Task 3 · 논문 보충 실험 | 9.85 | 10.98 | 1.13 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 6M · RSL Test · 모델 출력 구간 | 11.63 / 82.31 | 11.15 / 82.13 | 0.48 / 0.18 | 예 | 미확인 | 수치 통과 · 프로토콜 미확인 |
| PhaseCoder 6M · RSL Dev · GI 8 ms 가중 진단 | 4.33 / 95.54 | 4.96 / 96.98 | 0.63 / 1.44 | 예 | 진단 | 수치 통과 · 시간 단위 상이 |
| PhaseCoder 1.5M · RSL Dev · 독립 학습 | 22.12 / 28.03 | 90.07 / 6.93 | 67.95 / 21.10 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 1.5M · RSL Test · 독립 학습 | 27.77 / 45.73 | 89.96 / 14.99 | 62.19 / 30.74 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 1.5M · LOCATA · 독립 학습 | 12.87 / 40.00 | 101.55 / 0.00 | 88.68 / 40.00 | 아니오 | 부분 | 공차 밖 |
| Nemotron · DIHARD III · 30.4 s | 12.73 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · DIHARD III · 1.04 s | 13.18 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · DIHARD III · 0.32 s | 13.55 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · CALLHOME-Part2 · 30.4 s | 9.10 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · CALLHOME-Part2 · 1.04 s | 10.29 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · CALLHOME-Part2 · 0.32 s | 11.32 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · AliMeeting Test Near · 30.4 s | 6.40 | 6.41 | 0.01 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · AliMeeting Test Near · 1.04 s | 6.59 | 6.58 | 0.01 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · AliMeeting Test Near · 0.32 s | 7.19 | 7.21 | 0.02 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · AliMeeting Test Far · 30.4 s | 10.47 | 10.47 | 0.00 | 예 | 확인 | Practical PASS |
| Nemotron · AliMeeting Test Far · 1.04 s | 10.80 | 10.82 | 0.02 | 예 | 확인 | Practical PASS |
| Nemotron · AliMeeting Test Far · 0.32 s | 11.60 | 11.64 | 0.04 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test MHM · 30.4 s | 9.25 | 9.20 | 0.05 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test MHM · 1.04 s | 9.48 | 9.51 | 0.03 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test MHM · 0.32 s | 10.05 | 10.01 | 0.04 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test SDM · 30.4 s | 11.14 | 11.11 | 0.03 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test SDM · 1.04 s | 12.80 | 12.82 | 0.02 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test SDM · 0.32 s | 12.95 | 13.39 | 0.44 | 예 | 확인 | Practical PASS |
| Nemotron · NOTSOFAR1 MHM · 30.4 s | 6.77 | 6.76 | 0.01 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · NOTSOFAR1 MHM · 1.04 s | 7.70 | 7.79 | 0.09 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · NOTSOFAR1 MHM · 0.32 s | 8.65 | 8.57 | 0.08 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · NOTSOFAR1 SC · 30.4 s | 11.00 | 10.99 | 0.01 | 예 | 확인 | Practical PASS |
| Nemotron · NOTSOFAR1 SC · 1.04 s | 12.77 | 12.89 | 0.12 | 예 | 확인 | Practical PASS |
| Nemotron · NOTSOFAR1 SC · 0.32 s | 14.53 | 14.41 | 0.12 | 예 | 확인 | Practical PASS |

### PhaseCoder 채점 복원

GI-DOAEnet §IV-D/E, p.2368 식 (26)은 각 음성 프레임에서 VAD로 얻은 활성 화자 수 K를 사용한다. 정답과 추정 방향의 모든 일대일 대응 중 원형 각거리 합이 최소인 대응을 고른 후 K로 나눈다. 식 (27)은 그 **프레임 평균 오차**가 10° 이내인 프레임의 비율이다. 두 화자 오차가 0°와 18°이면 프레임 평균은 9°로 프레임 정답 한 개이며, 화자별 정답은 두 개 중 한 개다. 녹음 안에서 활성 프레임을 평균한 후 녹음을 동일 가중한다. PhaseCoder §4.1은 250 ms 비중첩 음성 프레임과 LOCATA Dev·Eval 평균을 명시한다. [GI-DOAEnet 원문](https://israelcohen.com/wp-content/uploads/2025/06/DNN-Based_Geometry-Invariant_DOA_Estimation_With_Microphone_Positional_Encoding_and_Complexity_Gradual_Training-1.pdf) · [GI 공식 코드](https://github.com/BaekMS/GI-DOAEnet/tree/af865978c783f309fc929f0f2499769a1c5499d5) · [PhaseCoder §4.1](https://arxiv.org/html/2601.21124v2)

| 항목 | 공개 근거 | 이번 적용 |
| --- | --- | --- |
| VAD 입력 | GI는 RSL Dev와 Eval에 WebRTC를 쓴다. 공개 추론 예제는 저장된 VAD를 받으며 실녹음 입력 채널·mode·packet 길이는 명시하지 않는다. | 기존 설정인 원래 샘플레이트의 물리 MIC1, mode 0, 10 ms를 고정했다. 4채널 인덱스 0, 6채널 인덱스 1이다. |
| 활성 프레임 | GI 코드의 16 kHz 신호는 512샘플 창, 128샘플 홉에서 VAD 평균 ≥0.6666을 사용한다. PhaseCoder는 250 ms 변환 규칙을 공개하지 않았다. | RSL은 25패킷 중 ≥17, LOCATA는 각 정답 화자 마스크 점유율 ≥2/3이다. 활성 화자의 추적 좌표가 모두 유효한 프레임을 사용했다. |
| 화자 수·무출력 | GI는 VAD로 얻은 K와 반복 피크 선택을 쓴다. PhaseCoder 공개 방위 헤드는 방향 37개와 no-source 하나를 출력한다. 별도 화자 수 헤드는 없다. | 수식 복원 시 K>0이면 no-source를 제외하고 K개 피크를 골라 모든 활성 프레임을 채점했다. 일반 추론 평가는 무출력을 보존하고 누락을 집계했다. |
| 방향·대응 | PhaseCoder는 360° 순환 오차를, GI 식 (26)은 순열 최적화를 명시한다. | 방향은 클래스 j에 대해 −180°+10°j다. 피크 선택 시 중복 끝점 ±180°를 합치고, 선택한 방향의 ±10°를 억제했다. 최소 원형 각거리 Hungarian 대응을 사용했다. 억제 폭은 인용된 피크 검출법에 따른 재구성이다. |
| 분모·분할 | GI는 발화별 MAE와 프레임 Acc@10의 데이터셋 평균, PhaseCoder는 LOCATA의 공식 Dev와 Eval 평균을 보고한다. | 논문 비교는 녹음별 평균, LOCATA는 분할별 평균에 각각 1/2 가중치다. 프레임 풀링, 출력 조건부, 화자별 지표를 별도로 기록했다. |

RSL Test는 80개·35,064프레임의 기존 6M 예측을 재사용했다. 13,135개 활성 프레임 모두를 채점하면 **16.62° / 74.58%**, 그중 방향이 나온 11,054개만 채점하면 **10.26° / 83.38%**다. 외부 VAD와 무관하게 방향이 나온 11,841개를 채점한 **11.15° / 82.13%**는 수치만 통과한다. 동일 원음에서 GI 비교 모델의 8 ms 결과는 **9.12° / 86.01%**로 GI 논문 **9.17° / 85.96%**와 근접했다. PhaseCoder 방향을 8 ms 창 중심에 대응한 대조군은 Dev **4.96° / 96.98%**, Test **19.46° / 70.49%**였다. [지표 및 분모](audit/protocol-recovery-20261211/metric-recovery.json) · [GI 비교 모델](audit/priority-20261210/phase-rsl-comparator.json)

RSL Dev는 두 거리(1.0·1.5 m)의 고정 음원 방위를 파일명에서 읽고 녹음자 좌표계의 MIC1–4를 사용했다. 공개 데이터의 5° 간격 발화 25,920개 중 마이크 4개를 제공하지 않는 짧은 스테레오 1개를 제외한 **25,919개·208,721프레임**을 식별했다. 논문은 26,199개·10° 간격으로 적었다. 활성 프레임이 있는 25,843개 녹음을 동일 가중하면 **4.69° / 97.64%**, 프레임 풀링은 **4.61° / 97.83%**다. 저자 명단과 VAD가 없어 남은 차이의 원인을 특정할 수 없다. [아카이브 검증](audit/protocol-recovery-20261211/rsl-archive.json) · [녹음별 해시·정답·고정 예측](audit/protocol-recovery-20261211/rsl-dev-scoring.npz) · [데이터셋 설명](https://bidishasharma.github.io/RSL2019/)

### LOCATA 무출력의 원인과 보정 결과

공개 6M 체크포인트의 방위·고도·거리 logits에 각각 softmax를 적용해 공식 출력과 대조했다. 전체 771프레임에서 보관된 방위 argmax가 모두 일치했다. 무출력 448프레임 모두에서 38개 방위 클래스 중 no-source가 1위였다. 별도 임계값에 의해 제거되는 단계는 없었다. 이 프레임의 no-source 확률 중앙값은 **0.745**, 최고 방향과의 logit 차이는 **2.60**, 입력 레벨 중앙값은 **−54.68 dBFS**였다. 아래의 ‘후보 적중’은 정답 활성 화자 중 한 명과 10° 이내를 뜻한다. [프레임별 근거](audit/protocol-recovery-20261211/locata-failure.json) · [세 헤드의 logits·확률·좌표·원음 샘플 오프셋·시각·정답 마스크](audit/protocol-recovery-20261211/locata-heads.npz)

| 구간 | 무출력 | 최고 방향 후보 적중 | 최고 방향 후보 실패 | 정답 K에서 프레임 평균 오차 ≤10° |
| --- | ---: | ---: | ---: | ---: |
| 전체 | 448 | 345 | 103 | 282 |
| Task 1 | 212 | 190 | 22 | 190 |
| Task 2 | 236 | 155 | 81 | 92 |
| 활성 1명 | 282 | 244 | 38 | 244 |
| 활성 2명 | 86 | 54 | 32 | 20 |
| 활성 3명 이상 | 80 | 47 | 33 | 18 |

NAO benchmark2 12채널의 첫 8개와 그 순서의 좌표를 썼다. 원음·VAD·트래커 파일 SHA-256, 48 kHz 원음 샘플 오프셋, 250 ms 창 중심을 대조했다. 좌표 강체 변환 최대 잔차는 1.5×10⁻¹⁵ m, 가장 가까운 트래커 시각과의 최대 차이는 4.0 ms였다. 로컬 순서·정렬에서 무출력을 설명할 오류는 발견되지 않았다. Task 1은 논문과 같은 16개다. Task 2는 공개 15개, 논문 14개이며 공개 녹음 10개에는 동시 활성 3명 이상이 등장한다. 가능한 한 녹음 제외 15가지를 모두 계산했을 때 정답 K의 MAE 범위는 **7.99–10.37°**, Acc@10 범위는 **68.83–76.62%**였다. [공개 LOCATA 평가 명단](audit/priority-20261210/phase-locata-public.json) · [제외 녹음별 결과](audit/protocol-recovery-20261211/metric-recovery.json)

기존 고정 causal gain(최대 20 dB)에 **방향 클래스 확률 합이 no-source 확률보다 크면 방향을 출력**하는 판정을 추가했다. 외부 VAD·정답 없이 동작하며 시험 자료로 임계값을 조정하지 않았다. CLI에서 `--gain causal --speech-decision binary-presence`로 선택한다. 기본값은 기존 38클래스 판정이다. 정답 화자 수를 사용한 행은 논문 수식을 점검하는 진단이다. 독립 출력은 프레임당 최대 한 방향이므로 겹침 발화자의 누락이 남는다. [디코더](local/by_model/phasecoder/phase_decode.py) · [CLI 진입점](local/research_baseline/inference/run.py)

| 조건 | 음성 프레임 | 출력률 % | 출력 MAE ° | 출력 Acc % | 전체 음성 Acc % | 출력 수 부족 | 10° 누락 화자 | 10° 오검출 화자 | 무음 오검출 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 전체 · 원본 | 522 | 14.18 | 5.30 | 86.49 | 12.26 | 761 | 771 | 10 | 0 |
| 전체 · 이진 판정만 | 522 | 31.23 | 7.23 | 76.07 | 23.75 | 672 | 711 | 39 | 0 |
| 전체 · 기존 gain | 522 | 89.46 | 6.33 | 81.80 | 73.18 | 368 | 453 | 85 | 0 |
| 전체 · gain + 이진 판정 | 522 | 96.36 | 6.31 | 81.91 | 78.93 | 332 | 423 | 97 | 6 |
| 전체 · 정답 화자 수 | 522 | 100.00 | 11.42 | 62.45 | 62.45 | 0 | 342 | 342 | 0 |
| Task 1 · 원본 | 237 | 10.55 | 4.42 | 96.00 | 10.13 | 212 | 213 | 1 | 0 |
| Task 1 · 기존 gain | 237 | 86.50 | 4.62 | 94.63 | 81.86 | 32 | 43 | 11 | 0 |
| Task 1 · gain + 이진 판정 | 237 | 97.47 | 4.77 | 93.51 | 91.14 | 6 | 21 | 18 | 3 |
| Task 1 · 정답 화자 수 | 237 | 100.00 | 6.81 | 90.30 | 90.30 | 0 | 23 | 23 | 0 |
| Task 2 · 원본 | 285 | 17.19 | 5.76 | 81.63 | 14.04 | 549 | 558 | 9 | 0 |
| Task 2 · 기존 gain | 285 | 91.93 | 7.67 | 71.76 | 65.96 | 336 | 410 | 74 | 0 |
| Task 2 · gain + 이진 판정 | 285 | 95.44 | 7.61 | 72.06 | 68.77 | 326 | 402 | 79 | 3 |
| Task 2 · 정답 화자 수 | 285 | 100.00 | 15.26 | 39.30 | 39.30 | 0 | 319 | 319 | 0 |

유효 음성 522프레임에는 정답 화자 인스턴스가 835개 있다. 전체 음성 Acc는 무출력을 실패로 센다. 10° 화자 누락·오검출은 일대일 대응 후의 집계로, 잘못된 방향은 두 항목에 각각 하나씩 반영한다. 오검출에는 완전 무음 171프레임의 출력을 포함했다. 나머지 78프레임은 전이 또는 좌표 불확실로 분모에서 제외했다. 원본에서 64/522였던 적중이 보정 후 **412/522**로 증가했고, 완전 무음 오검출도 **0→6**으로 증가했다. 실제 CLI로 처리한 Dev Task 1 첫 녹음은 12프레임 모두 저장된 보정 결과와 일치했다. 기존 gain 단독 대비 판정이 바뀐 프레임은 4개였다.

### PhaseCoder Small 독립 학습

1,533,253파라미터 JAX Small의 99,168스텝 부모와 Adam 상태를 복원해 clean 8,192회, noisy 367회를 연속 학습했다. 유효 배치 512(128×4), 새 발화 crop, 학습 RIR 43개 shard, LibriSpeech train-clean-100, ESC-50 학습 fold 1–4를 사용했다. 공식 마이크 임베딩을 대조하고 마이크 좌표·채널 순서를 함께 변환했으며, 발화가 RIR을 거쳐 해당 프레임에 도달하는지 반영하는 라벨을 적용했다. 합성 검증은 별도 방·dev-clean 화자 768예다. 추가 256스텝에서 훈련 손실 7.058, clean 마지막 6.810, noisy 마지막 7.302였다. 같은 검증셋의 정확한 방위 클래스 적중률은 각각 **5.86%, 6.64%, 3.52%**였다. 논문의 670k clean + 30k noisy 업데이트, 전체 합성 데이터 및 Freesound 구성과 차이가 있다. [학습 코드](local/by_model/phasecoder/phase_small_continue.py) · [학습 곡선·해시·시드](local/by_model/phasecoder/training_runs/independent-107727/training.json) · [가중치 및 재개용 Adam 상태](local/by_model/phasecoder/training_runs/independent-107727/)

독립 모델의 기본 디코더는 RSL Dev 208,721프레임, Test 35,064프레임에서 모두 no-source를 냈으며 LOCATA 유효 음성 522프레임에서도 방향을 내지 못했다. 조건표의 1.5M 수치는 동일 모델에 활성 화자 수를 제공한 결과다. RSL Test에서 강제로 택한 최고 방향은 35,064프레임 중 35,005개가 **−20°**였다. 공간 일반화와 음성 판정 모두 재현에 실패했다. G4는 별도 합성 방 64개에서 활성 2,912예, Wilson 95% 하한 >10%, 2,000스텝 대비 +5%p, 예측 방향 ≥30/37·최빈 <15%, 좌표 순열 시 ≥5%p 하락을 요구하는 연구 기준이다. 서로 다른 자료와 지표를 쓰므로 Table 1의 목표보다 높거나 낮은 단일 기준으로 환산할 수 없다. 기존 G4 판정과 Gemma Adam 11,000 기록을 보존했다. [RSL 실측](audit/protocol-recovery-20261211/metric-recovery.json) · [LOCATA 녹음별 실측](audit/protocol-recovery-20261211/small-locata.json) · [기존 G4 원문 PROTOCOL.md](evidence/historical-documents.zip)

### Nemotron 정답·헤드셋 혼합과 환경 편차

AMI 16개와 AliMeeting 20개의 RTTM은 NTT 강제정렬 revision `9527b7c`와 바이트 단위로 일치했다. NOTSOFAR-1 Eval 160개는 FastMSS revision `e3d6c15` 배포 tar의 RTTM과 일치했다. 두 자료의 해당 평가 폴더에는 별도 UEM이 없어 원음 전체 구간을 사용했다. 기존 36개 실행 명단의 녹음 ID·길이·정답, collar 0 s 및 겹침 포함을 대조했다. CALLHOME의 논문 collar는 0.25 s다. 세 GPU 환경에서 18조건 모두 ±0.5%p, 13조건은 공통으로 ±0.1%p 이내였다. [논문 §3.1](https://arxiv.org/html/2611.12246v1) · [NTT 정답](https://github.com/nttcslab-sp/diar-forced-alignment/tree/9527b7c64846fb38316a610f32e9d3466bd6d8b7) · [FastMSS 정답](https://github.com/popcornell/FastMSS/blob/e3d6c157d5e02c41ba409e3c032e467158b11100/resources/notsofar1-channels_mfa_rttms.tar.gz) · [녹음별 해시](audit/protocol-recovery-20261211/nemotron-protocol.json)

AliMeeting Near는 20개 회의·헤드셋 60개, NOTSOFAR MHM은 80개 혼합·헤드셋 379개를 평가 ID 160개에 대응했다. 로컬 혼합음은 16 kHz 헤드셋을 같은 샘플 인덱스에 맞춰 산술 평균한 24-bit mono다. 추가 gain·지연 보정·리샘플링은 없었다. 길이가 다른 AliMeeting 8건에서 채널 끝을 0으로 채운 구간은 총 5,335샘플이며 그 구간의 정답 발화는 0초였다. 혼합을 재계산한 최대 PCM24 차이는 각각 0.333·0.571 LSB였다. 저자 채널 선택·지연·가중치·정규화 또는 입력 파형 해시가 없어 6조건은 수치 통과로 남긴다. DIHARD III Eval 259개와 CALLHOME Part 2 250개는 라이선스 원음이 필요하다. [AliMeeting PCM 검산](evidence/inputs/nemo-ali-headset-pcm.json) · [NOTSOFAR PCM 검산](evidence/inputs/nemo-nsf-headset-pcm.json)

AMI SDM 0.32 s의 대표값은 기존 기본 환경 NeMo `9b3fd80`, PyTorch 2.12.0+cu132, bf16, 배치 32로 고정했다. 전체 DER는 이 환경 **13.392%**, 다른 두 GPU 환경 **12.895%·13.089%**, 논문 **12.95%**다. TS3003c의 CPU DER는 8.71%, 세 GPU는 9.05%, 8.79%, 13.72%였다. 두 GPU 실행 간 전체 DER 차이 중 약 92%가 이 회의에서 발생했다. 저장된 posterior와 RTTM을 정답 화자 ID에 대응시키면 활성 집합이 처음 갈린 시각은 32.03초다. 두 실행에서 모두 활성일 때 우세 화자가 처음 갈린 시각은 **433.14초(C/B)**, 1초 이상 처음 지속한 구간은 **838.86–840.24초(B/C)**다. 우세 화자가 다른 posterior 구간은 24.72초, 후처리된 RTTM에서 같은 화자 수에 다른 ID를 낸 구간은 22.22초였다. 실행 환경에 따른 출력 민감성이 관측됐으며, 저장된 자료에서 로컬 구현 오류나 최초 내부 cache 원인은 특정되지 않았다. [posterior 비교](audit/protocol-recovery-20261211/nemotron-ami-posterior.json) · [RTTM 대응](audit/protocol-recovery-20261211/nemotron-protocol.json)

### 남은 공식 자산

PhaseCoder의 논문 수치를 공식 조건으로 종결하려면 250 ms VAD·no-source 처리, RSL Dev 명단, LOCATA Task 2의 14개 ID와 겹침 처리, Small 가중치 또는 저자의 학습 데이터·recipe가 필요하다. Nemotron은 헤드셋 2종의 저자 입력 명단과 혼합 절차, 라이선스 데이터 2종의 평가 음원이 남았다. 이번 검증에서 공식 조건으로 종결한 Nemotron 12셀은 이미 동결 원장에 반영되어 있어 전체 원장의 추가 PASS는 0개다.

### 재실행

아래 명령은 `own/baseline`에서 실행한다. 원음과 GPU 없이 결과를 검산하려면 NumPy·SciPy 환경에서 `python local/by_model/phasecoder/phase_verify_recovery.py`를 실행한다. 원음·학습 자료가 설치된 환경에서 `--archive`는 공식 RSL 아카이브를 가리키며, Dev 임시 캐시에는 약 13.4 GB가 필요하다. 프레임별 원본 logits 추출 코드는 별도로 제공한다. [공식 헤드 추출](local/by_model/phasecoder/phase_failure.py) · [공식 PhaseCoder revision](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa)

```bash
cpu=.artifacts/env/phasecoder/bin/python
gpu=.artifacts/env/phasecoder-gpu/bin/python
pc=local/by_model/phasecoder
run=$pc/training_runs/independent-107727
# 학습부터 다시 실행하려면 새 출력 디렉토리를 지정한다.
$gpu -IB "$pc/phase_small_continue.py" /tmp/phasecoder-training
$cpu -IB "$pc/phase_rsl_cache.py" /tmp/phasecoder-rsl --archive /path/to/RSL2019.tar.gz
$gpu -IB "$pc/phase_small_endpoint.py" "$run/small-107727.npz" dev test locata --cache /tmp/phasecoder-rsl
$cpu -IB "$pc/phase_recovery_score.py" --cache /tmp/phasecoder-rsl
$cpu -IB local/by_model/nemotron/nemo_protocol.py
.artifacts/env/nemotron-official-cu13/bin/python -IB local/by_model/nemotron/nemo_posteriors.py
```

## 우선 재현 대상

### Nemotron-3 Diarization

논문 표 1의 Nemotron-3 행은 8개 데이터 조건에서 지연 30.4·1.04·0.32초의 화자분할 오류율(DER)을 보고한다. 기존 CUDA 12·13 실행의 회의별 예측을 독립 채점기로 다시 계산했다. 두 실행 모두 **18/24조건에서 논문과 ±0.5%p 이내**였고, 그중 14조건은 ±0.1%p 이내였다. 최대 차이는 AMI SDM 0.32초의 +0.442%p였다. 18조건 중 AliMeeting Near와 NOTSOFAR1 MHM의 6조건은 로컬 헤드셋 혼합을 사용해 저자 입력과의 파형 일치 여부가 남아 있다. [24조건 결과](audit/priority-20261210/nemotron-table1.json) · [논문 표 1](https://arxiv.org/html/2611.12246v1) · [공식 평가 설정](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/52a432672732425e4c19765b9fec9b5810e6f4ba/README.md)

각 칸은 **논문 DER / PyTorch 2.12·CUDA 13.2 DER**이며 단위는 %다. [환경별 원점수](audit/priority-20261210/nemotron-software-stacks.json)

| 평가 조건 | 30.4초 | 1.04초 | 0.32초 |
|---|---:|---:|---:|
| AliMeeting Near (헤드셋 혼합) | 6.40 / 6.41 | 6.59 / 6.58 | 7.19 / 7.21 |
| AliMeeting Far | 10.47 / 10.47 | 10.80 / 10.82 | 11.60 / 11.64 |
| AMI MHM | 9.25 / 9.20 | 9.48 / 9.51 | 10.05 / 10.01 |
| AMI SDM | 11.14 / 11.11 | 12.80 / 12.82 | 12.95 / 13.39 |
| NOTSOFAR-1 MHM (헤드셋 혼합) | 6.77 / 6.76 | 7.70 / 7.79 | 8.65 / 8.57 |
| NOTSOFAR-1 SC | 11.00 / 10.99 | 12.77 / 12.89 | 14.53 / 14.41 |

AMI SDM 30.4초는 16개 회의 원음에서 공식 체크포인트로 추론도 다시 실행했다. DER는 논문 **11.14%**, GPU는 PyTorch 2.8·2.11·2.12 순서로 **11.43 / 11.13 / 11.11%**, 이번 CPU FP32는 **11.36%**였다. 두 데이터셋의 CPU 실행은 Python 3.13.12, PyTorch 2.12.0+cu132, NeMo 3.1.0+9b3fd80, Lhotse 2.0.0a6에서 배치 크기 1, 시드 42를 사용했다. [입력 해시·설정·전체 예측 RTTM](audit/priority-20261210/nemotron-ami-sdm-cpu.json) · [세 환경과 독립 비교](audit/priority-20261210/nemotron-ami-sdm-cpu-comparison.json)

NOTSOFAR-1 SC 30.4초도 단일채널 원음 160개에서 CPU FP32로 다시 추론했다. DER는 논문 **11.00%**, GPU 세 환경 **10.96–10.99%**, CPU **11.0362%**였다. CPU의 3–4인 녹음 70개는 **7.80%**, 5–7인 녹음 90개는 **13.38%**였다. 전체 160개의 예측 RTTM을 독립 채점기로 다시 확인했다. [원음 해시·전체 예측·공식 채점](audit/priority-20261210/nemotron-nsf-sc-cpu-30.4.json) · [회의별 독립 비교](audit/priority-20261210/nemotron-nsf-sc-cpu-30.4-comparison.json)

공개 6개 데이터 조건의 392개 평가 항목에 대해 오디오와 정답 파일을 대조했다. NOTSOFAR1 MHM은 공식 헤드셋 원음 379개에서 만든 80개 혼합음을 160개 평가 ID에 대응시킨다. NIST `md-eval`로 36회 실행의 예측을 재채점한 결과, 독립 채점기와의 DER 최대 차이는 0.000001%p 미만이었다. [입력 검증](audit/priority-20261210/nemotron-inputs.json) · [NIST 채점 결과](audit/priority-20261210/nemotron-md-eval.json)

`nemo_cpu.py --public-manifest`는 다른 머신에서도 오디오·정답의 절대 경로를 지정한 명단으로 사용할 수 있다. 명단의 상위 디렉토리 이름은 `ali-near`, `ali-far`, `ihm`, `sdm`, `nsf-mhm`, `nsf-sc` 중 하나를 사용한다. 녹음 ID·오디오·정답·재생 시간을 위 입력 검증 파일의 해시와 대조한 뒤 공식 모델을 실행한다.

PyTorch 2.8 / CUDA 12.8로 수행한 기존 독립 설치 2건도 같은 오디오·정답으로 검증했다. 두 설치의 예측 RTTM은 18조건 모두에서 일치했고, 16조건이 논문 대비 ±0.1%p 이내였다. PyTorch 2.8·2.11·2.12 세 환경 모두가 동시에 만족한 조건은 ±0.5%p에서 18개, ±0.1%p에서 13개다. AMI SDM 0.32초 DER는 각각 **12.895 / 13.089 / 13.392%**였고 논문값은 **12.95%**다. [환경별 전 조건 결과](audit/priority-20261210/nemotron-software-stacks.json)

AMI SDM 0.32초에서 환경 차이에 가장 크게 기여한 회의 `TS3003c`를 원음 전 구간에서 CPU FP32로 재실행했다. 이 회의의 DER는 CPU **8.71%**, GPU 세 환경에서 각각 **9.05 / 8.79 / 13.72%**였다. PyTorch 2.11·2.12 환경 간 전체 16개 회의의 DER 차이 0.303%p 중 0.278%p(약 92%)가 이 한 회의에서 발생했다. 환경 간에는 프레임워크 버전과 실행 설정의 차이가 함께 있다. [회의 전체 예측 RTTM](audit/priority-20261210/nemotron-ami-sdm-cpu-0.32-TS3003c.json) · [환경별 회의 DER·전체 기여도](audit/priority-20261210/nemotron-ami-sdm-cpu-0.32-TS3003c-comparison.json)

남은 6조건은 DIHARD III Eval 259개와 CALLHOME Part 2 250개다. 아래 명령은 입력을 검증한다. `--latency 0.32 --output /path/to/new-run`을 붙이면 공식 체크포인트로 추론하고 점수를 저장한다. DIHARD는 LDC 배포본의 `data/flac`, `data/rttm`, `data/uem`을 사용한다. CALLHOME JSONL에는 모노 원음과 녹음별 정답 RTTM 경로를 넣는다. 중첩 발화를 포함하며 경계 허용 구간(collar)은 각각 0초와 0.25초다. [DIHARD 배포본](https://catalog.ldc.upenn.edu/LDC2022S14) · [CALLHOME 정답·분할 출처](evidence/inputs/callhome/origin.json)

LDC가 공개한 DIHARD 예시 `DH_EVAL_0002`(49.32초)는 원음으로 다시 실행했다. 30.4·1.04·0.32초 지연의 CPU DER는 각각 **16.08 / 16.05 / 14.49%**로 기존 GPU 예측의 DER와 모두 일치했다. 공개 예시의 전체 길이를 채점했으며, 이 녹음은 위 18조건 집계에서 제외했다. [30.4초](audit/priority-20261210/nemotron-dihard-sample-cpu-30.4.json) · [1.04초](audit/priority-20261210/nemotron-dihard-sample-cpu-1.04.json) · [0.32초](audit/priority-20261210/nemotron-dihard-sample-cpu-0.32.json)

```bash
# own/baseline/ 기준
nemo=.artifacts/env/nemotron-official-cu13/bin/python
"$nemo" -IB local/by_model/nemotron/nemo_table1.py
python3 -IB local/by_model/nemotron/nemo_inputs.py  # --export /path/to/new-directory 로 평가 명단 생성
"$nemo" -IB local/by_model/nemotron/nemo_crosscheck.py
"$nemo" -IB local/by_model/nemotron/nemo_crosscheck.py --software-stacks
"$nemo" -IB local/by_model/nemotron/nemo_cpu.py
"$nemo" -IB local/by_model/nemotron/nemo_cpu.py --latency 0.32 --session TS3003c
"$nemo" -IB local/by_model/nemotron/nemo_cpu.py --latency 0.32 --dihard-sample
# nemo_inputs.py --export로 만든 6개 명단 중 하나를 원음에서 실행
"$nemo" -IB local/by_model/nemotron/nemo_cpu.py --public-manifest /path/to/export/nsf-sc/audio.jsonl --latency 30.4
"$nemo" -IB local/by_model/nemotron/nemo_crosscheck.py --cpu-result audit/priority-20261210/nemotron-nsf-sc-cpu-30.4.json
"$nemo" -IB local/by_model/nemotron/nemo_licensed.py dihard3 /path/to/LDC2022S14
"$nemo" -IB local/by_model/nemotron/nemo_licensed.py callhome2 /path/to/callhome-part2.jsonl
```

### PhaseCoder

공개 **6M** 가중치의 방향 추정 오차(MAE)와 정답 ±10° 이내 비율(Acc@10)을 비교했다. 허용 오차는 MAE ±1°, Acc@10 ±2%p다. 논문은 발화가 검출된 250 ms 프레임을 사용하며 검출기를 특정하지 않는다. 사전에 정한 로컬 평가 규칙은 WebRTC와 모델 출력을 함께 사용한다. 모델 출력만 사용하는 규칙은 같은 예측을 대상으로 추가 검증했다. 두 경우 모두 녹음별 지표의 평균을 보고한다. [논문 §4.1·표 1](https://arxiv.org/html/2601.21124v2) · [사전 평가 설정](local/recipes/phasecoder_paperfaithful_20261202.py) · [공식 코드·체크포인트](https://github.com/google-deepmind/phasecoder)

| 평가셋 | 논문 MAE / Acc@10 | 모델이 방향을 출력한 프레임 | 그중 WebRTC도 발화로 판정한 프레임 |
|---|---:|---:|---:|
| [RSL 테스트 80개](audit/priority-20261210/phase-rsl-test.json) | 11.63° / 82.31% | **11.15° / 82.13%** | 10.26° / 83.38% |
| [RSL 개발 25,919개](audit/priority-20261210/phase-rsl-development.json) | 4.33° / 95.54% | 4.65° / 97.76% | 4.61° / 97.99% |

테스트 원음에서 모델이 방향을 출력한 11,841프레임을 각 녹음의 고정 방위에 대조하면 두 지표가 허용 오차에 든다. WebRTC 조건은 배열의 첫 번째 마이크에서 10 ms 구간 25개 중 17개 이상을 발화로 판정한 프레임만 사용하며, 이때 787프레임이 빠진다. 개발셋은 같은 녹음에 대한 기존 추론 2회를 재채점했고, 두 규칙 모두 Acc@10이 허용 오차를 벗어났다. RSL 제작자는 5° 간격·두 거리에서 25,920개를 설계했고, 공개 배포본에서 한 파일만 2채널이라 4채널 평가에 25,919개를 사용했다. PhaseCoder 논문에 기재된 수는 26,199개다. [RSL 제작자](https://bidishasharma.github.io/RSL2019/) · [2채널 파일 확인](evidence/inputs/rsl-dev-stereo-interruption.json)

RSL 테스트는 공식 Git 체크아웃(`7db2e47`)과 공개 원음 80개로 독립 실행할 수 있다. 배포 가중치와 원음 해시를 확인하고, 최신 Orbax 로더에 필요한 트리 구조 메타데이터 한 파일을 임시로 생성한다. 이 경로에서 원음 35,064프레임의 클래스가 이전 두 환경의 예측과 모두 일치했다. 실행에 사용한 JAX·Flax 등 패키지 버전과 녹음별 점수를 결과에 기록했다. [독립 실행 코드](local/by_model/phasecoder/phase_rsl_public.py) · [결과·환경 버전](audit/priority-20261210/phase-rsl-public.json) · [RSL2019 공개 원음](https://zenodo.org/records/4925958)

같은 RSL 테스트 원음과 배열 좌표로 논문의 비교 모델 GI-DOAEnet도 실행했다. 공개 PM 체크포인트를 원래의 8 ms 간격으로 채점하면 **9.12° / 86.01%**로, 문헌값 **9.17° / 85.96%**에 근접한다. PhaseCoder에서는 다른 조건을 고정하고 SoXR로 리샘플러만 바꾸면 **10.18° / 83.75%**, WebRTC에서 Silero로 발화 검출기만 바꾸면 **9.22° / 84.80%**였다. 개발셋은 정확히 10°인 프레임이 27,131개여서 경계를 포함하면 Acc@10이 97.99%, 제외하면 79.62%였다. [비교 모델·동일 프레임 결과](audit/priority-20261210/phase-rsl-comparator.json) · [SoXR](audit/priority-20261210/phase-rsl-soxr.json) · [발화 검출기](audit/priority-20261210/phase-rsl-protocol.json) · [개발셋 경계값](audit/priority-20261210/phase-rsl-development.json)

마이크 위치 임베딩의 순서도 검증했다. 공개 가중치를 고정하고 각 입력 패치에 같은 마이크의 좌표가 붙도록 순서만 바꾸면 RSL 테스트는 **24.20° / 43.85%**로 떨어졌고, 정적 LOCATA에서는 발화 522프레임 모두에서 무음 클래스를 출력했다. 베이스라인에는 공개 코드의 순서를 유지했다. [RSL 순서 대조](audit/priority-20261210/phase-rsl-mic-order.json) · [LOCATA 순서 대조](audit/priority-20261210/phase-locata-mic-order.json)

정적 LOCATA에서 논문은 Task 1·2 녹음을 각각 16·14개 사용했고 공개 자료에는 16·15개가 있다. 무보정 입력으로 31개를 모두 실행했을 때 정답 발화 522프레임 중 74개에서 방향을 출력했고, 그중 64개가 ±10° 이내였다. 모든 프레임을 합친 적중률은 출력 프레임 기준 **86.49%**, 전체 발화 기준 **12.26%**다. 개발·평가셋에 같은 가중치를 주고 각 셋의 녹음별 점수를 평균하면 **3.82° / 92.59%**였고, 논문은 **7.44° / 86.96%**다. Task 2에서 한 녹음씩 제외한 15가지 조합 모두 두 지표의 허용 오차를 동시에 충족하지 못했다. 기존에 고정한 인과적 이득 보정을 적용하면 같은 522프레임에서 467개를 출력하고 382개를 맞혔다(**73.18%**). [정적 LOCATA와 녹음 제외 민감도](audit/priority-20261210/phase-locata.json) · [이득 보정 비교](audit/priority-20261210/phase-locata-gain-control.json)

LOCATA도 공개 체크포인트와 원음·위치·발화 주석 244개 파일로 독립 실행했다. 31개 녹음의 771프레임에서 이전 두 환경과 예측 클래스가 모두 일치했다. 방향 출력은 총 78프레임이었고, 그중 발화 주석이 한 샘플도 없는 프레임은 0개였다. [독립 결과·파일 해시](audit/priority-20261210/phase-locata-public.json) · [LOCATA 공개 배포본](https://zenodo.org/records/3630471)

단일 파일 CLI는 기본적으로 `--gain causal`을 사용한다. 위 무보정 측정 조건은 `--gain raw`다. 아래 재실행기는 RSL 테스트 원본 WAV에도 `--rsl-test-dir /path/to/RSL2019/test_data`로 접근할 수 있다. 공개 저장소에서 확인한 가중치는 6M이며, [자체 1.5M 학습 결과](local/by_model/phasecoder/training_runs/)는 논문 1.5M의 정확도에 도달하지 못했다.

LOCATA의 겹침 발화 204프레임 중 38프레임에서 무보정 6M이 방향을 출력했다. 출력 하나를 가장 가까운 화자에 대응시키면 31/38프레임이 10° 이내다. 정답 활성 화자 수를 주고, 비교 논문의 10° 간격 피크 선택과 일대일 대응을 적용하면 같은 프레임에서 11/38이다. 공개 Task 2 녹음 15개 중 10개에는 3명 이상이 동시에 발화하는 구간도 있다. 따라서 어떤 14개를 고르더라도 최소 9개에서 이 구간을 어떻게 처리할지 정해야 한다. 자체 학습한 1.5M 체크포인트 두 개(각 99,168스텝)의 RSL 테스트 MAE는 89.95–90.18°, Acc@10은 1.55–4.88%였다. 논문 Small은 27.77° / 45.73%다. [LOCATA 채점별 분모·결과](audit/priority-20261210/phase-locata-protocol.json) · [LOCATA 비교 모델](audit/priority-20261210/phase-locata-comparator.json) · [Small 실측](audit/priority-20261210/phase-small-real.json) · [피크 선택 방법](https://www.isca-archive.org/interspeech_2023/baek23_interspeech.html)

표 2의 연산량도 동일한 10초 원음에서 검증했다. 2·4·8채널에서 GI-DOAEnet은 문헌 **2.65 / 4.65 / 8.67 GFLOPs**, 실측 **2.66 / 4.65 / 8.67**이었다. 공개 PhaseCoder 6M은 문헌 **8.50 / 16.87 / 33.60**, 실측 **17.86 / 39.05 / 92.12**였다. 동일 가중치의 PyTorch 구현으로 `fvcore`를 실행했고, 공식 JAX 출력과 방위·고도·거리 세 분류 결과가 120개 입력 모두에서 일치했다. PhaseCoder의 선형층만 세어도 **15.99 / 31.73 / 63.22 GFLOPs**다. H100에서의 속도와 메모리는 미검증이다. [PhaseCoder 층별 연산·출력 비교](audit/priority-20261210/phase-table2-fvcore.json) · [GI-DOAEnet 프로파일](audit/priority-20261210/phase-table2-comparator.json)

```bash
phase=.artifacts/env/phasecoder/bin/python
# 독립 RSL 평가. webrtcvad-wheels==2.0.14.post1을 해당 환경에 설치했으면 --webrtc-path 생략
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_rsl_public.py \
  --release models/phasecoder/source --audio-dir /path/to/RSL2019/test_data \
  --webrtc-path .artifacts/tools/rsl-vad --output rsl-test.json
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_locata_public.py \
  --release models/phasecoder/source --data-dir /path/to/LOCATA --output locata-static.json
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_replay.py
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_replay.py --locata-gain
"$phase" -IB local/by_model/phasecoder/phase_development.py
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_replay.py --soxr-control
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_replay.py --paper-mic-order
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_small.py
torch=.artifacts/env/dicow/bin/python
"$torch" -IB local/by_model/phasecoder/phase_comparator.py
"$torch" -IB local/by_model/phasecoder/phase_comparator.py --locata
"$torch" -IB local/by_model/phasecoder/phase_protocol.py locata
"$torch" -IB local/by_model/phasecoder/phase_protocol.py rsl  # silero-vad 6.0 사용
# 표 2는 fvcore==0.1.5.post20221221 필요. 별도 설치 경로는 --fvcore-path로 지정 가능
"$torch" -IB local/by_model/phasecoder/phase_compute.py
"$torch" -IB local/by_model/phasecoder/phase_compute.py --gi-comparator
```

## 모델별 위치

모델마다 `source/`에는 고정 커밋의 공식 Git 체크아웃, `checkpoints/`에는 배포 가중치와 설정, `local/`에는 우리 실행 진입점이 있다. 공식 소스의 라이선스와 제작자 README도 해당 체크아웃에 포함된다.

| 모델 | 용도 | 원본 | 가중치 | 우리 코드 |
|---|---|---|---|---|
| Community-1 | 단일채널 화자분할 → RTTM | [pyannote.audio](models/community/source/) | [Community-1](models/community/checkpoints/release/) | [실행·채점](local/by_model/community/) |
| DiariZen | 단일채널 화자분할 → RTTM | [DiariZen](models/diarizen/source/) | [초기 릴리스·v2·공유 임베딩](models/diarizen/checkpoints/) | [실행·채점](local/by_model/diarizen/) |
| DiCoW v3.3 | 화자 활동을 조건으로 전사 → JSON | [TS-ASR-Whisper](models/dicow/source/) · [공식 파이프라인](models/dicow/source_pipeline/) | [v3.3 및 활동 모델](models/dicow/checkpoints/) | [실행·채점](local/by_model/dicow/) |
| Dixtral_QA | 화자 조건부 전사·QA | [Dixtral](models/dixtral/source/) | [릴리스 설정과 샤드 위치](models/dixtral/checkpoints/release/) | [실행·채점](local/by_model/dixtral/) |
| Nemotron-3 | 스트리밍 화자분할 → RTTM | [NVIDIA NeMo Speech](models/nemotron/source/) | [NeMo 체크포인트](models/nemotron/checkpoints/release/) | [실행](local/by_model/nemotron/) |
| LS-EEND | 8 kHz 화자분할 → RTTM | [FS-EEND](models/lseend/source/) | [AMI·CH·DIHARD·모의 데이터 체크포인트](models/lseend/checkpoints/release/) | [실행·채점](local/by_model/lseend/) |
| SPATEX | 지정한 방향의 화자 음성 추출 → WAV | [SPATEX](models/spatex/source/) | [공개 variable-array 가중치](models/spatex/checkpoints/release/) | [실행·자체 fixed-4 학습](local/by_model/spatex/) |
| PhaseCoder | 다채널 음성의 방위 추정 → CSV | [PhaseCoder](models/phasecoder/source/) | [공개 v1 / 6M 체크포인트](models/phasecoder/checkpoints/release/) | [실행·자체 1.5M 학습](local/by_model/phasecoder/) |
| MOSS-Transcribe-Diarize | 화자별 전사 | [MOSS](models/moss/source/) | [고정 Hub 릴리스](models/moss/checkpoints/release/) | [전용 평가](local/by_model/moss/) |
| ArrayDPS | 다채널 음원 분리 | [ArrayDPS](models/arraydps/source/) | [확산 모델 체크포인트](models/arraydps/checkpoints/release/) | [전용 평가](local/by_model/arraydps/) |

가중치·환경·녹음의 공유 저장소는 `.artifacts`가 가리킨다. 모델별 가중치 경로는 같은 실파일에 연결된다. SPATEX와 PhaseCoder의 공개 체크포인트는 공식 Git 트리에 들어 있다. 자체 학습 결과는 두 모델의 `local/training_runs/`에서 찾는다. 재현을 위해 수정한 upstream 실행본은 `.artifacts/src/`에 있고, 공식 코드에 대한 변경은 [patches/](local/patches/)에서 확인한다. [공식 소스·조건·체크포인트 원장](evidence/ledgers/official_protocol_manifest.json)

**가중치 검증 결과.** 10종의 공식 소스와 서브모듈을 확인했고, 배포 원장에 등록된 파일 106개 중 104개의 SHA-256이 일치했다. 현재 확인할 수 없는 파일은 Dixtral_QA 가중치 샤드 2개다. 두 샤드는 외장 볼륨 `/media/yereum/1897C4D00B061E53`의 고정 revision `83d1ee5649097e4b6c0bd711080aa0cabadd96db`를 가리킨다. 정리 당시 이 볼륨은 마운트되지 않았다. 체크포인트 전체를 사용하려면 해당 볼륨을 연결하거나, 충분한 저장공간에 `python local/tools/fetch_hub.py dixtral --root /path/to/models`로 9.35 GB의 공개 샤드와 설정을 복구한 뒤 릴리스 경로를 연결한다. 두 샤드의 개별 해시는 [배포 파일 원장](evidence/releases.json)에 있다.

## 실행 및 검증

아래 명령은 `own/baseline/` 기준이다. 설치된 공통 CLI는 모델에 맞는 환경을 선택한다. 새 출력 파일명을 사용한다.

```bash
python3 -B -m research_baseline.inference --help
python3 -B -m research_baseline.inference lseend --help
python3 -B -m research_baseline.inference lseend recording.wav speakers.rttm
python3 -B -m research_baseline.inference spatex array.wav target.wav --geometry geometry.json --azimuth 60
```

SPATEX와 PhaseCoder는 입력 채널 순서와 일치하는 미터 단위 `mic_xyz`가 필요하다. DiCoW와 Dixtral의 단일 녹음 경로는 `--activity-rttm` 및 `--conditioning oracle|estimated`를 받는다. MOSS와 ArrayDPS는 위 표의 전용 평가 코드를 사용한다. [공통 입력 계약과 실행 코드](local/research_baseline/inference/run.py) · [데이터셋 단위 ASR 명령](local/research_baseline/inference/cutset.py)

```bash
python3 -B local/prepare_models.py                      # 고정된 공식 소스와 서브모듈 복원
python3 -B local/prepare_models.py --check               # 커밋, 원본 변경 여부, 배포 파일 SHA-256
python3 -B local/prepare_models.py --check spatex lseend
python3 -B -m unittest research_baseline.inference.test_cutset
```

새 checkout에서는 `.artifacts`를 공유 저장소에 연결하거나 빈 저장소로 구성한 뒤 준비한다. 공식 체크아웃은 로컬 Git 원본을 우선 사용하고 필요한 경우 고정 커밋을 원격에서 받는다. 대형 모델 내려받기는 별도다. Hub 릴리스는 [fetch_hub.py](local/tools/fetch_hub.py), LS-EEND·ArrayDPS 직접 배포 파일은 [fetch_direct.py](local/tools/fetch_direct.py), 패치를 적용한 실행본은 [bootstrap.py](local/tools/bootstrap.py), 환경 설치는 [environment.sh](local/recipes/environment.sh)를 사용한다. [고정 버전·환경 목록](locks/)

## 결과와 판정 기준

| 찾고 싶은 것 | 파일 |
|---|---|
| 10종의 논문 표·공식 설정에 대응하는 전체 지표 394행 | [지표별 원장](evidence/ledgers/master_evaluation.csv) |
| 데이터 판본·독립 설치·허용오차까지 검사한 Strict 126조건 | [Strict 원장](evidence/ledgers/FINAL_REPRODUCTION_LEDGER.csv) |
| 연구에서 사용할 수 있는 Practical 126조건 | [Practical 원장](evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv) |
| 별도 관리하는 PhaseCoder/Gemma 24셀 | [Gemma 지표](evidence/ledgers/FINAL_GEMMA_METRICS.csv) |
| 실행별 관측값·산출물 | [실행 증빙](evidence/master-evaluation.csv) · [감사 및 재채점 자료](audit/) |

2026-12-08 동결한 **8종·126조건**에서 Strict 통과는 **35개**, 이를 포함한 Practical 통과는 **69개**다. 모델별 Strict/Practical 통과 수는 Community-1 6/7, DiariZen 10/12, DiCoW 16/20, Dixtral 3/4, Nemotron 0/16, LS-EEND 0/2, SPATEX 0/8, PhaseCoder 0/0이다. MOSS와 ArrayDPS는 10종 지표 원장에서 관리한다. SPATEX의 공개 variable-array 모델과 PhaseCoder의 공개 6M 모델을 실행할 수 있다는 사실은 별도 학습 모델이나 논문 전체 조건의 재현 판정과 구분한다. [동결 집계 및 검증 기록](audit/practical-20261208/validation.json)

## 코드 유지보수와 과거 기록

- [local/by_model/](local/by_model/)은 모델별 진입점이다. 실제 공통 CLI·채점기는 [local/research_baseline/](local/research_baseline/), 실험 실행기는 [local/recipes/](local/recipes/), 자료 준비·검증 도구는 [local/tools/](local/tools/), 회귀 테스트는 [local/tests/](local/tests/)에 있다. 자체 UMA-16 연구는 [local/observations/](local/observations/)에 있다.
- 이전 명령, 관측 실험, 동결된 원장이 사용하는 루트 경로에는 호환 심볼릭 링크가 있다. 실제 코드 편집은 `local/`에서, 데이터 원장 편집은 `evidence/ledgers/`에서 한다.
- 과거 진행 보고서, 실행 명령, 판정 정책, 사전등록 원문 342개를 원래 상대경로와 바이트 그대로 [문서 아카이브](evidence/historical-documents.zip)에 모았다. 과거 실험의 판정 입력을 확인할 때는 `unzip -p evidence/historical-documents.zip PROTOCOL.md`처럼 읽는다. 과거의 원래 경로 전체를 전제로 하는 감사 작업은 정리 전 Git 리비전 `35b7769869`을 별도 작업 트리에 열고 원문과 공유 자산을 연결해 재현할 수 있다.
- 예전 실행의 RAM 파일을 가리키던 끊어진 링크는 [원래 경로 목록](evidence/retired-ram-links.csv.gz)에 기록했다. 등록한 측정값, 판정 원장, 참조 녹음과 체크포인트는 각각의 원장에서 추적한다.
- Dixtral의 11월 29일 재검증 결과는 [판정 기록](audit/reaudit-dixtral/acceptance-test-20261129-0236-sandbox.json)에 있다. 당시 임시 작업본에서 달랐던 파일 23개와 전체 파일의 경로·해시는 [작업본 차이 아카이브](audit/reaudit-dixtral/sandbox-differences.zip)에 보관했다.
