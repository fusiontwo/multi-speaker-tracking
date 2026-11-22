# 현행 6종 Baseline과 실행 조건

비교 대상은 Beyond DER, MCA-DCF-DS, SpatialNet, PATSE, PhaseCoder, ArrayDPS이다. RAISE는 연구자 지시로 제외했다. 각 데이터셋의 점수, 서로 다른 태스크의 유효 범위, 확인한 오류와 미완료 조건은 최신 [모델 검증표](../results/tables/active_baseline_readiness.csv)와 [24개 데이터 조건](../results/tables/active_baseline_datasets.csv)에 있다. 과거 보고서는 당시 사용한 가중치·채점 규칙과 함께 보존했다.

## Beyond DER

TA/EDA의 화자 수 종료 임계값과 프레임별 활동 임계값을 독립적으로 다룬다. 기본 TA의 활동 임계값 0.50에서 NOTSOFAR의 낮은 출력 확률이 대량 누락으로 이어졌다. 같은 모델에서 NOTSOFAR 개발 36회의로 활동 임계값 0.25를 정했다. 시험 회의는 진단 전부터 조사된 집합이므로 새로운 독립 벤치마크 주장을 하려면 별도 검증이 필요하다. Hybrid는 각각의 가중치와 기존 임계값으로 채점했다.

```bash
.venv/bin/python -m baselines.beyond_der.operating_point --qualification results/metrics/baseline_qualification/beyond_der --checkpoint checkpoints/beyond_der_local_baseline/averaged.pt --output results/metrics/baseline_qualification/beyond_der/inference_profile.json
.venv/bin/python -m baselines.beyond_der.run infer --checkpoint checkpoints/beyond_der_local_baseline/averaged.pt --manifest results/manifests/sessions.jsonl --dataset notsofar --split test --session MTG_32000 --recording mc_plaza_0 --operating-point results/metrics/baseline_qualification/beyond_der/inference_profile.json --run-id qualified-ta --device cpu --output /tmp/qualified-ta.jsonl
```

24개 시험 회의에서 각각 12초를 선택해 실제 파형과 전체 회의 기준으로 매칭한 화자 타임라인을 대조했다. 24곳 모두 정답 발화가 있었고 활동 예측이 완전히 비어 있는 곳은 기존 임계값에서 11곳, 개발 임계값에서 0곳이었다. MTG_32105 약 204.5–216.5초에서는 낮춘 임계값이 주 화자 활동을 살렸다. MTG_32026 약 116.9–128.9초에서는 활동이 생겨도 주된 화자 ID가 정답과 달랐다. GT와 연결할 수 없는 출력은 회색으로 표시했다. [24개 구간의 출처·수치·그림](../results/figures/beyond_activity_review/index.json)

## MCA-DCF-DS

논문의 12.8초 설정은 화자 출력 4개와 잡음 출력 1개를 사용한다. 기존 4출력 로컬 모델의 MTG_32000 파형 4개는 모든 샘플이 같다. 창별 T–F 마스크, 공분산, MVDR 가중치, STFT와 저장 WAV를 추적했다. 당시 tcpWER 230.05%는 실패한 구현을 진단하기 위한 기록이다. 연구 비교에서 개선을 주장하려면 고정된 화자 ID에서 단일 화자·2인 중첩·4인 중첩 조건을 검증해야 한다. 통과 여부는 [기능 검증 설정](../configs/mca_separation_acceptance.json)과 아래 실행으로 확인할 수 있다. 실패한 조건에는 ASR을 다시 적용하지 않는다.

```bash
.venv-gpu/bin/python -m experiments.qualify_mca_masks
.venv-gpu/bin/python -m experiments.mca_separator_lineage oracle
.venv-gpu/bin/python -m experiments.mca_separator_lineage separated
.venv-gpu/bin/python -m baselines.mca_dcf_ds.repair_noise_head
.venv-gpu/bin/python -m baselines.mca_dcf_ds.repair_spatial_transfer
.venv-gpu/bin/python -m experiments.mca_separation_acceptance --profile transfer
```

학습된 잡음 출력 사용, 공통 주파수에 대한 SC 초기화 검사, IPD 투영 및 다섯 출력 head의 기울기를 확인한다. 추가 추출 모델로 파형을 대체하지 않는다. MC와 독립 RTM teacher 전체에 대한 공식 최종 가중치는 미확인이다. [수식과 공식 코드 대응](specs/mca_dcf_ds.md) · [직접 추적한 여섯 가지 화자 쌍](../results/metrics/baseline_qualification/mca_four/MTG_32000/pairwise_stages.csv)

공식 선행 디코더는 수용 한도 안에서 화자 등록 순서를 유지하고, 마지막 창을 녹음 끝에 맞춘다. 이를 반영하기 전 연속 추론에서는 합성 4인 중 3명만 올바른 출력을 받았다. 수정한 연속 추론에서 고정 화자 ID 기준 SI-SDR 개선은 단일 +12.72 dB, 2인 +18.40 dB, 4인 +14.25 dB였다. 4인 중 가장 작은 목표 이득은 +12.18 dB였다. 같은 개발 음원으로 구성한 직접음 배열의 기능 검증이며, 독립된 깨끗한 등록 음성이 주어졌다. 원 시뮬레이션 개발 6장면·36개 소스의 평균 SI-SDR은 원음 −5.51 dB, 이전 가중치 −5.52 dB, 수정 가중치 +3.68 dB였다. 이 개발 장면은 가중치 선택에도 쓰였다. [화자별 쌍대 점수](../results/metrics/baseline_qualification/mca_acceptance/identity_stitched/transfer/sources.csv) · [36개 목표의 비교](../results/metrics/baseline_qualification/mca_acceptance/native_dev/paired.csv)

실제 NOTSOFAR MTG_32000에서 초기 SC가 추정한 화자 네 명을 입력했다. 수정 후 잡음이 이긴 칸은 8,943,548/22,896,216개였고 네 화자 모두 자신이 이긴 칸이 있었다. 각 창의 공분산과 MVDR 가중치를 재계산해 STFT, 복원 파형, 저장 WAV까지 대조했다. 이 회의에서 측정한 것은 7채널 MC 분리와 기준 마이크 NSD를 연결한 로컬 모델이다. 논문의 모든 채널 NSD 융합과 독립 RTM 교사를 사용한 회의별 적응의 성능은 별도 조건이다. [수정 후 단계별 검산](../results/metrics/baseline_qualification/mca_spatial_repair/MTG_32000/mask_diagnosis.json) · [선행 구현의 화자 순서 및 끝 창 처리](../vendor/dcf_ds/local_gb/decode_dcfds_taslp_os.py)

~~~bash
model=results/metrics/baseline_qualification/mca_spatial_repair
gate=results/metrics/baseline_qualification/mca_acceptance/identity_stitched/transfer/summary.json
.venv-gpu/bin/python -m baselines.mca_dcf_ds.infer_four_stream --model-dir "$model" --session MTG_32000 --recording mc_plaza_0 --acceptance "$gate" --output "$model/MTG_32000"
.venv-gpu/bin/python -m experiments.qualify_mca_masks --model-dir "$model"
.venv-gpu/bin/python -c 'import sys,runpy; sys.path.append(".venv/lib/python3.11/site-packages"); runpy.run_module("experiments.qualify_mca_words",run_name="__main__")' --inference-root "$model/MTG_32000" --acceptance "$gate"
.venv/bin/python -m experiments.mca_paired_word_audit
~~~

같은 1,431단어를 같은 Whisper Large-v3와 NOTSOFAR 채점기로 재채점했다. 연속 분리음 tcpWER은 230.05%에서 144.93%가 됐다. 삽입은 2,913개에서 1,833개로 줄었다. 같은 원음 전사에 새 NSD 화자 할당을 적용한 tcpWER은 47.17%다. 4개 분리음 전체를 ASR에 넣는 방식은 실제 회의에서 여전히 원음보다 나빴다. 선행 DCF-DS의 출력 함수는 추정 RTTM을 읽어 길이 0.20초 이상인 구간을 화자별로 잘라 저장한다. 이 경로의 정확한 경계, 피크 정규화, 목표 화자 인덱스와 원음 대조군을 독립적으로 재현했다. [동일 원음과 전체 스트림 재채점](../results/metrics/baseline_qualification/mca_spatial_repair/MTG_32000/paired_words.json) · [RTTM 경로·설정](../results/metrics/baseline_qualification/mca_spatial_repair/MTG_32000/rttm_asr/protocol.json)

기존 A–E의 출처를 대조했다. NOTSOFAR 80회의·160개 장치 녹음·19,331발화의 Oracle은 SC/NSD 화자 활동을 사용한다. 780건 합집합 복구, 719건 고정 행동 복구와 1,390건 기존 정답 훼손의 원자료·집계 해시가 일치한다. 별도의 단어 중복 사례는 이전 3슬롯 가중치를 사용했다. 4개 장치 녹음의 972개 창을 재실행한 결과 같은 STFT 쌍이 나온 창은 0개였고 저장된 PCM과 재실행 PCM이 정확히 일치했다. [A–E 근거별 영향 추적](../results/metrics/baseline_qualification/mca_lineage/observations.json) · [장치별 재실행](../results/metrics/baseline_qualification/mca_lineage/separated_audio.json)

## SpatialNet

공식 Small/Large 블록과 LibriCSS 시뮬레이터를 사용한다. 첫 epoch의 10,000 업데이트는 원 학습 샘플러에서 배치 2로 20,000개 혼합을 읽은 시점이다. 재시작 시 원 optimizer, 스케줄러, 난수 및 다음 배치를 복원한다. 종료 옵션은 첫 epoch 개발 ASR과 스케줄러 상태 저장 후 두 번째 epoch의 첫 배치 전에 멈춘다. 원 2,100회 체크포인트는 독립 파일에 보존했다. 해당 과제의 저자 최종 가중치와 검증으로 고른 10개 epoch 평균은 확보되지 않았다. 시험 216발화의 에너지 선택·정답 스트림 선택을 별도로 보존했다. [이전 체크포인트의 시험 결과](../results/metrics/baseline_qualification/spatialnet/summary.json)

```bash
.venv-gpu/bin/python -u -m baselines.spatialnet.train_streaming --assets configs/spatialnet_recovered_original.json --output results/metrics/spatialnet_full_source_recovery --epochs 100 --size small --continue-from results/metrics/spatialnet_full_source_local --stop-after-epoch 1
.venv-gpu/bin/python -m baselines.spatialnet.continuous --checkpoint results/metrics/spatialnet_full_source_recovery/epoch_001.pt --input "$SEVEN_CHANNEL_WAV" --output "$NEW_OUTPUT" --device cuda
```

승인한 첫 epoch는 정확히 10,000회에서 종료했다. 원 LibriCSS 개발 세션의 6개 녹음·544발화·10,798단어에 원래 BLSTM/Kaldi를 적용했다. 고정 LM 가중치 15, 단어 삽입 페널티 0.5에서 원음은 2,695오류(24.96%), 2,100회 모델은 2,536오류(23.49%), 첫 epoch는 2,098오류(19.43%)였다. 2,100회 때 틀리던 33발화가 완전 정답이 됐고, 완전 정답이던 8발화는 틀렸다. 개발 그리드에서 다시 고른 최소 WER은 19.37%다. 분리 출력 2개 중 정답과 편집 거리가 작은 스트림을 쓰는 개발 기준에서 첫 epoch를 비교 기준으로 사용할 수 있다. 한 부모 세션이고, 정답 없이 출력 스트림을 고르는 정책 및 이 가중치의 독립 시험 성능은 미검증이다. [첫 epoch 체크포인트](../results/metrics/spatialnet_full_source_recovery/epoch_001.pt) · [동일 조건의 WER](../results/metrics/baseline_qualification/spatialnet/first_epoch/summary.json) · [첫 epoch 종료 기록](../results/metrics/spatialnet_full_source_recovery/stop_epoch_001.json)

## PATSE

71개 학습 방에서 실제 2,152회 갱신한 가중치를 네이티브 optimizer 저장본과 모든 텐서가 같은 추론 파일로 내보냈다. 외부 LOCATA 결과는 실측 어레이와 정답 표적 방향을 제공하는 조건부 추출이다. 연구의 네 코퍼스에서는 해당 녹음의 채널 순서에 연결된 화자별 DOA 정답을 확립하지 못했다. 좌표·방향을 임의 추정해 로컬 추출 점수를 채우지 않았다.

```bash
.venv-gpu/bin/python -m experiments.qualify_patse_room
.venv-gpu/bin/python -m baselines.patse.supervised_inference --checkpoint results/metrics/baseline_qualification/patse/room_71.pt --input "$ARRAY_WAV" --conditioning "$TARGET_METADATA" --output "$NEW_TARGET_DIRECTORY" --device cuda
```

[평가 녹음별 결과](../results/metrics/baseline_qualification/patse/targets.csv) · [원 학습 저장본과 내보낸 가중치](../results/metrics/baseline_qualification/patse/export.json)

## PhaseCoder와 ArrayDPS

PhaseCoder는 공개 JAX 공간 인코더와 세 위치 head를 사용한다. NOTSOFAR 평가값은 명목 어레이 기하에서 화자 식별 전이 정확도다. 로컬 물리 위치 오차를 측정하려면 마이크 순서와 결합된 실제 화자 위치가 필요하다. ArrayDPS는 공개 prior와 400단계 추론을 사용했다. NOTSOFAR 4초 구간에는 정답 화자 수와 경계를 주었으며 결과는 그 구간에만 적용된다. 추가 사전학습은 필요하지 않다. [PhaseCoder 실행법](../baselines/phasecoder/README.md) · [ArrayDPS 실행법](../baselines/arraydps/README.md) · [기존 지표와 실행 비용](../results/tables/local_baseline_metrics.csv)

## 추정 RTTM을 사용한 MCA 회의별 최종 검증

두 회의 모두 같은 추정 RTTM, 같은 화자 인덱스와 경계, 공식 DCF-DS WAV 저장 함수, Whisper Large-v3, CHiME8 정규화와 5초 collar를 사용했다. 정답은 채점과 오류 원인 분석에만 사용했다. 첫 회의에서 같은 구간의 원음보다 분리음의 tcpWER이 낮으면 미리 정한 개발 회의 하나에 같은 조건을 적용하도록 등록했다. [개발 회의 선정 기록](../results/metrics/baseline_qualification/mca_acceptance/dev_replication_plan.json)

| 회의 | 입력 | 구간 / 정답 단어 | 시간순 WER | tcpWER | 삽입 / 삭제 / 치환 | 화자 간 중복 후보 쌍 | 중복 후보에 해당하는 삽입 |
|---|---|---:|---:|---:|---:|---:|---:|
| MTG_32000, Test | 원음 | 228 / 1,431 | 39.97% | 38.64% | 136 / 207 / 210 | 130 | 42 |
| MTG_32000, Test | 분리음 | 228 / 1,431 | 32.84% | 26.00% | 105 / 190 / 77 | 21 | 15 |
| MTG_30932, Dev | 원음 | 119 / 1,541 | 47.31% | 92.86% | 497 / 757 / 177 | 185 | 184 |
| MTG_30932, Dev | 분리음 | 119 / 1,541 | 41.60% | 82.28% | 393 / 777 / 98 | 11 | 12 |

중복 후보는 서로 다른 트랙에서 같은 정규화 단어의 시간 구간이 양의 길이로 겹친 쌍이다. 하나의 삽입이 여러 쌍에 참여할 수 있다. 실제 동시 발화도 후보가 될 수 있다. 공식 화자 매칭으로 얻은 단어별 편집 경로를 다시 합산해 삽입·삭제·치환 총계를 검산했다. 개발 회의에서는 tcpWER이 10.58%p 낮아졌지만 삭제는 20개 늘었다. 정답 7명에 대해 전단이 화자 2명만 등록했고, 정답 1,541단어 중 694개는 단어 중점이 다른 화자 구간에만 들어갔으며 6개는 어떤 구간에도 들어가지 않았다. 두 회의에서 중복 감소와 분리 이득이 재현됐지만 미등록 화자 복구와 전체 코퍼스 성능은 미검증이다. [Test 채점·단어 원장](../results/metrics/baseline_qualification/mca_spatial_repair/MTG_32000/rttm_asr/error_audit.json) · [Dev 채점·단어 원장](../results/metrics/baseline_qualification/mca_spatial_repair/MTG_30932/rttm_asr/error_audit.json) · [재현 결과](../results/metrics/baseline_qualification/mca_acceptance/dev_replication.json)

~~~bash
root=results/metrics/baseline_qualification/mca_spatial_repair/MTG_32000
.venv-gpu/bin/python -c 'import sys,runpy; sys.path.append(".venv/lib/python3.11/site-packages"); runpy.run_module("experiments.mca_rttm_words",run_name="__main__")' --inference-root "$root"
.venv-gpu/bin/python -c 'import sys,runpy; sys.path.append(".venv/lib/python3.11/site-packages"); runpy.run_module("experiments.mca_rttm_replication",run_name="__main__")'
.venv/bin/python -m experiments.mca_rttm_error_audit --inference-root "$root"
.venv/bin/python -m experiments.mca_rttm_error_audit --inference-root results/metrics/baseline_qualification/mca_spatial_repair/MTG_30932
~~~

## 개발과 분리한 최종 시험

MTG_32000은 오류 진단에 사용한 시험 회의이며, MTG_30932는 개발 재검증 회의다. 두 회의의 수치를 독립 시험 평균에 포함하지 않았다. 최종 시험 전에 가중치 SHA-256, 코드·설정 파일의 해시, 기능 통과 기록, NSD 임계값 0.50, RTTM 최소 길이 0.20초, 채점 collar 5초를 고정했다. 기존 MCA 경로에서 다루지 않은 7채널 시험 회의 49개 중 세션 ID의 사전 등록 해시 순서로 MTG_32264를 정했다. 시험 후 재선택이나 재학습은 없었다. 전체 프로젝트의 다른 방법이 과거에 이 녹음을 처리했을 가능성은 있다. [동결 기록·후보·실행 명령](../results/metrics/baseline_qualification/mca_final/frozen.json)

MTG_32264의 mc_plaza_0에서 모델은 4개 화자 트랙과 207개 ASR 구간을 추정했다. 정답 1,591단어의 tcpWER은 원음 49.03%에서 분리음 36.27%로 12.76%p 낮아졌다. 시간순 WER은 44.88%에서 35.26%로 낮아졌다. 삽입은 366→236, 치환은 251→140으로 줄었고 삭제는 163→201로 늘었다. 화자 간 중복 후보는 392→106쌍, 중복 후보에 참여한 공식 삽입은 185→75개였다. 이 수치는 한 독립 회의의 성능이다. 이 로컬 모델을 비교에 쓰려면 동일 배열, 동일한 추정 구간·화자 등록, 채점 조건을 명시해야 한다. 저자의 독립 RTM 교사와 회의별 적응까지 적용한 완전한 MCA의 수치는 별도로 남아 있다. [독립 시험 결과](../results/metrics/baseline_qualification/mca_final/independent.json) · [세 회의의 분리된 비교표](../results/tables/mca_estimated_rttm_final.csv)
