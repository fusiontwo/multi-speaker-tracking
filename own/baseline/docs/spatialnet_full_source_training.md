# SpatialNet 원 학습 데이터 연결과 실제 실행 상태

현재 실험은 공개 체크포인트 평가와 제한된 비교 학습을 우선한다. 아래의 전체 재학습 명령은 자동 큐에서 제외됐다. [논문별 학습시간 검토 및 활성 범위](training_time_audit_ko.md)

이 후속 작업은 **7종 및 A–E 전체 완료 보고가 아니다.** 원 학습을 진행하지 않은
상태에서 소프트웨어 검증을 반복하던 문제를 해결하기 위해, SpatialNet의 실제
LibriSpeech 학습 자료 확보와 장기 학습 실행을 연결했다. 최신 상태는 아래의 실행
기록에서 확인해야 한다. 학습 명령이 저장되어 있다는 사실만으로 실행 중이라고
판정하지 않는다.

## 새로 검증한 사항

- 원 LibriSpeech `train-clean-100` / `train-clean-360`의 전체 132,553발화 목록을
  확보했다. 원 NBSS의 문자열 정렬 후 20/50명 holdout을 적용하여 학습 1,102명,
  검증 70명을 분리했다. 원본 전체 코퍼스를 작은 데이터로 대체하지 않는다.
- REVERB 공식 사이트가 이전한 위치에서 두 원 도구 아카이브를 내려받았다.
  NOISE 파일과 README를 보존하고 전체 아카이브 SHA256도 남겼다.
- 원 gpuRIR commit `06da27dd2621d0598bc63f5b279b96e96c501eb8`을 CUDA 환경에서
  빌드하고, 원 NBSS 함수로 7채널 RIR 및 direct-path target을 실제 생성했다.
- 원격 FLAC과 pinned Parquet의 한 원 음성이 PCM 단위로 동일함을 확인했다.
  1/2/3화자 혼합 모두 원 `LibriCSSDataset.__getitem__`의 로컬 파일 실행과
  비트 단위로 일치했다. 전체 Small 1,772,660개 파라미터에 대해 실제 음성의
  SA-SDR backward/Adam update를 실행했다.
- 전체 단위 테스트는 158개가 통과했다. 범위 응답의 순서, 마지막 부분 조각,
  잘못된 Content-Range/불완전 응답 거부, 같은 조각 재시도를 별도로 검증했다.

실행 증거: `results/logs/spatialnet_streaming_validation.json`,
`results/logs/spatialnet_public_assets.log`, `data_external/spatialnet_original/`.
원문 출처: [SpatialNet](https://doi.org/10.1109/TASLP.2024.3357036),
[LibriSpeech/OpenSLR](https://www.openslr.org/12),
[이전된 REVERB 공식 사이트](https://reverb2014.audiolabs-erlangen.de/download.html).

## 실패를 숨기지 않은 실행 이력

최초 원격 학습은 실제 15 updates 후 Hugging Face dataset viewer의 HTTP 429로
중단됐다. `results/metrics/spatialnet_full_source_small/`과 관련 로그를 보존했다.
묶음 조회 경로도 지연되어 0 updates 상태에서 중지했다. 해당 코드는
`results/logs/spatialnet_streaming_v1_failed_source/` 및
`results/logs/spatialnet_streaming_v2_source/`에 보존했다. 두 실행은 완료 모델이 아니다.

이후 전체 원 FLAC을 로컬 두 저장 계층에 확보하도록 전환했다. OpenSLR 원
아카이브의 공식 MD5, 전체 다운로드 SHA256, 발화별 SHA256을 기록한다.
완료된 아카이브 영수증이 없는 코퍼스로 본 학습을 시작하지 않는다. 모든 샘플이
준비된 뒤에는 학습 step마다 외부 다운로드 서비스를 호출하지 않는다.

RAISE는 사용자 지시로 보류되어 있다. 이 작업에서 유료 API를 호출하지 않았다.
공식 source/revision/SHA를 확인한 SAM/Stable Audio의 재다운로드 가능한 RAM 캐시와
이미 추출 완료된 ASR ZIP만 정리하여 21,366,114,883 bytes를 회수했다.
ASR Test lattice 두 파일은 **byte-exact** gzip 보관으로 1,493,464,903 bytes를
추가 확보했다. 원 데이터, ASR 추출 가중치, 최종 예측과 점수는 변경하지 않았다.
영수증: `results/logs/spatialnet_cache_reallocation.json`,
`results/logs/libricss_test_lattice_archive.json`.

## 실행 및 재시작

```bash
# 실제 감독 프로세스가 현재 수행 중인 단계
cat results/logs/spatialnet_full_source_workflow/state.json

# 원 데이터 전체 취득: 부분 추출이 있으면 동일 원본을 검증하여 재사용
.venv-gpu/bin/python -u -m scripts.acquire_librispeech460_local

# 전체 로컬 코퍼스 준비 후 원 혼합 계산 및 실제 gradient 검증
.venv-gpu/bin/python -u -m scripts.validate_spatialnet_streaming --assets configs/spatialnet_local_original.json

# 최초 학습
.venv-gpu/bin/python -u -m baselines.spatialnet.train_streaming --assets configs/spatialnet_local_original.json --output results/metrics/spatialnet_full_source_local --epochs 100 --size small

# 동일 protocol/source/config로 저장된 batch 위치부터 재개
.venv-gpu/bin/python -u -m baselines.spatialnet.train_streaming --assets configs/spatialnet_local_original.json --output results/metrics/spatialnet_full_source_local --epochs 100 --size small --resume

# 학습이 시작된 이후 PID의 명령까지 대조한 상태 확인
.venv-gpu/bin/python -m scripts.spatialnet_training_status results/metrics/spatialnet_full_source_local
```

감독 프로세스 `scripts/run_spatialnet_full_source_workflow.py`는 실제 취득이 끝난
다음 동일성 검증, 학습, 평균 checkpoint의 Dev ASR, 전체 Test 4,479발화 ASR을
순차 실행한다. Test wrapper는 추가 구현 및 구문 검증 상태이며, 학습 완료
checkpoint를 요구하므로 현재 실제 Test 추론을 실행한 것은 아니다. 각 단계의 실패는 `state.json`에 남기며
완료 단계로 넘어가지 않는다. 실행 영수증은 `results/logs/spatialnet_workflow_launch.json`이다.

배치 2, epoch당 20,000 mixtures/10,000 updates, Adam 0.001, epoch별 0.99 감쇠,
gradient norm 5, 원 SA-SDR/PIT를 사용한다. 100 updates마다 optimizer/scheduler/
Python·NumPy·Torch·CUDA RNG와 batch 위치를 저장한다. 매 epoch마다 실제 원
BLSTM/Kaldi로 session0 전체 544발화를 검증하고, 최상의 WER epoch까지 연속
10개 checkpoint를 평균한다. **100 epochs는 공개되지 않은 원 종료 epoch를
되찾은 값이 아니라 명시적으로 고정한 재구현 예산**이다.

새 검증 실행에서만 재생성 가능한 WAV/lattice 중간 파일을 점수 산출 후 정리한다.
33개 decoder 설정의 모든 텍스트 예측·로그·발화별 점수·입력/중간 파일 해시를
보존한다. 원래의 실험 결과에 이 보존 규칙을 소급 적용하지 않는다.

## 아직 완료되지 않은 범위

이 문서 작성 시점에는 전체 원 음성 코퍼스 취득 단계가 진행 중이다. 전체 Small
학습 완료, Large 학습, 원 평가 조건의 held-out separation/ASR 및 A–E 전체가
완료됐다고 주장하지 않는다. 원 전체 음성 코퍼스와 재구현 RIR은 서로 다른
확인 수준이다. RIR 수·방 크기·높이·흡음 분포·full-ISM 전환점은 공개 코드의
기본값을 명시적으로 사용하며, 저자의 task별 저장 config가 확인된 것은 아니다.
Normalization/kernel 차이도 해소된 것으로 표시하지 않는다.

음성 일부는 `/dev/shm`의 휘발성 저장 공간에 있다. 재부팅 시 전체 취득 명령으로
다시 확보해야 하며, 파일 누락/해시 불일치 시 학습은 실패한다. RAISE 캐시 복구는
학습 저장 공간을 확보한 후 아래 명령으로 수행한다. 기존 접근 승인을 사용하며
유료 추론 API 호출은 없다.

```bash
.venv-gpu/bin/python -m scripts.restore_deferred_model_cache
```

Beyond DER의 원 80,000시간/2.5M-step 사전학습, MCA의 독립 RTM/MC·teacher 및
원 adaptation/KD, PATSE 50h/6h 학습, PhaseCoder/ArrayDPS의 미확정 원 평가 조건,
그리고 이 모든 학습 모델을 사용하는 전체 A–E는 이 실행으로 해결된 것이 아니다.

## 2026-11-22 원 음성 전체 취득 및 첫 학습 업데이트

원 OpenSLR train-clean-100의 MD5는 `2a93770f6d5c6c964bc36631d331a522`, train-clean-360은 `c0e676e450a7ff2f54aeade5171606fa`였다. 파일을 다시 열어 28,539개와 104,014개의 원 FLAC에 대해 발화 ID·크기·SHA256를 전수 확인했다. 확인 당시 132,553개 모두 두 휘발성 마운트 중 하나에 있었다. 원 1·2·3화자 혼합, 타깃과 실제 7채널을 각 seed에서 비트 단위로 검증했다. Small 전체 학습에서 첫 업데이트 후 gpuRIR의 임시 CUDA 메모리 할당이 실패했다. 원 모듈이 프로세스를 종료하기 때문에 실패 전 저장된 위치에서 재실행한다. 초기 16회까지 매 업데이트마다 저장하고, gpuRIR 실행 전에 미사용 PyTorch 할당을 반환한다. GPU 메모리로 중단되면 관측된 여유량에 따라 재시도한다. 8회까지 저장한 체크포인트를 별도로 동결해 시험 녹음의 원 BLSTM/Kaldi 평가를 실행했다. [검증 영수증](../results/logs/spatialnet_complete_source_integrity.json) · [원 혼합 동일성](../results/logs/spatialnet_full_source_workflow/original_mixer_parity.log) · [실행 상태](../results/logs/spatialnet_full_source_workflow/state.json)
# 재부팅 이후 Small과 Large의 원음 학습

대용량 FLAC을 해시로 확인하면서 필요한 발화만 읽는 재개 경로를 사용한다. Small은 2,100회째 optimizer 상태를 저장했다. 1,000회 상태에서는 LibriCSS 시험 4,479발화 전체를 원 BLSTM/Kaldi로 채점했다. Large는 별도 초기화로 같은 460시간 원음 풀·동일한 seed·원 RIR 생성기·7채널로 8회 학습을 끝냈다. 기존 Small 8회 결과의 54발화와 Large 결과를 대조했다. 1,128단어에서 WER은 원 채널 24.91%, Small 35.20%, Large 39.98%였다. Large와 Small의 차이에 대한 9개 상위 세션 bootstrap 95% 구간은 +3.02~+6.97%p다. 기존에 확인한 시험 발화와 초기 학습 상태에 해당한다. 100 epoch 전체 조건의 WER은 최종 가중치와 실제 채점을 요구한다. [Large 가중치 증거](../results/metrics/spatialnet_large_full_source/milestone_8.json) · [동일 발화별 평가](../results/metrics/spatialnet_large_eight_updates/summary.json) · [실행 명령](commands.md)

## 현재 등록된 첫 전체 epoch

첫 epoch의 실제 종료점은 Small의 10,000번째 업데이트다. 새 작업은 현재 저장된 2,100회 상태에서 원 20,000개 혼합·배치 2의 스케줄을 계속하고 원 LibriCSS session0의 544발화를 평가한다. 기존 학습기는 업데이트 직후, epoch 종료 콜백 전에 중단 여부를 검사한다. 개발 평가까지 확보하기 위해 독립 실행 상한을 10,001회로 지정했다. 원 코퍼스를 다시 줄이거나 RIR·목적함수·배치를 바꾸지 않는다. 원 논문의 최종 모델을 복원하려면 당시의 epoch 선택 또는 학습된 가중치를 추가로 확인해야 한다. [현재 작업 명령과 선후 조건](../configs/serial_experiments.json) · [원음 및 재부팅 후 경로에서 측정한 처리시간](training_time_audit_ko.md)
