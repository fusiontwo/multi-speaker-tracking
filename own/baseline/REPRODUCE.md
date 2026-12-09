# 재현 명령과 checkpoint

## RSL2019 원 발화 전사로 재채점

RSL2019 음원은 RSR2015의 발화 30종이다. 저자 보관 원고의 부록 A 표 A.13에서 문장을 읽고 표 내용의 SHA-256을 검산한다. 12월 2일에 고정한 1,024장면과 2,048문항, 종료된 Gemma 평가의 실제 응답이 필요하다. 두 참조의 원음·공간 입력·질문·생성 결과는 동일하다. 두 번째 참조는 네 위치의 원음으로 확인한 문장 ID 수정까지 적용한다. [자료 출처](https://hal.science/hal-01926338/document) · [입력 파일과 SHA](audit/sprint-20261208/rsl-published-references.json) · [파형 대조](audit/sprint-20261208/rsl-confirmed-phrases.json)

```bash
rsl_ref_dir=.artifacts/outputs/rsl-published-transcripts-20261209
mkdir -p "$rsl_ref_dir"
curl --fail --location https://hal.science/hal-01926338/document --output "$rsl_ref_dir/rsr2015-author.pdf"
taskset -c 3 env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral/bin/python -IB recipes/phasecoder_llm_20261202/pllm_rsl_published.py prepare
taskset -c 3 env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral/bin/python -IB recipes/phasecoder_llm_20261202/pllm_rsl_published.py prepare --out "$rsl_ref_dir/verified" --identity-evidence audit/sprint-20261208/rsl-confirmed-phrases.json
taskset -c 3 env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral/bin/python -IB recipes/phasecoder_llm_20261202/pllm_rsl_published.py score
taskset -c 3 env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral/bin/python -IB recipes/phasecoder_llm_20261202/pllm_rsl_published.py score --out "$rsl_ref_dir/verified"
```

## Practical v1.0 동결과 재실행

2026년 12월 8일 이후에는 [Practical 원장](PRACTICAL_REPRODUCTION_LEDGER.csv)의 동결 상태를 먼저 확인한다. 다음 명령은 기존 증빙을 읽어 126조건·283지표를 재집계하고, 실제로 변경한 공통 CLI를 검사한다. 기존 전체 평가를 다시 실행할 필요가 없다. [판정 기준](PRACTICAL_REPRODUCTION_POLICY.md) · [현재 투입 범위](FINAL_BASELINE_READINESS.md)

```bash
python3 -IB audit/practical-20261208/build.py
env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral/bin/python -IB audit/practical-20261208/gemma_tasks.py
.artifacts/env/lseend/bin/python -IB audit/practical-20261208/verify_audio.py
.artifacts/env/lseend/bin/python -IB audit/practical-20261208/lseend_restore_bound.py
python3 -B -m unittest research_baseline.inference.test_cutset research_baseline.inference.test_inference.InferenceSmoke.test_lseend research_baseline.inference.test_inference.InferenceSmoke.test_lseend_oracle_segments research_baseline.inference.test_inference.InferenceSmoke.test_phasecoder
```

LS-EEND 공통 CLI의 Oracle SAD 입력은 공식 Kaldi `segments`(utterance, recording ID, 시작 초, 종료 초)다. WAV stem이 recording ID여야 한다. `--oracle-sad-segments`를 생략하면 일반 추론이다. DiariZen AISHELL-4의 Practical 입력은 `sox -R original.wav -c 1 mono.wav`이고, 두 판본 모두 같은 PCM 해시를 사용한다. [녹음별 PCM과 RTTM](audit/resolution-20261207/diarizen-repeatable.json)

```bash
python3 -m research_baseline.inference lseend IS1009a.wav oracle.rttm --frontend kaldi-file --max-speakers 5 --oracle-sad-segments segments
```

Gemma는 저장된 T1-first optimizer와 sampler에서 재개한다. 아래 명령은 같은 호스트의 사용자 서비스를 확인하고 빠진 서비스만 시작한다. 학습 관리자는 이미 실행 중인 GPU worker가 반환될 때까지 기다린다. 디스크·메모리 기준과 GPU lock은 기존 worker가 적용한다. CPU 수집기가 저장본과 자유 생성 응답을 검산한다. 디스크 감시기는 여유 공간이 줄면 승인된 보관본을 검증해 이동한다. 종료 평가가 저장되면 후속 서비스가 고정 4채널 SPATEX의 실제 역전파와 원본 Dixtral 청크 교환을 기존 자원 제한 안에서 차례로 실행한다. 최종 등록 G3가 충족되면 기존 로컬 24셀 평가가 이어진다. [실측·경로·기준](audit/sprint-20261208/REPORT.md)

```bash
systemctl --user is-active --quiet baseline-practical-gemma.service ||
    systemd-run --user --collect --unit=baseline-practical-gemma --working-directory="$PWD" -p Type=exec -p Nice=10 /usr/bin/python3 -IB audit/practical-20261208/resume_gemma.py
systemctl --user is-active --quiet baseline-sprint-gemma-evidence.service ||
    systemd-run --user --collect --unit=baseline-sprint-gemma-evidence --working-directory="$PWD" -p Nice=15 /usr/bin/env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 /usr/bin/python3 -IB audit/sprint-20261208/finalize_gemma.py --wait --publish
systemctl --user is-active --quiet baseline-sprint-disk.service ||
    systemd-run --user --collect --unit=baseline-sprint-disk --working-directory="$PWD" -p Nice=15 /usr/bin/python3 -IB audit/sprint-20261208/continue_sprint.py disk
systemctl --user is-active --quiet baseline-sprint-post-gemma.service ||
    systemd-run --user --collect --unit=baseline-sprint-post-gemma --working-directory="$PWD" -p Nice=15 /usr/bin/python3 -IB audit/sprint-20261208/continue_sprint.py controls
systemctl --user is-active --quiet baseline-sprint-fp16.service ||
    systemd-run --user --collect --unit=baseline-sprint-fp16 --working-directory="$PWD" -p Type=exec -p Nice=10 /usr/bin/python3 -IB audit/sprint-20261208/continue_sprint.py amp
```

Gemma의 전체 개발 답변은 기존 GPU 작업이 단계 경계에서 저장한다. CPU 재채점은 `python3 -IB audit/sprint-20261208/gemma_full_development.py 5000 --output /tmp/gemma-dev-5000.json`으로 실행한다. 2,000에서는 기존 T1 32문항, 5,000에서는 T2 32문항, 8,000에서는 T1·T4 총 64문항, 11,000에서는 네 과제 총 128문항의 저장 응답을 사용한다. 입력과 checkpoint 해시를 확인하고 원래 채점기 두 구현으로 검산한다.

12월 8일의 작은 실험을 독립적으로 재검산하는 명령이다. 1.5M 증류의 64 update는 수정 objective의 단일 진단 분기다. 로컬 checkpoint는 기존 `.artifacts/outputs/phasecoder-1p5m-retrain-20261202`에 저장하고 결과에 SHA-256을 남긴다. Dixtral은 녹음 전체의 ASR을 반복하지 않고, 고정 텍스트에서 12개의 다음 토큰 위치만 분석한다. [실험 결과](ROOT_CAUSE_RESOLUTION.md)

```bash
for script in phase_room_rotation phase_array_frame phase_distill; do
    taskset -c 8,9 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB "audit/practical-20261208/$script.py"
done
for script in dixtral_encoder dixtral_logits; do
    taskset -c 10-13 env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .artifacts/staging/shm-relocated/dixtral-torch210-1000/venv/bin/python -IB "audit/practical-20261208/$script.py"
done
for script in spatex_gate spatex_residual; do
    taskset -c 4,5 env CUDA_VISIBLE_DEVICES= PRA_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5 .artifacts/env/spatex-train-gpu/bin/python -IB "audit/practical-20261208/$script.py"
done
```

Gemma의 개발 화자 위치 교환 입력은 아래 명령으로 준비한다. 기존 두 발화와 마이크를 고정하고 방 안의 소스 위치를 바꿔 양쪽 파형을 다시 합성한다. 8,000·11,000에서 기존 GPU 학습기가 같은 질문으로 두 입력을 평가한다. 두 번째 명령은 각 답변이 자기 위치나 전사에 더 가까운지 재채점한다. [대상과 고정 조건](audit/sprint-20261208/interventions.md)

```bash
taskset -c 6,7 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PRA_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/sprint-20261208/gemma_source_exchange.py
python3 -IB audit/sprint-20261208/gemma_source_exchange.py --verify 11000 --output /tmp/gemma-source-exchange-11000.json
```

SPATEX fixed-4의 실제 CPU 8-rank 비교는 아래 첫 명령으로 실행한다. 같은 입력의 16회 훈련 호출과 중단 전후 24회 훈련·개발 호출을 검증한다. 두 번째 명령은 Adam 750의 기존 optimizer에서 시작하며, 두 분기의 매 update를 별도 저장해 재개한다. 두 명령은 순서대로 실행한다. [검증 결과](audit/sprint-20261208/spatex-replica-resume.json) · [개발 패널과 사전 설정](audit/sprint-20261208/interventions.md)

```bash
taskset -c 4-11 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5 .artifacts/env/spatex-train-gpu/bin/python -IB audit/sprint-20261208/spatex_replica_resume.py
taskset -c 4,5 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5 .artifacts/env/spatex-train-gpu/bin/python -IB audit/sprint-20261208/spatex_rank_continuation.py
```

최종 저장본과 독립 응답의 검산은 GPU 없이 수행할 수 있다. 첫 명령은 가중치 검증 후 기존 등록 G3를 출력하고, 두 번째 명령은 보존된 128문항의 각 조건을 재채점한다. 세 번째 명령은 학습·개발의 화자, 원 발화 ID, 방 크기, 발화 전사와 G3 장면의 중복을 검사한다.

```bash
python3 -IB audit/sprint-20261208/finalize_gemma.py --check-existing 11000
python3 -IB audit/sprint-20261208/gemma_full_development.py 11000 --output /tmp/gemma-dev-11000.json
.artifacts/env/dicow-independent/bin/python -IB audit/sprint-20261208/gemma_heldout.py 11000
```

## 이전 Strict 및 모델별 실행 기록

저장소의 이 디렉터리에서 실행한다. 모델별 환경 생성·패키지 설치 명령은 [설치 기록](README.md), 소스 커밋은 [locks/sources.json](locks/sources.json), 설치별 패키지는 [locks/environments](locks/environments), 가중치 경로와 해시는 [공식 자산 원장](official_protocol_manifest.json)에 있다. 인증된 연구 호스트의 .artifacts 경로를 사용한다. 기존 정상 checkpoint를 새 파일로 덮어쓰지 않는다.

소프트웨어 설치 A/B는 같은 호스트와 GPU를 사용한다. Community-1 두 venv가 같은 inode로 참조한 파일은 대조한 26,544개 중 26,178개였다. DiariZen의 torch 2.8 두 venv는 공통 26,780개 중 26,518개를 공유한다. LS-EEND는 패키지 22,458개 및 overlay 1,195개, Nemotron은 파일 28,816개와 Python 인터프리터를 공유한다. Nemotron의 torch·CUDA·NeMo 파일은 두 설치가 개별 보유한다. DiCoW의 DiariZen 전처리용 설치도 일부 의존성을 공유한다. AISHELL-4의 별도 CPU 단계 비교는 등록한 torch 2.11과 2.8 설치를 사용했다. [Community-1 파일 대조](audit/reaudit-community/env_check.json) · [DiariZen 파일 대조](audit/reaudit-diarizen/out/env_check.json) · [LS-EEND와 Nemotron 설치 점검](PROTOCOL.md) · [DiCoW 설치 구성](audit/dicow-direct-20261203/README.md) · [AISHELL-4 별도 등록](audit/diarizen-v2-followup/full-meeting/preregistration.json)

| 모델 | 설치 및 재실행에 사용할 기록 | 공식 채점과 남은 제한 |
|---|---|---|
| Community-1 | `python3 tools/reproduce.py community --dry-run` | 출력된 명령에 대응하는 manifest의 RTTM·UEM 및 pyannote.metrics |
| DiariZen | `python3 tools/reproduce.py diarizen --dry-run` | dscore, collar 0, overlap 포함. 2/4-speaker 환경을 개별 실행 |
| DiCoW | `python3 tools/reproduce.py dicow --dry-run` | oracle/estimated 각각 해당 cutset, meeteval tcpWER |
| Dixtral | `python3 tools/reproduce.py dixtral --dry-run` | LibriSpeechMix cpWER. NSF의 요약 및 QA protocol 미확인 |
| Nemotron-3 | `python3 tools/run_nemo_latencies.py sdm --latencies 0.32 --stack cu13` | 16 GB에서 AMI·AliMeeting 평가 가능. 원본 명령 그대로 실행할 때의 메모리와 검증 범위는 아래 표 참조 |
| LS-EEND | `PYTHONPATH="$PWD/.artifacts/env/lseend-lightning-overlay" .artifacts/env/lseend/bin/python recipes/lseend_official_test_step.py --split dev --full --output .artifacts/outputs/new-lseend-native-dev` | 원본 AMI 설정·SAD 적용 경로와 대응시켜 DER 검산 |
| SPATEX | `python3 -IB audit/final-20261206/resume.py spx6 --minutes 240` | 기존 공통 예산 진단 재개. 공식 fixed-4 진입은 등록한 Gate 통과 후. 공개 variable 평가 명령은 조건 원장의 original_commands |
| PhaseCoder | `python3 -IB audit/final-20261206/resume.py gemma6 --minutes 180` | T1-first resume.pt의 LoRA, projector, Adam, RNG, 샘플 순서를 복원. 6M LOCATA 또는 1.5M G4/G5의 공식 평가를 대신할 수 없음 |

첫 네 모델의 dry-run은 실행할 명령을 출력한다. 실제 실행과 데이터별 scorer·설치 명령은 [모델별 재현 기록](reproduction_commands.md), 개별 조건의 원본 명령, manifest, 환경 A/B, 가중치 및 scorer 근거는 [126개 조건 원장](FINAL_REPRODUCTION_LEDGER.csv)에 있다. SPATEX epoch 85의 SHA-256은 `99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815`다. LS-EEND는 [기존 AMI checkpoint 검증](audit/completion-20261203/lseend/public-checkpoint.json)을 사용한다.

공통 진입점의 연구용 입력 예시다. WAV는 해당 모델에 맞게 준비하고 출력은 새 경로를 지정한다.

```bash
python3 -m research_baseline.inference community meeting-16k.wav community.rttm
python3 -m research_baseline.inference diarizen-v2 meeting-16k.wav diarizen.rttm
python3 -m research_baseline.inference nemotron meeting-16k.wav nemo.rttm --latency 0.32
python3 -m research_baseline.inference lseend meeting-8k.wav lseend.rttm
python3 -m research_baseline.inference dicow meeting-16k.wav dicow.json --activity-rttm meeting.rttm --conditioning estimated
python3 -m research_baseline.inference dixtral meeting-16k.wav dixtral.json --activity-rttm meeting.rttm --conditioning estimated
python3 -m research_baseline.inference spatex array-8k.wav target.wav --geometry array.json --azimuth 45
python3 -m research_baseline.inference phasecoder array8-16k.wav angles.csv --geometry array8.json --gain raw
```

DiCoW와 Dixtral의 RTTM recording ID는 WAV 파일의 stem과 같아야 한다. 배열 JSON의 mic_xyz는 파형 채널 순서의 미터 좌표다. PhaseCoder RAW는 16 kHz로 준비한 3–8채널 파일을 받고 UMA16 직접 선택은 지정한 3–8개 하드웨어 채널과 그 순서를 사용한다. 출력은 250 ms 프레임, 클래스 37은 무출력이다. SPATEX의 CLI는 2–8채널이며 +y에서 +x로 향하는 방위각을 도 단위로 받는다. 9·10채널 공개 시험은 별도 공식 모델 설정을 사용한다.

Gemma T1-first 첫 단계는 Adam 2,000에서 완료됐다. 보존한 `audit/final-20261206/gemma/checkpoints/t1-first-02000.pt`의 SHA-256은 `a64cb51d5d0225e75c370aa3edd51da977f63945ef5931214a045702802c5cdb`다. 434개 Adam 상태의 step이 모두 2,000이고 다음 sampler 위치는 16,000이다. 1,071까지의 학습 이력을 기존 checkpoint와 대조했다. 위 표의 Gemma 재개 명령은 현재 `resume.pt`에서 이어간다. [체크포인트 검산](audit/resolution-20261207/gemma-2000-state.json)

### Nemotron의 16 GB 실행

| 입력과 실행 방식 | 관측 VRAM | 검증 범위 |
|---|---:|---|
| 단일 회의, 위 공통 CLI | GPU 사용 0 | AMI IS1009a 전체 839초를 논리 CPU 두 개에서 42.8초에 처리. 최대 프로세스 RSS 1.87 GiB |
| AMI 한 스트림, 별도 GPU 측정 | 약 1.5 GiB | NeMo GPU streaming 프로세스 사용량. [GPU 측정](evidence/inputs/nemotron-research-path-20261130.json) · [공통 CLI의 CPU 실행](audit/resolution-20261207/locata-cli/nemotron.json) |
| AMI SDM 16회의, 전처리 묶음 3,000초 | 5.62 GiB | 30.4초 latency, cu13 전체 실행 중 PyTorch 최대 할당량 |
| 같은 AMI 16회의, 전처리 묶음 36,000초, 메모리 절약 구현 | 13.89 GiB | 30.4초 latency, cu13. 원본과 같은 묶음·순서·정밀도 유지 |
| NOTSOFAR-1 SC·MHM 각 160녹음, 원본 기본 설정 | 9.06–9.07 GiB | 2채널 조건 × 4 latency × 2설치의 저장된 16회 실행을 확인 |

AMI 원본 전처리는 가장 긴 첫 12개 회의의 STFT를 함께 계산한다. 이 단계의 측정 피크는 21.444 GiB였으며 target을 포함한 원본 예상치는 21.506 GiB다. 메모리 절약 구현은 대기 중인 파형을 호스트에 두고 전처리 임시 버퍼를 먼저 해제한다. NOTSOFAR-1 SC는 두 설치의 30.4초와 1.04초에서 녹음당 posterior가 원본과 일치했다. 이번에 해당 네 실행의 RTTM 640개와 점수를 직접 재대조했다. AMI·AliMeeting의 가장 큰 묶음에는 전체 원본 CUDA 출력을 직접 대조할 24 GB급 장비가 필요하다. [VRAM·출력 검증](audit/resolution-20261207/nemo-vram.json) · [연산별 대조 범위](evidence/inputs/nemotron-patch-diff-table-20261202.md) · [원본 측정과 예상치](audit/nemotron-strict-analysis-20261201/out/memory_decomposition.json)

GPU가 SPATEX를 학습하는 동안 공통 CLI로 같은 IS1009a의 단일 파일을 별도 CPU 프로세스에서 두 번 처리했다. 30.4초 latency 설정에서 42.80초와 41.63초가 걸렸고, 두 RTTM의 4개 화자·395개 구간이 바이트 단위로 일치했다. 단일 파일 CPU와 저장된 GPU 배치 결과를 회의당 최적 화자 대응으로 비교하면 총 4.94초에서 활동 판정이 달랐다. [실행 시간·메모리·입출력 해시](audit/resolution-20261207/nemo-single-cpu/result.json) · [두 번째 CPU 실행](audit/resolution-20261207/nemo-single-cpu/repeat/result.json)

AMI SDM 16회의의 5.62 GiB 경로와 13.89 GiB 경로에서 패딩을 포함한 posterior 저장 영역 152,179,200바이트, 16개 RTTM과 점수가 모두 일치했다. 아래 첫 명령은 CPU에서 이를 검산한다. 두 번째는 AMI SDM의 16 GB 실행 명령이다. 완료한 점수가 있으면 기존 실행을 유지하고, 새 추론이 필요하면 공유 GPU가 빌 때까지 기다린다. 모델 배치 크기는 32이며 전처리 시간 예산만 3,000초로 설정한다.

```bash
python3 -IB audit/resolution-20261207/nemo_vram.py
python3 tools/run_nemo_latencies.py sdm --latencies 30.4 --stack cu13
```

```bash
python3 -IB audit/resolution-20261207/build_ledger.py
python3 -IB audit/completion-20261203/acceptance/pass_bindings.py
OMP_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5 .artifacts/env/spatex-train-gpu/bin/python -IB audit/resolution-20261207/spatex_arrival.py
OMP_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5 .artifacts/env/spatex-train-gpu/bin/python -IB audit/resolution-20261207/spatex_activity.py
OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu .artifacts/env/phasecoder-gpu/bin/python -IB audit/resolution-20261207/phase_centroid.py
OMP_NUM_THREADS=1 .artifacts/env/nemotron-official-cu13/bin/python -IB audit/resolution-20261207/nemo_reference.py
```

고정 경로와 정상 상태는 SPATEX [실행 결합 정보](audit/completion-20261203/spatex/single/matched-registration.md), PhaseCoder [branch별 상태](audit/final-20261206/phase), Gemma [실제 update별 commit 시각](audit/final-20261206/gemma/commits.jsonl)에 나뉘어 있다. CPU·GPU 실행에는 기존 메모리, 디스크, PSI, 직렬 GPU 점유 제한을 적용한다.

7일 실험의 설치와 재개 지점은 아래와 같다. `serial.py`는 기존 GPU lock, cgroup, RAM·디스크·PSI 보호 조건을 적용하는 등록 worker를 실행한다. Gemma는 로컬 11,000-update 계획의 optimizer·projector·LoRA·RNG와 누적 sampler 이력을 복원한다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/lseend/bin/python -IB audit/resolution-20261207/lseend_oracle.py
python3 -IB audit/resolution-20261207/causal_receipts.py
python3 -IB audit/resolution-20261207/gemma_fields.py
python3 -IB audit/resolution-20261207/serial.py
python3 -IB audit/final-20261206/resume.py c1 --minutes 180
```

SPATEX fixed-4의 공식 규모는 10,000장면 × 100 epoch, 전역 batch 8에서 명목 125,000 optimizer step이다. 같은 수의 장면을 처리한 진단 분기를 이 값에 합산하지 않는다. PhaseCoder의 논문은 clean 670,000 step과 distractor 30,000 step, 전역 batch 512를 명시한다. 로컬 회전 checkpoint의 Adam 98,656은 해당 학습의 진행률에 포함하지 않는다. [SPATEX epoch 및 resume 명령](recipes/spatex_fixed4_full_20261202.sh) · [PhaseCoder 원문 §3.2](https://arxiv.org/html/2601.21124v2)

AISHELL 실제 입력 재검증은 `.artifacts/env/community/bin/python -IB audit/resolution-20261207/diarizen_pcm.py`다. 60개의 보관 mono FLAC와 첫 설치의 20개 파일을 원래 hash에 결합한다. LS-EEND 분석은 HDF5 threshold와 원본 SAD를 고정하고 recording별 하나의 최적 화자 매핑을 고정한 뒤 경계·안정 구간의 오차를 합산한다. SPATEX 비교용 소스는 `python3 -IB audit/resolution-20261207/spatex_source.py`로 생성한다.

[등록 전체 산출물 회귀 채점](audit/resolution-20261207/rescored) · [Dixtral 원본 두 shard](audit/completion-20261203/dixtral/public-copy.json) · [승인된 중복 부분 다운로드 정리 내역](audit/resolution-20261207/duplicate-part-removal.json)


추가 실제 녹음 검증에는 LOCATA dev Task 2 recording 1 전체 6.302667초와 OptiTrack에서 역산한 배열 좌표를 사용했다. 입력 생성과 출력 무결성 재검사는 다음 명령으로 실행한다. 이 호출의 ASR conditioning은 Community-1이 생성한 RTTM이다. 원본 48 kHz 데이터와 채널별 resample 명령은 [입력 기록](audit/resolution-20261207/locata-cli-input.json)에 있다. [모델별 출력·자원 기록](audit/resolution-20261207/locata-cli)

```bash
OPENBLAS_NUM_THREADS=1 .artifacts/env/community/bin/python -IB audit/resolution-20261207/locata_cli.py
python3 -IB audit/resolution-20261207/locata_cli.py community diarizen-v2 lseend nemotron phasecoder spatex dicow dixtral
python3 -IB audit/resolution-20261207/spatex_score.py
```

SPATEX의 선택 인자 `--attention-groups 4`는 같은 attention 연산의 독립 그룹을 나누어 계산한다. 각 그룹마다 모든 시간 token과 해당 장면의 마이크를 사용한다. PhaseCoder는 FFmpeg에서 한 번에 250 ms씩 읽으며 입력의 불완전한 마지막 프레임을 채점에서 제외한다. 두 경로의 원본 비교 및 적용 범위는 [원인별 기록](ROOT_CAUSE_RESOLUTION.md)에 있다.

다음은 남은 GPU 시간을 추정하는 기준이다. SPATEX의 이전 effective batch 8 측정값은 분당 6.40 update였다. 동일 처리량에서 125,000 step은 학습만 약 326 GPU시간이다. 로컬 450·750 checkpoint와 3,400-step 진단 분기를 공식 step으로 인정한 수는 0이다. Gemma T1-first Adam 1,071일 때 최근 50회 중앙값은 저장 포함 9.295초/update였다. 같은 처리량이면 2,000까지 2.40시간, 로컬 11,000까지 25.64시간이며 개발 평가·자원 대기는 별도다. PhaseCoder는 과거 effective batch 512의 단축 schedule·부분 RIR 스트림에서 clean 분당 464.3회, noisy 340.1회였다. 이 속도에서 clean 670,000회와 noisy 30,000회는 약 25.52 GPU시간이다. RIR 전체 생성과 대기는 이 추정에 포함되지 않으며 공식 경로로 인정한 step은 0이다. [원래 처리량](audit/completion-20261203/resources/training-costs.json) · [Gemma 실측](audit/final-20261206/gemma/commits.jsonl)

최근 연구 경로의 코드 커밋은 `298acbc2e`다. DiariZen의 역사적 입력 교차 대조는 `.artifacts/env/diarizen-gpu/bin/python -IB audit/resolution-20261207/diarizen_cross.py`이며, 전체 20개 회의는 `--all`을 추가한다. PhaseCoder 전환 재생은 저장된 Adam 98,656과 `phase/transition-streams.json`을 읽는 [스크립트](audit/resolution-20261207/phase_first_update.py)를 사용한다. 노드별 작업은 앞서 명시한 기존 GPU 직렬 실행기를 따른다.

Gemma의 개발 위치 필드 대조는 `.artifacts/env/dixtral-gpu/bin/python -IB audit/resolution-20261207/gemma_spatial_fields.py`가 현재 T1-first checkpoint에서 실행한다. 저장한 실험에는 실행 당시 checkpoint SHA-256, 원본 embedding·index 해시, 학습·개발 음원 수 및 개발 예측이 있다. 장기 실행기는 `systemctl --user status baseline-resolution-coordinator`에서 확인할 수 있으며, 각 계산은 기존 보호 서비스에서 실행한다.

T4 훈련 질문의 중복 위치 복원은 `.artifacts/env/dixtral-gpu/bin/python -IB audit/resolution-20261207/gemma_question_binding.py`로 확인한다. 훈련용 SFT manifest는 기존 파일을 읽고, 6개 질문의 동일 화자·전사를 보존한 채 Appendix D의 상대 거리 질문을 적용한다. 현재 checkpoint의 sampler 이력에서 이전 노출을 검사한다.

SPATEX 원래 역변환과 DC·Nyquist 교정의 직접 대조는 `.artifacts/env/spatex-gpu/bin/python -IB audit/resolution-20261207/spatex_inverse.py cuda`이다. AMP 대조는 `--amp`를 추가한다. `spatex_inverse_patch.py cpu` 및 `spatex_inverse_patch.py cuda`는 pinned 원본 파일에 별도 패치를 적용한 모델을 로드한다. GPU에서는 실제 평가에서 보존한 projected 출력 hash와 대조한다. Dixtral의 두 마이크 음향 교환은 읽기 전용 가중치 mount에서 `.artifacts/env/dixtral/bin/python -IB audit/resolution-20261207/dixtral_exchange.py`로 재현한다. 각 GPU 명령은 통상 보호 wrapper에서 실행한다.

Gemma 원문의 5단계 마지막 경계는 11,000 step이다. `.artifacts/env/dixtral-gpu/bin/python -IB audit/resolution-20261207/gemma_curriculum.py`는 현재 checkpoint의 모든 sampler 호출을 검증하고 추가 질문·원본 Appendix C·실제 학습 자료를 대조한다. 보완 후 3·5단계 T2 고유 QA는 각각 2,500개, 5단계 T4는 5,000개다. 전체 88,000회 제시 중 새 QA의 첫 update는 3,505이고 기존 여섯 T4 질문의 교정이 첫 반영되는 update는 5,767이다. [원문 표와 전수 대조](audit/resolution-20261207/gemma-curriculum.json) · [논문 Appendix C](https://arxiv.org/html/2601.21124v2)

LS-EEND는 `python3 -m research_baseline.inference lseend recording-8k.wav streaming.rttm --streaming`으로 공개 recurrent decoder를 실행한다. 초기 CNN state와 녹음 끝의 지연 프레임 flush는 저자 구현을 사용한다. feature 추출은 전체 파일을 읽는다. [저자 streaming 코드](https://github.com/Audio-WestlakeU/FS-EEND/blob/adcdde1327bc731cc4e718aa009b8d78317388e5/LS-EEND/streaming_infer_dia.py)

PhaseCoder 1.5M의 stage 간 optimizer 보존은 `taskset -c 8,9 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB tools/test_phasecoder_1p5m_resume.py`로 검증한다. 과거 축소 학습에서 소실된 moments가 필요한 경우 복구 가능한 마지막 짝에서 다시 계산해야 한다. 새 checkpoint의 경우 선택된 clean 상태에서 AdamW count도 이어진다. [검증 내역](audit/resolution-20261207/phase-optimizer-handoff.json)

T1-first의 Adam 1,071·2,000·11,000에서는 전체 원래 개발 T1 32개를 동일 dry mono로 자유 생성한다. native, 공간 projection 영점화, 유효 160 ms 슬롯 순서 교환을 비교하고 기존 4개 대조와 나머지 28개를 별도 집계한다. 각 출력은 checkpoint SHA-256, 발화 ID, 정답, 생성 결과 및 필드별 오차와 저장한다. 이 개발 채점은 논문 24셀의 분모와 별개다. [평가 코드](audit/final-20261206/gemma_t1_controls.py)

두 Nemotron 호환 설치의 AMI SDM 0.32초 결과를 비교하려면 두 설치의 score.json 생성 뒤 다음을 실행한다. RTTM 비교는 화자 ID를 녹음별로 대응시키고 평가 구간 안의 시작·끝을 마이크로초 단위로 보존한다. LS-EEND 장시간 CLI의 입력은 EN2002c 원본 Mix-Headset이다.

```bash
python3 -IB audit/resolution-20261207/nemo_full_compare.py
python3 -IB audit/resolution-20261207/nemo_rttm_changes.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/nemotron-official-cu13/bin/python -IB audit/resolution-20261207/nemo_threshold.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .artifacts/env/lseend/bin/python -IB audit/resolution-20261207/lseend_long_cli.py
```

Gemma T1의 기존 개발 32장면에 대한 반대 방위 입력도 준비했다. 동일 파형에서 목표 및 마이크 좌표계를 함께 180° 회전시킨 뒤 공개 6M의 188×256 spatial token을 계산했다. 방향이 바뀌는 정답은 31개다. 나머지 한 개는 무음이며 양쪽 정답이 같다. 기존 네 쌍은 원래 bundle 해시를 검산해 재사용했다. T1-first 1,071·2,000·11,000 평가에서 같은 dry mono와 같은 질문으로 두 자유 생성 결과를 저장한다. 렌더가 기존 native feature와 같을 때는 기존 생성 결과도 재사용한다. [32쌍 입력·정답·해시](audit/resolution-20261207/gemma-t1-bearings.json)

SPATEX 발화 재표본화의 정확한 재개와 Gemma 1,071의 자유 생성 점검은 현재 GPU 조정자가 담당한다. 조정자가 종료된 호스트에서 원래 자원 한도와 checkpoint를 이어받는 명령은 다음과 같다. 완료된 평가에서 실제 영수증이 있는 작업은 건너뛴다. 두 설치는 같은 물리 GPU를 공유한다.

```bash
systemd-run --user --collect --unit=baseline-resolution-coordinator --working-directory="$PWD" -p Type=exec -p Nice=10 /usr/bin/python3 -IB audit/resolution-20261207/serial.py
systemctl --user status baseline-resolution-coordinator
python3 -IB audit/resolution-20261207/gemma_bearing_scores.py
```

PhaseCoder의 새 로컬 학습 계획은 `label_empty_context=true`를 기록한다. 이전 계획의 정확한 resume에는 당시의 동작을 유지한다. 실제 LibriSpeech 파형과 RIR의 무음 supervision 대조는 아래 명령으로 재현한다.

```bash
taskset -c 8,9 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/resolution-20261207/phase_silent_repair.py
```

Gemma Adam 1,071의 LoRA·projector·optimizer·sampler·RNG를 담은 원본 checkpoint는 `audit/final-20261206/gemma/checkpoints/t1-first-01071.pt`에 보존했다. SHA-256은 `3201f57c6e03f29649654ee042e9cb04dc4ea12807a3de6a7cbe4143d6eb4dc8`이다. 같은 로컬 저장소에서 다음 update가 `resume.pt`를 원자적으로 교체해도 개발 평가와 연결된 checkpoint를 열 수 있다. [검증에 사용한 해시](audit/final-20261206/gemma/t1-controls-1071/summary.json)

SPATEX fixed-4 발화 교체 실험은 304/304회에서 끝났다. 로컬 `.artifacts/outputs/spatex-speech-resampling-control/checkpoint.pt`의 SHA-256은 `89e9c8805c10f8ee187af5494036c7e754ab3da258f6081d29a2a2fdc3e71c2e`다. 저장된 두 예산의 개발 결과를 같은 장면·gain 단위로 다시 비교하려면 `python3 -IB audit/resolution-20261207/spatex_speech_compare.py`를 실행한다. [128회와 304회의 직접 비교](audit/resolution-20261207/spatex-speech-resampling/paired-development.json)

Nemotron 0.32초 AMI SDM의 A/B 수치 대조에서 첫 90회와 첫 speaker-cache 갱신을 재현하는 명령은 아래와 같다. 전체 회의 길이에 적용하는 GPU 작업은 조정자가 기존 자원 제한 안에서 실행한다. 재개 시에는 해당 설치가 저장한 streaming state, 누적 출력, RNG 및 동일한 입력 해시를 사용한다. 90회 지점에서는 전체 길이 실행의 캐시와 posterior를 기존 실측값에 대조한다. [90회 결과](audit/resolution-20261207/nemo-conv-cache/comparison.json)

```bash
bash audit/resolution-20261207/nemo_cache_precision.sh conv
python3 -IB audit/resolution-20261207/nemo_full_compare.py --stable
```

위의 전체 비교 명령은 두 설치의 `nemo-stable-full/{A,B}/score.json`이 생긴 뒤 실행한다.

DiCoW의 단독 장문 입력에서 유효 길이 마스크를 적용하려면 단일 녹음 명령에 `--respect-frame-mask`를 추가한다. 이 연구용 옵션은 attention mask가 있는 단독 장문에서만 작동한다. NOTSOFAR-1의 원본 평가에는 당시 코드와 설정을 사용한다. Plaza 전체 594토큰 복원은 decoder의 Linear 및 cross-attention 계산 단위도 동일하게 맞춘 진단 결과다. [전체 구간 A/B](audit/resolution-20261207/dicow-mask/comparison.json)

```bash
python3 -m research_baseline.inference dicow input.wav output.json --activity-rttm activity.rttm --conditioning estimated --respect-frame-mask
.artifacts/env/dicow-independent/bin/python -IB audit/resolution-20261207/dicow_mask_dev.py
python3 -IB audit/resolution-20261207/dicow_mask_compare.py
```

LS-EEND의 기존 matched-device 비교를 복구할 때는 `python3 -IB audit/resolution-20261207/lseend_device_recover.py --check`로 등록된 선행 작업의 마지막 상태, 시스템 저널의 invocation과 이전 부팅 ID를 대조한다. 직렬 coordinator가 기존 4 GiB 상한·CPU 한 개·원래 2개 GPU lock과 현재 호스트 guard 안에서 원래 worker를 실행한다. 결과 경로는 `audit/lseend-background-followup/block3-attribution/device-pair/outcome.json`이다.

Gemma의 등록 개발 대조는 160개 생성 토큰, 논문 평가는 greedy 1,024개 생성 토큰을 사용한다. Adam 1,071의 동일 개발 응답 64개 중 5개가 160개에서 종료 토큰을 내지 않았다. `gemma-decode-1071` 대조는 저장 checkpoint로 이 응답과 이미 종료된 대조 응답을 다시 생성하고 기존 160-token prefix를 확인한다. 공개된 논문 평가 규칙은 기존 공식 평가 드라이버에도 반영돼 있다. [논문 §4.2](https://arxiv.org/html/2601.21124v2) · [평가 드라이버](recipes/phasecoder_llm_20261202/pllm_gemma_run.py)

Gemma T1-first는 단계 2,000과 11,000에서 해당 가중치·optimizer를 보존하고, 원래 여덟 G3 대조와 두 채점기를 실행한다. 전체 로컬 학습이 끝나고 등록 대조를 충족하면 `GEMMA_SCORE_LOCAL_11000=1`로 같은 모델을 불러와 재구성한 Synthetic·RSL 입력별 예측을 저장한다. 실제 원고의 1,024-token greedy 설정과 로컬 채점기 두 개를 사용한다. 완료한 4,096문항과 로컬 24셀의 묶음은 [기존 두 채점기의 결과](audit/resolution-20261207/gemma-local-final.json)와 [최종 분모·커버리지](audit/sprint-20261208/gemma-terminal/REPORT.md)에서 확인할 수 있다. 저자 데이터·scorer를 요구하는 공식 셀은 별도 원장에 남긴다. 보관된 여덟 응답으로 이 채점·중단 재개 경로를 대조했고 두 채점기의 공통 수치 25개가 일치했다.

PhaseCoder의 과거 임의 배열 전환 시점에서 실제로 무음 발췌가 들어간 update와 오프셋은 `.artifacts/env/phasecoder-gpu/bin/python -IB audit/resolution-20261207/phase_transition_silence.py`로 다시 찾는다. 원래 Adam 98,656, optimizer와 sampler부터 그 라벨만 바꾼 matched carry 실행은 GPU 직렬 서비스의 `phase_carry_silence.py`다. 중단 후 같은 명령은 마지막 온전한 상태와 데이터 위치를 복원한다. Gemma의 생성 길이 대조에서 raw token ID별 반복은 `python3 -IB audit/resolution-20261207/gemma_decode_scores.py`로 재계산한다.

SPATEX의 방·RIR 대조는 `audit/resolution-20261207/spatex_room_resample.py`를 이전 speech-resampling과 같은 spx6 guard로 실행한다. Adam 3,096에서 시작하여 304회 동안 기존 분기에 기록된 발화·enrollment·방위·상대 레벨·optimizer stream을 재사용하고, 각 장면의 방 크기·잔향·음원 거리를 원본 학습 sampler로 다시 뽑는다. 방위가 유지되는 기존 radial renderer와 각 소스의 기준 마이크 RMS를 사용한다. 공식 누적 학습량에는 0회를 산입한다. 각 update의 저장 위치는 `.artifacts/outputs/spatex-room-resampling-control/checkpoint.pt`이고 등록 개발 대조는 `audit/resolution-20261207/spatex-room-resampling/dev-304.json`에 게시된다.

LS-EEND는 등록된 AMI 추론 YAML의 기본 화자 슬롯 4개를 사용한다. 동일 checkpoint의 S=5 실행은 `python3 -m research_baseline.inference lseend recording-8k.wav recording.rttm --max-speakers 5 --streaming`이다. 이 값은 decoder가 예측할 수 있는 최대 화자 수이며 oracle 화자 수나 SAD를 제공하지 않는다.


LS-EEND의 AMI 전체 회의 plain-file 입력 경로를 공통 CLI로 재현하는 명령은 `python3 -m research_baseline.inference lseend recording-8k.wav recording.rttm --max-speakers 5 --frontend kaldi-file`이다. 같은 특징을 recurrent decoder로 처리하려면 `--streaming`을 붙인다. 저자의 Kaldi 일반 파일 입력은 float64로 읽고 마지막 완전한 100 ms까지 사용한다. 공개 단일 파일 WAV 입력은 float32 원음을 사용한다. 두 경로의 저장된 AMI eval/dev 로짓에 대해 `python3 -IB audit/resolution-20261207/lseend_reader_decisions.py`로 임계값을 넘나든 모든 시각·화자 슬롯을 다시 구할 수 있다. [34개 회의별 출력](audit/resolution-20261207/lseend-reader-decisions.json)

SPATEX의 방위 노출 대조는 같은 spx6 환경에서 `audit/resolution-20261207/spatex_room_resample.py --new-directions`로 재개한다. 고정 방위 분기의 1,216개 방 파라미터와 매번 일치하는지 확인하고, 새 방위마다 좌표에 대응하는 RIR과 azimuth vector를 생성한다. 독립 checkpoint는 `.artifacts/outputs/spatex-direction-resampling-control/checkpoint.pt`, 개발 평가는 `audit/resolution-20261207/spatex-direction-resampling/dev-304.json`이다. Adam 3,400 완료 checkpoint의 SHA-256은 `f25287c8f38ee2b22bb64106d497d223b06f2bacb81231aa97b18f50749cb443`이다. 당시 32개 훈련 방위와 32개 개발 방위의 겹침은 3개였다. [각도 목록](audit/resolution-20261207/spatex-direction-support.json)

로컬 T4 채점기의 무음 장면 오판은 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral/bin/python -IB audit/resolution-20261207/gemma_t4_silence_scores.py`로 재현한다. 검사기는 Git의 수정 전 두 채점기 및 현재 두 채점기를 같은 고정 예측 2,048건에 적용한다. 기존에 채점한 Granite 대체 시스템 결과를 사용하며, Gemma의 독립 평가셋 개방 조건은 유지한다.

DiariZen에서 DiCoW·Dixtral로 추정 화자 활동을 전달할 때는 `python3 -m research_baseline.inference diarizen-v2 meeting.wav meeting.rttm --clip-to-audio`로 녹음 경계에 맞춘 RTTM을 생성할 수 있다. 마지막 프레임의 패딩까지 포함한 원본 RTTM은 기본 명령으로 얻는다. AISHELL-4 40개 파일 확인은 `.artifacts/env/dixtral/bin/python -IB audit/resolution-20261207/diarization_rttm_bounds.py archive`로 재현한다. [저자 설명](https://github.com/BUTSpeechFIT/DiariZen/issues/22)

위와 같은 DiariZen 실행 환경에서 `diarization_rttm_bounds.py score`는 저자 dscore로 경계 처리 전후의 2·4화자 전체 결과를 대조한다. T1·T3 보조 채점의 이전 결과와 대조하려면 `OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral/bin/python -IB audit/resolution-20261207/gemma_location_scores.py`를 실행한다. Dixtral의 마이크 동기 측정은 같은 환경에서 `audit/resolution-20261207/dixtral_acoustic_alignment.py`로 재현한다.

Gemma 완료 기록이 atomic optimizer 저장 직후에 잘렸다면 정상 재개 명령이 optimizer에 포함된 sample history에서 해당 줄을 복원한다. 기존 Adam 1,071의 사본으로 이 동작을 독립적으로 확인하는 명령은 `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 .artifacts/env/dixtral-gpu/bin/python -IB audit/resolution-20261207/gemma_journal_replay.py`다. 복구한 update의 저장 지연은 알 수 없어 ETA 중앙값에서 제외한다.

PhaseCoder 자유음장 좌표 수정의 독립 검증 명령은 `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/resolution-20261207/phase_freefield_origin.py`다. 원본 Git revision과 두 LibriSpeech split을 읽어 같은 입력의 JAX 파형과 과거 128장면 검증 입력 해시를 비교한다.

Community-1의 MSDWild 공개판 교차 적용은 `audit/final-20261206/community.py --changed-partitions`를 기존 Community CPU 실행 환경에서 사용한다. 보존한 259개 실행 파일의 SHA-256, 원래 490개 참조 시간과 각 녹음의 Miss·FA·confusion을 재검증하는 명령은 `python3 -IB audit/resolution-20261207/community_cross_score.py`다.

평행이동 오류가 실제 모델에 미친 영향은 `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/resolution-20261207/phase_origin_predictions.py`로 확인한다. 회전 배열과 임의 배열 각각 같은 발화와 방위를 공개 6M과 두 1.5M 체크포인트에 넣고, 강제 방위와 무출력 허용 점수를 별도로 기록한다.

동결된 인수 검사 `python3 -B tools/acceptance_test.py`는 원본 가중치를 전부 해시한다. 16 GB GPU 호스트에서 Gemma와 동시에 실행했을 때 두 작업 모두 기존 메모리 PSI 제한에 도달했다. 직렬 실행기는 Gemma optimizer를 저장한 뒤 동결 검사를 독점 실행한다. 현재 호스트의 읽기 캐시 사용을 재현하려면 아래와 같이 Ubuntu noble의 검증된 패키지를 프로젝트 안에만 풀고 `python3 -IB audit/resolution-20261207/package_acceptance.py`를 사용한다. 이 라이브러리는 검사 프로세스가 새로 읽고 닫은 파일 페이지에 POSIX 캐시 힌트를 준다.

```bash
mkdir -p .artifacts/outputs/acceptance-io-tools
(
  cd .artifacts/outputs/acceptance-io-tools
  apt-get download nocache=1.1-1 &&
    echo '5a3dbe6957d11dc5ea8f5ac21fe9e0fd85d1142e52ebbebb90a0e0d8902738b8  nocache_1.1-1_amd64.deb' | sha256sum -c - &&
    dpkg-deb -x nocache_1.1-1_amd64.deb unpacked
)
```

AISHELL-4 2화자 B의 최초 추론 명령은 프로젝트 심볼릭 링크를 통해 동일한 가상환경을 호출했다. 동결 검증기가 요구하는 절대 경로에서 보존한 20개 입력과 RTTM의 해시를 다시 확인하고, 해당 가설로 원본 dscore를 실행한 명령과 최초 명령을 함께 기록했다. 재개 후의 20개 회의 DER와 pooled DER는 전부 일치했다. pooled JER의 마지막 자리는 16.432652307460170%에서 16.432652307460174%로 달라졌다. 재개 묶음에는 새 inference가 0건이다. 기존 호스트에서는 `python3 -IB audit/resolution-20261207/diarizen_canonical_resume.py`로 발행한 묶음을 확인한다. [두 실행의 경로·해시·명령](audit/resolution-20261207/diarizen-canonical-resume.json)

고정 선형 배열의 거울 대칭과 개발 32개 quiet-target 요청의 끝단 마이크 지연 차이는 `CUDA_VISIBLE_DEVICES= TORIO_USE_FFMPEG_VERSION=5 PRA_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 .artifacts/env/spatex-train-gpu/bin/python -IB audit/resolution-20261207/spatex_linear_array.py`로 검증한다. 이 명령은 원래 preflight와 같은 두 renderer thread를 사용해 원래 RIR과 source 파형의 해시를 대조한다.

선형 배열에서 실제 방위와 거울 방위를 비교하는 명령은 위와 같은 CPU 환경에서 `.artifacts/env/spatex-train-gpu/bin/python -IB audit/resolution-20261207/spatex_mirror_cues.py`다. 각 장면의 모델 가중치와 파형을 고정하고 두 방향 입력만 교환한다. 두 모델의 CPU FP32 원래 선택을 보존한 GPU AMP 선택과 대조하며, 전체 결과는 64개의 장면별 파일이 모두 검증된 후 `spatex-mirror-cues/complete.json`에 기록한다.

12월 7일 검증의 DiariZen 중간 배열·중단된 시도, Dixtral 입력 캡처, DiCoW 디코더 중간 출력, Nemotron 파일 목록은 원래 호스트에 보관했다. 해당 파일 5,359개(4,410,910,569바이트)의 경로·크기·SHA-256은 [로컬 중간 산출물 원장](audit/resolution-20261207/local-intermediates.tsv)에 있다. 원래 파일이 있는 호스트에서 `python3 -IB audit/resolution-20261207/local_intermediates.py`로 무결성을 검증한다. 배포 가중치와 갱신 중인 optimizer는 모델별 체크포인트 기록에서 별도로 추적한다.

12월 8일 스냅샷에는 위 중간 출력과 과거 실행의 심볼릭 링크도 포함한다. 절대 경로 링크는 원래 호스트의 디렉터리를 가리키며, 다른 설치에서는 manifest의 해시로 대응 파일을 확인한다. Dixtral·DiCoW·Nemotron 진단의 AMI 클립, 음향 특징, 전사 및 구간은 AMI Consortium의 AMI Meeting Corpus에서, NOTSOFAR-1 자료는 Microsoft의 Recorded Meeting Dataset에서 채널 선택·절취·특징 추출·추론으로 생성했다. 두 원자료 모두 CC BY 4.0이다. [AMI 제공자 및 이용 조건](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) · [Microsoft 데이터 카드](https://huggingface.co/datasets/microsoft/NOTSOFAR) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

DiariZen의 AISHELL-4 중간 배열·활동 구간은 Beijing Shell Shell Technology의 AISHELL-4를 디코딩·재표본화한 뒤 추론한 것이다. 해당 데이터 및 이를 가공한 자료에는 CC BY-SA 4.0을 적용한다. [AISHELL-4 원자료](https://openslr.org/111/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
