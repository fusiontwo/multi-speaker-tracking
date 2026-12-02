# RESEARCH BASELINE STATUS (2026-12-02)

8개 모델의 상태를 세 가지로 **따로** 관리합니다. 세 상태를 하나의 성공률로 합치지 않습니다.

- **STRICT OFFICIAL REPRODUCTION:** 기존 공식 재현 기준(공식 코드·가중치·데이터·평가기, A/B 두 설치, 공차 0.10, 독립 재감사, freeze, acceptance)을 모두 충족한 BASELINE READY입니다. 기준은 바꾸지 않았습니다.
- **VERIFIED OFFICIAL IMPLEMENTATION:** 공식 코드와 공개 가중치가 실제로 실행됐고, 그 결과를 독립 검증한 경우입니다. 이것이 Track B이며, Strict 집계에는 넣지 않습니다.
- **RESEARCH BENCHMARK READY:** 연구에 쓸 실행 경로의 입력·출력·평가 타당성을 확인한 경우입니다. 공식 실행에 성공했다는 것만으로는 부여하지 않습니다.

근거는 `PROTOCOL.md`(모든 사전 등록과 결과), `research_baseline/BASELINE_CARDS.md`, `research_baseline/OPEN_MODELS.md`, `evidence/inputs/research-benchmark-facts-20261130.json`(사실 하나마다 출처 file:line), 각 `audit/*/VERDICT.json`에 있습니다.

## 요약

| 모델 | STRICT | VERIFIED | RESEARCH READY | 연구용 범위 (한 줄) |
|---|---|---|---|---|
| pyannote Community-1 | **READY** (6 PASS) | 예 (Strict 경로) | **예** | 단일 채널 16 kHz 화자 분리, offline |
| DiariZen s80-md / v2 | **READY** (10 PASS) | 예 (Strict 경로) | **예** | 단일 채널 16 kHz 화자 분리, offline, GPU 16 GB 단독 |
| Dixtral (Dixtral_QA) | **READY** (3 PASS) | 예 (Strict 경로) | **예 (제한)** | oracle diarization을 받는 화자별 ASR, LibriSpeechMix 최대 3명 |
| DiCoW v3.3 | **READY** (8 PASS) | 예 (Strict 경로) | **예** | 화자별 ASR. 입력은 oracle 구간 또는 DiariZen 구간 |
| Nemotron-3-Diarization | BLOCKED (하드웨어) | **예** (Track B, max_batch_dur=3000) | **예** | streaming 화자 분리, 지연 4종, 최대 8명, cu13 |
| LS-EEND (AMI) | MISMATCH (자료) | **예** (Track B, 결과 MISMATCH) | **예 (제한)** | 8 kHz 화자 분리, 최대 4명, 논문 수치와 불일치를 함께 공개 |
| SPATEX (variable-array) | BLOCKED (자료) | **예** (Track B, 생성기 장면) | **시뮬레이션·실측 RIR 합성 장면만**. 실제 녹음은 **아니오** | 공식 생성기 장면 + MIRD 실측 RIR 선형 배열 장면, oracle 방향, offline |
| PhaseCoder 6M encoder | BLOCKED (자료) | **예** (Track B, 35-frame 입력, 범위 정정) | **예 (단일 화자, 연구용 조건)** | 33 프레임 입력 + 고정 causal gain, 단일 화자 방위각 |

PhaseCoder의 1.5M checkpoint와 Gemma 기반 전체 Audio LLM은 **BLOCKED**입니다. 공개된 encoder만 검증했습니다.

**2026-12-02 지시의 세 상태 — 10시간 지시와 MASTER DIRECTIVE(18:49–21:47) 반영** (상세: `FINAL_BASELINE_REPRODUCTION_REPORT.md` 첫 절, 구성요소별 표
`research_baseline/paper_faithful/FINAL_MODEL_TABLE_20261202.csv`). 위 표의 STRICT 열은 바뀌지 않았습니다. "우리 가중치" 행은 저자 모델이 아닙니다.

| 모델 / 구성요소 | IMPLEMENTATION | PAPER-FAITHFUL | STRICT | 10시간 지시에서 |
|---|---|---|---|---|
| Community-1, DiariZen, Dixtral, DiCoW | COMPLETE | 예 | READY | 변경·재실행 없음 |
| Nemotron-3-Diarization | COMPLETE | 예 | READY 아님 | 16 GB 패치 = 수정 없는 기본 경로 12/12 비트 동일; DER+SCA 동시 통과 A 14 / B 15 / 둘 다 12 (24조건 중); Strict 라운드 안 함 |
| LS-EEND (AMI) | COMPLETE | 예 (+0.233 / +0.481 DER) | MISMATCH | 가설 13개·진단 2개, 공식 근거 있는 오류 없음 |
| SPATEX variable-array | COMPLETE | 예; 별도 PF 허용오차로 30/31셀, 7/8조건 (사후, 2개 판단 의존) | READY 아님 | dITD = 실행 수치의 lag 뒤집힘, 바꾼 것 없음 |
| SPATEX fixed-4 (저자 97.pt) | BLOCKED (미공개) | — | — | — |
| SPATEX fixed-4 독립 재학습 (우리 가중치) | ARCHITECTURE IMPLEMENTED (학습 경로 = 공식, 비트 동일); TRAINING VALIDATED 아님 | 아니오 (학습량 0.60 %) | 해당 없음 | 750 step 평가 SI-SNRi −2.22; 작은 학습셋 Gate 3 미통과 (1,896 step, 방향 전환 3/16, 공개 85.pt 15/16); 전체 학습 약 226 GPU-h |
| PhaseCoder 6M | COMPONENT COMPLETE | RAW 예 | BLOCKED | 변경 없음 (LLM의 고정 encoder) |
| PhaseCoder 1.5M (저자) | BLOCKED (미공개) | — | — | — |
| PhaseCoder 1.5M 독립 재학습 (우리 가중치) | ARCHITECTURE IMPLEMENTED; TRAINING VALIDATED 아님 | 아니오 | 해당 없음 | v1 103k step 무작위 수준; Gate 1·2 통과, 고정 배열 하나는 학습되지만 무작위 배열은 모든 조건에서 실패 (repeat/tile 배치는 원인 아님); Gate 3e·curriculum 대기 (디스크) |
| PhaseCoder LLM (Gemma, 공식) | ARCHITECTURE IMPLEMENTED (무작위 작은 Gemma3n, 가중치 없음); 가중치 BLOCKED (licence 403) | — | — | 논문 연결 방식 확정, licence 받는 날 쓸 명령 준비; 우회 안 함 |
| PhaseCoder 대체 LLM (Granite Speech 2B, 우리 가중치) | 학습한 참고 실험, IMPLEMENTATION COMPLETE 아님 | 아니오 (대체 LLM, 축소 학습) | 해당 없음 | 합성 T1 방위각 19.5° (논문 4.75°); 대조 실험에서 T1만 공간 정보 사용, T2·T4는 사용 안 함; RSL WER은 pseudo-reference |

## 1. pyannote Community-1
- **구성요소:**
  - checkpoint: `pyannote/speaker-diarization-community-1` @3533c8cf
  - 코드: pyannote-audio a1ed3bb (4.0.0), 수정 없음
  - 환경: `community` / `community-independent`
- **실행:** `python3 tools/reproduce.py community` → `recipes/community_benchmark.py <corpus> <out> --device cuda`
- **입출력:** mono 16 kHz, 녹음당 한 채널 → RTTM. 채점은 DER(collar 0, overlap 포함). oracle 정보는 쓰지 않습니다. 화자 수는 clustering이 추정합니다. offline이라 녹음 전체를 봅니다.
- **논문 / 실측 (A = B):**

  | 데이터 | 논문 | 실측 |
  |---|---:|---:|
  | AMI SDM | 19.9 | 19.909 |
  | AMI IHM | 17.0 | 17.049 |
  | AISHELL-4 | 11.7 | 11.691 |
  | AliMeeting ch1 | 20.3 | 20.321 |
  | VoxConverse | 11.2 | 11.143 |
  | AVA-AVD | 44.6 | 44.611 |

- **비용:** GPU RTF 약 0.055 (AMI SDM). GPU 메모리는 board 기준 약 3.2 GB.
- **제한사항:**
  - AISHELL-4, AliMeeting, AVA의 입력 정의는 사후 등록입니다.
  - RAMC는 철회했고, MSDWild는 MISMATCH입니다.
  - Ego4D 추가 조건은 licence key를 받은 뒤 후순위로 진행합니다.

## 2. DiariZen (s80-md, v2)
- **구성요소:**
  - checkpoint: s80-md @6285693d, v2 @027b3e22
  - 코드: DiariZen 844f5555, 수정 없음
  - 환경: `diarizen-gpu` / `-independent` (torch 2.8; release pin은 2.1.1)
- **실행:** `recipes/ami.py <model> <corpus> <out> --resume` (batch 32, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, GPU lease 두 개)
- **입출력:** mono 16 kHz channel 0 → RTTM. offline이며 16 s window 단위입니다. window당 겹치는 화자는 s80-md 최대 2명, v2 최대 4명입니다.
- **논문 / 실측:** 10 PASS. AMI 14.0 / 13.987 (s80-md), 13.9 / 13.921 (v2) 등이며, 전체 수치는 카드에 있습니다.
- **비용:** RTF 0.021–0.026. GPU 메모리 약 13.7–14.1 GB라 16 GB GPU를 단독으로 써야 합니다.
- **제한사항:**
  - torch 2.8을 씁니다.
  - NOTSOFAR reference는 사후 등록입니다.
  - NSF, MSDWild, VoxConverse 채점에는 우리 확장을 씁니다.

## 3. Dixtral (Dixtral_QA)
- **구성요소:**
  - checkpoint: `BUT-FIT/Dixtral_QA` @83d1ee56
  - 코드: Dixtral 5f5a57f, 수정 없음
  - 환경: pinned runtime (torch 2.10)
- **실행:** `python3 -u tools/run_dixtral_asr.py --pinned-runtime lsmix-1 lsmix-2 lsmix-3`
- **입출력:** mono 16 kHz와 **oracle diarization** → 화자별 transcript(SegLST, timestamp 없음). 채점은 cpWER. offline, greedy decoding입니다.
- **논문 / 실측:** LibriSpeechMix 1·2·3명 = 2.2 / 2.154, 3.1 / 3.103, 5.6 / 5.604
- **비용:** RTF 0.047–0.082. GPU 메모리 10 GB 이상(측정 하한값).
- **제한사항:**
  - oracle diarization이 반드시 필요합니다.
  - 검증 범위는 화자 3명까지입니다.
  - 8-process torchrun 대신 단일 process로 실행합니다.
  - B 환경은 A에 hard link돼 있습니다.
  - NOTSOFAR-1과 AMI는 MISMATCH입니다.

## 4. DiCoW v3.3
- **구성요소:**
  - checkpoint: `BUT-FIT/DiCoW_v3_3` @c34b64d9
  - 코드: TS-ASR-Whisper 4f100c0, pristine tree a/b
  - 환경: `dicow-official-torch270` / `-b`
- **실행:**
  - `python3 -u tools/dicow_official_full.py dicow-<split>-<oracle-ctc-native|diar-direct-ctc-native> --installation a`
  - DiariZen 구간 조건은 먼저 `tools/dicow_official_diar.py`를 돌립니다.
- **입출력:** mono 16 kHz, 30 s window와 diarization mask → 화자별 timestamp transcript. 채점은 tcpWER(collar 5 s). offline이며 beam 5입니다.
- **oracle 사용:** oracle 조건은 정답 구간을 쓰고, DiariZen 조건은 쓰지 않습니다.
- **논문 / 실측 (oracle / DiariZen):**

  | 데이터 | oracle (논문 / 실측) | DiariZen (논문 / 실측) |
  |---|---|---|
  | AMI SDM | 14.5 / 14.430 | 18.6 / 18.581 |
  | AMI IHM-mix | 11.0 / 10.983 | 15.2 / 15.256 |
  | LSMix-1 | 1.7 / 1.696 | 1.8 / 1.773 |
  | LSMix-2 | 2.1 / 2.144 | 3.1 / 3.089 |

- **비용:** RTF 0.108–0.151. GPU 메모리는 board 기준 13.4–15.4 GB입니다.
- **제한사항:**
  - AMI SDM DiariZen의 PASS는 18.6 기준입니다. checkpoint 카드의 18.7 기준이면 공차 밖입니다.
  - 8-process 대신 단일 process로 실행합니다.
  - roster 사전 조건이 있습니다.
  - DiariZen driver는 `expandable_segments`가 필요합니다.
- **승인 범위 밖 추가 조건 (진행 중):**
  - Libri2Mix clean: 3.758 / 3.452 (oracle / DiariZen)
  - Libri2Mix both: 9.693 / 9.674 (oracle / DiariZen)
  - LSMix-3, Libri3Mix: GPU에서 진행 중
  - 결과표 재생성은 마지막에 한 번만 합니다.

## 5. Nemotron-3-Diarization
- **구성요소:**
  - checkpoint: `nvidia/Nemotron-3-Diarization` @52a43267 (`.nemo` 867c53f5…)
  - 코드: NeMo 9b3fd80, 수정 없음
  - 연구 기본 환경: **cu13**. 공식 README가 "recommended / supported stack"으로 명시했고, 점수는 선택 근거로 쓰지 않았습니다.
  - 반복성 확인용: cu12
- **실행:**
  - `python3 -u tools/run_nemo_latencies.py <sdm|ali-far|...> --latencies <30.4|1.04|0.64|0.32> --stack cu13`
  - B 환경은 `--stack cu12`를 직접 실행합니다. `reproduce.py`는 A가 공차 밖이면 B를 건너뛰므로 쓰지 않습니다.
- **공식 설정과 다른 점:**
  - `max_batch_dur=3000`을 씁니다(카드 기본값 36000). feature 추출 호출을 나누는 설정일 뿐입니다. B 환경에서는 AMI와 AliMeeting 전체 배치의 feature가 비트 단위로 같았고, A 환경에서는 4개 회의 부분집합만 확인했습니다.
  - `chunk_left_context=0`, `ignore_overlap=false`는 기본값과 같습니다.
  - `model_path`와 출력 전용 인자는 결과에 영향이 없습니다.
- **입출력:** mono 16 kHz → [T, 8] 화자 확률(10 ms) + RTTM. **최대 8명**이고 oracle 정보는 쓰지 않습니다.
- **streaming:** 지연별로 미래 음성을 보는 구간(chunk에서 가장 오래된 / 최신 / 평균 프레임 기준)과 단일 스트림 연산 지연은 다음과 같습니다.

  | 지연 | 미래 음성 구간 | step당 연산 (중앙값) | RTF |
  |---|---|---|---|
  | 30.4 s | 30.4 / 3.2 / 16.8 s | 10.6 ms | 0.0031 |
  | 1.04 s | 1.04 / 0.32 / 0.68 s | 9.5 ms | 0.019 |
  | 0.64 s | 0.64 / 0.16 / 0.40 s | 9.3 ms | 0.025 |
  | 0.32 s | 0.32 / 0.08 / 0.20 s | 9.1 ms | 0.040 |

  - 녹음 전체를 미리 보지 않습니다. feature는 프레임마다 그 위치에서만 계산됩니다.
  - GPU 메모리는 단일 스트림에서 1.5 GiB, 16개 회의 batch에서 5.6 GiB입니다.
- **논문 / 실측 (DER %, A cu13 / B cu12):**

  | 조건 | 논문 | A | B | 판정 |
  |---|---:|---:|---:|---|
  | AMI SDM 30.4 s | 11.14 | 11.110 | 11.128 | 공차 안 |
  | AMI SDM 1.04 s | 12.80 | 12.816 | 12.697 | MISMATCH (B) |
  | AMI SDM 0.64 s | 13.06 | 13.176 | 13.080 | MISMATCH (A) |
  | AMI SDM 0.32 s | 12.95 | 13.392 | 13.089 | MISMATCH (A·B) |
  | AliMeeting Far 30.4 s | 10.47 | 10.473 | 10.485 | 공차 안 |
  | AliMeeting Far 1.04 s | 10.80 | 10.821 | 10.838 | 공차 안 |
  | AliMeeting Far 0.64 s | 11.03 | 11.020 | 11.039 | MISMATCH (B, 화자 수) |
  | AliMeeting Far 0.32 s | 11.60 | 11.639 | 11.628 | 공차 안 |

- **독립 검증:** VERIFIED. 16개 실행 전부 다시 채점했고, 코드·인자·데이터를 확인했으며, 실행은 조건마다 한 번뿐이었습니다.
- **제한사항:**
  - 저지연 AMI SDM 성능이 논문보다 나쁩니다.
  - CUDA 스택이 다르면 결과가 비트 단위로 같지 않습니다. corpus 기준 최대 0.30, 회의 기준 최대 15.3포인트 차이가 납니다. 크게 벌어지는 것은 저지연 AMI SDM의 3–4개 회의입니다.
  - A와 B는 hard link로 파일 28,816개를 공유합니다.
  - AliMeeting Far는 channel 0을 씁니다. 공식 근거는 없으며 관례입니다. 카드 수치와는 0.04 이내로 맞습니다.
- **2026-12-02 paper-faithful 트랙 (IMPLEMENTATION COMPLETE, PAPER-FAITHFUL, Strict는 READY 아님):**
  - 무료 카드 조건 24개(AMI SDM/MHM, AliMeeting Far/Near, NOTSOFAR-1 SC/MHM × 4개 지연)를 두 stack 모두 채점했습니다.
    NOTSOFAR-1 MHM은 카드 명령 그대로 새로 실행했습니다(30.4 s 6.757 / 6.749, 논문 6.77).
  - 16 GB용 tensor-lifetime patch(`tools/nemotron_lean_frontend.py`)로 카드 기본 batching이 13.84–13.89 GiB에 들어갑니다.
    feature 10/10, end-to-end 31/31이 기존 3000 실행과 비트 단위로 같아, 3000 경로 결과가 카드 batching 결과와 같음을 증명했습니다.
  - DER은 19/24 조건이 두 stack 모두 0.10 이내, 화자 수 정확도는 15/24가 카드와 같습니다.
  - 상세: `FINAL_BASELINE_REPRODUCTION_REPORT.md`, `evidence/inputs/nemotron-paperfaithful-20261202.json`.
- **Strict 해결 조건:** 카드 기본 명령은 AMI에 약 21.4 GiB(장치 기준 22.5 GiB까지)가 필요합니다. **24 GB 이상 GPU**에서는 실행될 것으로 보지만 테스트하지 않았습니다. 지금 16 GB GPU로는 화면 없이 부팅해도 불가능하고, unified-memory 경로도 BLOCKED입니다. 다른 장비는 사용자 승인이 있어야 씁니다.
- **24 GB 이상 GPU를 확보했을 때 실행 절차 (Strict 시도용):**
  1. **환경:**
     - NeMo(NVIDIA-NeMo/Speech) @9b3fd8024303b2605990f4d07b86a43c204e32bb에서 `uv sync --extra all --extra cu13`을 실행합니다. 이것이 공식 권장 스택입니다(Python 3.13, PyTorch 2.12, CUDA 13.2).
     - 반복성 확인용 B 환경은 `--extra cu12`로 만듭니다.
     - 버전 고정 파일은 `locks/environments/nemotron-official-cu13.txt`, `-cu12.txt`입니다.
  2. **checkpoint:** `nvidia/Nemotron-3-Diarization` @52a432672732425e4c19765b9fec9b5810e6f4ba의 `Nemotron-3-Diarization.nemo`입니다. sha256은 `locks/hub.json`의 nemotron 항목(867c53f5…)과 같아야 합니다.
  3. **데이터:**
     - AMI test SDM(Array1-01) 16개 회의와 forced-alignment reference(`.artifacts/src/forced/AMI/test/*.rttm`).
     - AliMeeting Test far channel 0, 20개 회의.
     - manifest는 `.artifacts/outputs/nemo-official-cu13-<channel>-<latency>/audio.jsonl`을 경로만 바꿔 씁니다.
  4. **명령:** 저장된 `command.json`에서 `max_batch_dur=3000`만 뺀 명령입니다. 그러면 카드 기본값 36000이 적용됩니다.
     ```
     <env>/bin/python <NeMo>/examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py \
       model_path=<Nemotron-3-Diarization.nemo> dataset_manifest=<audio.jsonl> batch_size=32 collar=0 \
       ignore_overlap=false precision=bf16 compile_encoder=false chunk_left_context=0 spkcache_len=264 \
       chunk_len=<C> chunk_right_context=<R> fifo_len=<F> spkcache_update_period=<U> \
       out_rttm_dir=<out>/rttm out_preds_tensors=<out>/predictions.pt
     ```
     지연별 C/R/F/U 값은 다음과 같습니다.

     | 지연 | C | R | F | U |
     |---|---:|---:|---:|---:|
     | 30.4 s | 340 | 40 | 40 | 300 |
     | 1.04 s | 9 | 4 | 264 | 222 |
     | 0.64 s | 6 | 2 | 264 | 222 |
     | 0.32 s | 3 | 1 | 264 | 222 |

  5. **채점:** `python recipes/nemo_score.py <out>`(공식 NeMo scorer, collar 0, overlap 포함, 녹음 전체를 UEM으로)로 `score.json`을 만듭니다. 이후 Strict 판정(A·B 두 설치, 공차 0.10, 독립 재감사)은 기존 절차를 따릅니다.
  6. **필요 메모리:**

     | 조건 | 측정 최대 |
     |---|---:|
     | AMI SDM | 21.44 GiB |
     | AliMeeting Far | 21.06 GiB |
     | NOTSOFAR SC | 9.07 GiB (지금 GPU에서도 실행됨) |

     `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`를 함께 쓰기를 권합니다.

## 6. LS-EEND (AMI checkpoint)
- **구성요소:**
  - checkpoint: `ami.ckpt` 5b1df8f0…
  - 코드: FS-EEND adcdde13 + key rename. 수정 없는 abb1e53과 비트 단위로 같습니다.
  - 환경: `lseend`, 그리고 복사 설치한 독립 환경 `lseend-copyinstall-20261130`(inode 공유 0)
- **실행:** `recipes/lseend_official_test_step.py --split test|dev --full` (CPU). 출력은 h5 = sigmoid(logits)이고 threshold 0.5, median filter 없음, collar 없음, `metrics.py`(10 ms)로 채점합니다.
- **입출력:**
  - 입력: 8 kHz mono. 16→8 kHz 변환은 우리가 정한 ffmpeg soxr이고 공식 근거가 없습니다.
  - 출력: 100 ms 단위 [T, 4] logits.
  - 최대 4명입니다(release 설정). 논문 Table II 규칙은 5명이라 충돌합니다.
  - oracle 정보는 쓰지 않습니다.
- **streaming:**
  - 채점 경로는 회의 전체를 한 번에 decode합니다(최대 10,000 s).
  - release의 streaming decoder도 결정이 거의 같습니다(DER 차이 0.002 이내).
  - 미래 음성은 약 0.9 s(합성곱) + 70 ms(context)를 봅니다.
  - release streaming 스크립트의 RTTM은 여분 열과 median 11을 쓰므로, 연구용으로 쓸 때는 화자 4열만 남겨야 합니다.
- **논문 / 실측:**
  - AMI eval / dev = 20.76 / 21.213, 20.97 / 21.568 (MISMATCH, 10 ms).
  - 100 ms 값 20.736 / 21.051은 참고로만 함께 적고, 둘 중 하나를 고르지 않습니다.
- **독립 검증:**
  - Track B VERIFIED.
  - 복사 설치 환경으로 대표 회의 IS1009a의 logits와 h5가 기존 A·B와 바이트 단위로 같았습니다. 회의 하나만 확인한 것이고, 전체 분할을 독립 재현한 것은 아닙니다.
- **비용:** CPU RTF 약 0.025, host 메모리 약 5.2 GB. 49.5분 회의를 한 번에 처리합니다.
- **Strict 해결 조건:**
  - 저자 답변이 필요합니다(8 kHz 변환 명령, max_speakers, 10 ms와 100 ms 중 어느 채점인지).
  - CALLHOME과 DIHARD는 유료(LDC)라 제외합니다.
- **2026-12-02 paper-faithful 트랙 (IMPLEMENTATION COMPLETE, PAPER-FAITHFUL, Strict는 MISMATCH 그대로):**
  - 16→8 kHz를 공식 계보(Hitachi `make_mixture.py:39`, Kaldi와 같은 SoX `rate`)의 `sox -R ... rate 8000`으로 바꾸고,
    max_speakers는 논문 규칙대로 5로 정했습니다(01:59 등록). `metrics.py` 10 ms 평가기는 그대로입니다.
  - eval / dev DER **20.993 / 21.451**(논문 20.76 / 20.97, +0.233 / +0.481), MS/FA/SC eval 11.48/3.81/5.69, dev 9.70/4.98/6.77.
    공식 config(S=4) 21.130 / 21.287, S=8 20.562 / 21.984. A = B 바이트 단위 일치.
  - 상세: `FINAL_BASELINE_REPRODUCTION_REPORT.md`, `evidence/inputs/lseend-paperfaithful-20261202.json`.

## 7. SPATEX (variable-array, epoch 85)
- **구성요소:**
  - checkpoint: `spatex_variable.pt` = `85.pt` (99d87335…)
  - 코드: Wenanzhi/SPATEX 9d0cd2d5, 수정 없음
  - 환경: `spatex` (CPU pin), `spatex-gpu` (torch 2.8; pin과 다름)
- **실행:** 공식 트리에서 `python -m pact.infer --mixture <wav> --geometry <json> --azimuth <deg>`. `pact.inference.extract`와 출력이 같습니다.
- **입출력:**
  - 입력: 8 kHz 전용, 마이크 2–8개. 채널 순서는 좌표 순서와 같아야 합니다. 좌표 단위는 m입니다.
  - 방향: **oracle 방위각 1개 고정**(+y에서 +x 방향, 정수 도). elevation 입력은 없습니다.
  - 출력: 모든 입력 채널에서의 목표 화자 잔향 신호(입력 크기 그대로). NaN과 Inf는 없습니다.
- **처리 방식과 메모리:**
  - offline 전용이며 미래 음성 전체를 봅니다.
  - 메모리가 마이크 수 × 길이²에 비례합니다. 16 GB GPU에서 한 번에 8마이크는 약 6초, 4마이크는 약 10초까지 됩니다.
  - 이동 화자는 지원하지 않습니다. 한 번 호출에 목표 1명입니다.
- **논문 / 실측 (Track B, 공식 생성기 장면 500개 × 3, reference SI-SNRi):** fixed-4 / matched / unmatched = 12.9 / 13.205, 14.23 / 14.404, 13.82 / 13.460. 원 논문의 평가셋은 아닙니다.
- **비용:** 6초 입력을 2 / 4 / 6 / 8마이크로 처리하면 GPU에서 0.23 / 0.46 / 0.71 / 0.94 s(RTF 0.04–0.16), 최대 할당 2.1–6.8 GB입니다.
- **실제 녹음:**

  | 배열 | 결과 |
  |---|---|
  | LOCATA NAO (머리형 3-D) | 6건 중 3건만 추출 |
  | LOCATA DICIT (선형, 4 cm 간격 5마이크, 사전 등록 기준) | 8건 중 4건 통과(기준 80 %) → **FAIL** |

  - 실패 유형: 목표 제거, 16–18° 떨어진 옆 화자 선택, 좌표계 회전에 따라 최대 25 dB 차이.
  - 실제 녹음에는 마이크별 정답 신호가 없어서, 분리 품질은 측정하지 않았습니다.
- **실측 RIR 합성 장면 (MIRD, 사전 등록 기준 PASS):**
  - MIRD 8마이크 8 cm 선형 배열의 실측 RIR(RT60 0.16 / 0.36 / 0.61 s, 거리 1 / 2 m)로 장면 240개를 만들었습니다. 목표 1명, 간섭 2명, SIR −5~5 dB, 잡음 없음, 2 s입니다.
  - 평균 reference SI-SNRi는 **15.41 dB**(기준 ≥ 10), 엉뚱한 화자를 고른 비율은 **3.3 %**(기준 ≤ 10 %)입니다.
  - RT60 × 거리별 결과는 14.7–16.7 dB, 엉뚱한 화자 0–7.5 %입니다.
  - 가장 가까운 간섭원과의 각도 차이별 결과:

    | 각도 차이 | SI-SNRi | 엉뚱한 화자 |
    |---|---:|---:|
    | 15° | 10.8 dB | 12.5 % |
    | 30° | 16.9 dB | 0 % |
    | 45° | 16.0 dB | 0 % |
    | 60° 이상 | 17.7 dB | 0 % |

  - 방향별로는 정면(broadside)이 16.7 dB / 0 %, 측면(endfire)이 13.5 dB / 8.2 %입니다. 실패 8건은 모두 측면 목표 옆 15°에 간섭원이 있는 경우입니다.
  - 다른 마이크 간격(3 cm, 4-4-4-8)은 시험하지 않았습니다.
  - 이것은 실측 RIR을 합성곱한 장면이고, 실제 다중화자 녹음이 아닙니다.
- **판정:**
  - 연구용으로 쓸 수 있는 범위는 공식 생성기 계열 장면과, MIRD 같은 실측 RIR 선형 배열(8 cm) 합성 장면입니다. 조건은 oracle 방향, 정지 화자, 잡음 없음, 2 s, offline입니다.
  - 15° 이내로 붙은 측면 화자는 약점입니다.
  - 실제 다채널 **녹음**에는 **승인하지 않습니다**. LOCATA NAO와 DICIT의 실패 결과를 보존합니다.
- **Strict 해결 조건:** 저자 테스트셋이나 scene manifest가 필요합니다.
- **2026-12-02 저자 공개 테스트셋 평가 (IMPLEMENTATION COMPLETE, PAPER-FAITHFUL, Strict는 READY 아님):**
  - 저자가 공개한 7개 평가셋(`Heiheihaha17/SPATEX-testsets` @e644e84, 3,500장면)을 공식 checkpoint와 공식 평가기로 A·B 두
    설치에서 모두 돌렸습니다(A = B 바이트 단위 일치). 논문 셀 31개 중 공차가 등록된 19개 값은 모두 0.10 안입니다.
  - 예: 4ch fixed 12.898(논문 12.9), 2–8 matched 14.231(14.23), 9–10 unmatched 15.970(15.98). dITD는 +0.27–0.46으로 GCC-PHAT
    정수 lag 동점 때문입니다(저자 장면별 export와 대조).
  - Strict는 공차 미등록 지표(dIPD, dITD, dILD, PESQ, Pres@5)와 2026-12-01 결정 때문에 READY가 아니며, master는 바꾸지 않았습니다.
  - fixed-array 모델 재학습은 16 GB GPU에서 micro-batch 1도 OOM이라 HARDWARE-BLOCKED입니다.
  - 상세: `FINAL_BASELINE_REPRODUCTION_REPORT.md`, `evidence/inputs/spatex-official-20261202.json`.

## 8. PhaseCoder (6M spatial encoder)
- **구성요소:**
  - `checkpoints/v1`에 `_METADATA`를 다시 만들어 넣은 복사본
  - 코드: google-deepmind/phasecoder 7db2e47c, 수정 없는 export
  - 환경: `phasecoder` (JAX, CPU)
- **Track B (VERIFIED):** 공식 encoder를 등록한 그대로 실행했다는 것까지만 검증했습니다.
  - 입력은 colab 수식대로 4352 샘플 = **35 STFT 프레임**이었습니다. 논문과 `model_hparams.py`는 33 프레임입니다.
  - 그래서 33 프레임 구현의 검증으로는 쓰지 않습니다.
  - colab 격자로는 155.4°, 사후 결정한 부호 격자로는 12.0° / 59.6 %였습니다.
- **연구용 조건 (RESEARCH READY, 단일 화자):**
  - 입력: 250 ms = 4000 샘플(33 프레임), 16 kHz, 마이크 좌표는 m 단위이고 채널 순서와 같아야 합니다.
  - decoding: 공식 38-way argmax(class 37 = 음원 없음)를 부호 격자(−180 + 10j)에 대응시킵니다.
  - 고정한 **causal 공통 gain**:
    - 과거 2초 최대 프레임 음량과, 과거 10초 최소 프레임 음량 + 30 dB 중 큰 값을 음량으로 봅니다.
    - −22 dBFS에 맞추되 gain은 ±20 dB로 제한합니다.
    - 모든 마이크에 같은 gain을 줍니다.
  - 실행: `recipes/phasecoder_research_20261130.py` (`.artifacts/env/phasecoder/bin/python -I -B`, `JAX_PLATFORMS=cpu`). 설정값은 `.artifacts/outputs/phasecoder-research-20261130/frozen-design.json`에 있습니다.
- **holdout 결과 (LOCATA eval Task 3+5, 한 번만 사용):**

  | 지표 | 결과 | 기준 |
  |---|---:|---:|
  | recall | 90.8 % | ≥ 80 % |
  | precision | 98.7 % | ≥ 90 % |
  | 무음 구간 오검출 | 2.7 % | ≤ 10 % |
  | 방향을 낸 프레임 MAE | 7.4° | ≤ 12° |
  | 방향을 낸 프레임 Acc@10 | 80.9 % | ≥ 70 % |
  | 전체 음성 프레임 Acc@10 | 73.5 % | ≥ 60 % |
  | clipping | 0 | 0 |

  - 보정 없이 33 프레임만 쓰면 recall 40.0 %, 전체 Acc@10 35.3 %로 **미달**입니다. 원래 음량 결과와 보정 결과를 모두 보존합니다.
  - 새로 만든 합성 holdout에서도 통과했습니다.
  - 독립 리뷰 VERIFIED, Critical·Major 결함 없음.
- **데이터 분리 확인:**
  - gain 설정에는 합성 configuration 장면과 LOCATA dev만 썼습니다. 고정 시각은 23:21:25이고, holdout을 처음 읽은 것은 23:21:37입니다.
  - 이전에 결과를 본 eval Task 1/2(+20 / +30 dB 진단)는 holdout에서 제외했습니다.
  - **다만 eval Task 3의 5개 녹음은 11-26 진단 실행(`phase-locata-moving` 등, 원래 음량, gain 없음)에서 이미 처리된 적이 있습니다.**
  - 그래서 한 번도 쓰지 않은 **Task 5만** 따로 봐도 7개 기준을 모두 통과합니다: recall 95.9 %, precision 98.4 %, 오검출 3.7 %, MAE 7.4°, Acc@10 81.5 %, 전체 음성 프레임 Acc@10 78.1 %, clipping 0.
  - 이후 추가 검증(MIRD)에서도 고정 설정(`frozen-design.json`)은 바꾸지 않습니다.
- **두 실행 경로를 구분합니다:**
  - **Track B (VERIFIED):** 35 프레임 입력에 colab/부호 격자를 썼습니다. 공식 encoder를 등록한 그대로 실행했다는 검증일 뿐입니다.
  - **연구용 경로 (RESEARCH READY):** 33 프레임 입력, 고정 causal gain, 부호 격자를 씁니다. 연구에는 이 경로만 씁니다.
- **MIRD 특성 (승인에는 영향 없음, 설정 변경 없음):** 다른 방·선형 배열에서 앞뒤 대칭을 접어서 계산했습니다.
  - gain 없이: recall 86.4 %, MAE 10.4°, Acc@10 69.5 %.
  - gain 적용: recall 94.5 %, MAE 11.0°, Acc@10 67.3 %.
  - 다만 gain이 무음 뒤 음성이 시작되는 순간 clipping을 냅니다. 원래 음량에서 6,707 샘플(최대 1.93)이고, 1 m 음원에서 주로 생깁니다. 잡음 없는 입력에서 나타나는 제한사항입니다.
  - 프레임당 처리 지연은 13.6 ms(gain 0.1 ms)입니다.
- **gain의 부작용:**
  - clipping은 원래 음량에서 0이고, +10 / +20 dB 입력에서 12 샘플입니다.
  - 무음 구간 음량이 중앙값 −71.6에서 −52.0 dBFS로 올라가지만, 오검출은 2.7 %에 그칩니다.
  - 처리 지연은 250 ms 블록에 gain 계산 지연이 더해지지 않습니다(과거 프레임만 씀). 연산은 CPU에서 프레임당 약 29 ms입니다.
- **비용:** CPU, 프레임당 약 29 ms(RTF 약 0.11). 지연은 250 ms 블록 단위입니다.
- **제한사항:**
  - LOCATA에서는 gain이 거의 항상 상한 20 dB에 붙어 있어 사실상 +20 dB와 같습니다.
  - 입력 음량 범위가 좁습니다. 10 dB 더 크면 clipping, 10 dB 더 작으면 recall 72.9 %입니다.
  - 녹음 단위로는 10개 중 5개가 기준 하나 이상을 못 넘습니다.
  - SNR 10 dB에서는 기준을 못 넘습니다.
  - 실제 녹음 근거는 배열 1종, 방 1곳입니다.
  - 격자는 논문에서 추론한 것입니다.
  - 프레임마다 방향을 하나만 냅니다. 다중 화자에서는 "가장 가까운 화자"로만 쓸 수 있습니다.
- **Strict 해결 조건:** 평가 목록, speech-frame rule, 격자 확인, 1.5M checkpoint가 필요합니다. 전체 시스템은 Gemma LoRA와 spatial projector가 공개돼야 합니다.
- **2026-12-02 paper-faithful 트랙 (구성요소별):**
  - **6M encoder: COMPONENT COMPLETE.** 33 프레임 입력, 공개 녹음 전체(LOCATA Task 1/2/3, RSL2019 dev 25,920 / test 80), 01:59 등록
    규칙. RAW(논문 진폭)와 GAIN(연구용 causal gain, 설계 변경 없음)을 따로 보고합니다. A = B 비트 단위 일치.
  - RAW: RSL dev 4.61° / 97.99 %(논문 4.33 / 95.54), RSL test 10.26 / 83.38(11.63 / 82.31), LOCATA 3.82 / 92.59(7.44 / 86.96,
    단 방향을 낸 speech frame은 12.2 %뿐), Task 3 5.67°(9.85). GAIN: 4.61 / 98.05, 12.44 / 80.79, 5.87 / 87.04, 6.67°.
  - **1.5M encoder: INCOMPLETE** (checkpoint 없음, 학습 데이터 명세 부족, 학습 6–12 GPU 시간). **Gemma LLM: INCOMPLETE**
    (projector·LoRA 미공개, gated licence, 80 GB급 GPU 필요). 전체 시스템은 INCOMPLETE입니다.
  - 상세: `FINAL_BASELINE_REPRODUCTION_REPORT.md`, `evidence/inputs/phasecoder-paperfaithful-20261202.json`.

## 9. 다중화자 연구용 호환성 표

출처는 `evidence/inputs/research-benchmark-facts-20261130.json`(file:line), checkpoint 설정, 그리고 위 각 절입니다.

| 모델 | 태스크 | 최대 전체 화자 | 최대 동시 발화 | 채널 / 배열 | 화자 이동 | oracle 입력 | 처리 방식, 미래 음성 | 검증 데이터 | 사용자 측 추가 처리 |
|---|---|---|---|---|---|---|---|---|---|
| Community-1 | 화자 분리 | 제한 없음 (VBx clustering) | 10 s window당 화자 3명, 동시 2명 (powerset) | 단일 채널 | 무관 | 없음 | offline, 녹음 전체 | 실제 녹음 | 없음 |
| DiariZen | 화자 분리 | 제한 없음 (VBx; 1–20명 검증) | 16 s window당 s80-md 2명, v2 4명 | 단일 채널 | 무관 | 없음 | offline, 녹음 전체 | 실제 녹음 | 없음 (GPU 16 GB 단독) |
| Nemotron | streaming 화자 분리 | **8명 (출력 8트랙 고정)** | 8명 (multi-label) | 단일 채널 | 무관 | 없음 | streaming, 미래 0.08–30.4 s (지연별) | 실제 녹음 | max_batch_dur=3000 (feature 추출을 나누는 설정일 뿐) |
| LS-EEND (AMI) | 화자 분리 | **4명 (release 설정; 출력 4열)** | 4명 (multi-label) | 단일 채널, 8 kHz | 무관 | 없음 | frame-online 모델, 미래 약 0.97 s / 채점 경로는 녹음 전체 | 실제 녹음 | 16→8 kHz 변환 (우리 선택) |
| DiCoW | 화자별 ASR | 화자 분리 결과를 따름 (요청 1회에 목표 1명) | 2명 이상 완전 중첩에서 약함 (카드 명시) | 단일 채널 | 무관 | oracle 조건에서는 정답 구간, DiariZen 조건에서는 없음 | offline | 실제 녹음, LSMix | 없음 |
| Dixtral | 화자별 ASR / QA | 검증 범위 3명; 모델 한계 미공개 | 미공개 | 단일 채널 | 무관 | **항상 oracle diarization** | offline | LSMix (시뮬레이션) | 없음 |
| SPATEX | 목표 화자 추출 | 학습: 목표 1 + 간섭 2; 호출당 목표 1명 | 학습 3명 | 다채널 2–8, 임의 배열 입력은 가능하나 검증은 선형·평면 | **정지 화자만** (호출당 방향 고정) | **항상 oracle DOA** | offline, 입력 전체 | 시뮬레이션 (실제 녹음 FAIL) | 없음 |
| PhaseCoder 6M | 방위각 추정 | 프레임당 방향 1개 | 1개 (나머지 화자는 보고 안 됨) | 다채널, 임의 배열 (좌표 입력) | 이동 가능 (프레임 단위 독립) | 없음 (배열 좌표만) | 250 ms 블록, causal gain은 과거만 사용 | 실제 녹음 (LOCATA) + 합성 | **causal 공통 gain (연구용 조건)** |

**구조적 지원과 실제 검증을 따로 봅니다** (검증 화자 수는 reference를 직접 센 값입니다)

| 모델 | 구조적 최대 화자 | 실제 검증된 최대 화자 (데이터) | 다채널·공간 정보 사용 | 지연과 비용 |
|---|---|---|---|---|
| Community-1 | 제한 없음 | VoxConverse test: 232개 중 46개 녹음이 10명 이상, 최대 21명 (corpus DER PASS) / AVA-AVD 최대 16명 | 아니오 | offline, GPU RTF 0.055, 약 3.2 GB |
| DiariZen | 제한 없음 | VoxConverse 같음 (PASS), MSDWild 4명 | 아니오 | offline, RTF 0.02–0.03, 13.7–14.1 GB |
| Nemotron | 8명 | AMI 4명, AliMeeting 4명 (Track B) | 아니오 | streaming, 미래 0.08–30.4 s, step당 9–11 ms, RTF 0.003–0.04, 1.5 GiB (단일 스트림) |
| LS-EEND | 4명 (AMI checkpoint) | AMI 4명 | 아니오 | frame-online, 미래 약 0.97 s, CPU RTF 0.025, host 5.2 GB |
| DiCoW | 화자 분리 결과를 따름 | AMI 4명, LSMix 2–3명 | 아니오 | offline, RTF 0.11–0.15, 13.4–15.4 GB |
| Dixtral | 미공개 | LSMix 3명 | 아니오 | offline, RTF 0.05–0.08, 10 GB 이상 |
| SPATEX | 호출당 목표 1명 (학습 3명) | 3명 (시뮬레이션, 실측 RIR 합성) | **예** (2–8마이크, 좌표) | offline, GPU RTF 0.04–0.16, 2.1–6.8 GB, 호출당 6–10 s 한계 |
| PhaseCoder | 프레임당 방향 1개 | 단일 화자 (승인), 복수 화자는 특성만 | **예** (좌표 입력) | 250 ms 블록, CPU 프레임당 13–29 ms |

- 구조적 지원과 실제 검증은 다릅니다.
  - Community-1과 DiariZen의 VoxConverse 결과는 10명 이상 녹음이 섞인 corpus 전체 성능입니다. 화자 수 구간별 성능은 검증하지 않았습니다.
  - 나머지 모델은 10명 이상 환경에서 검증된 결과가 없습니다.

**10명 이상 다중화자 환경**
- **전체 화자 수 측면에서 적용할 수 있는 모델:** Community-1, DiariZen(clustering 기반), DiCoW(화자 분리 결과를 따름). 다만 Community-1과 DiariZen도 짧은 window 안에서는 동시 화자 2–4명이 한계입니다.
- **구조적으로 제한되는 모델:**
  - Nemotron은 최대 8명입니다.
  - LS-EEND AMI checkpoint는 4명입니다.
  - PhaseCoder는 프레임당 방향 1개만 냅니다.
  - SPATEX는 정답 방향(oracle DOA)이 필요하고, 학습 범위가 3명입니다.
  - Dixtral은 정답 diarization이 필요하고, 검증 범위가 3명입니다.
- **비교 원칙:** 지원하지 않는 화자 수로 줄이거나, 정답 정보(oracle 구간·DOA·화자 수)를 넣어서 정상 비교 결과로 처리하지 않습니다. oracle 입력이 필요한 모델(Dixtral, SPATEX, DiCoW oracle 조건)은 별도 표시합니다.
- **태스크별 공통 평가 조건 제안 (아직 확정·실행하지 않음; 쓰기 전에 PROTOCOL에 별도 등록):**
  - **화자 분리** (Community-1, DiariZen, Nemotron, LS-EEND):
    - 같은 단일 채널 입력을 씁니다. LS-EEND는 8 kHz로 변환한다는 점을 공개합니다.
    - DER(collar 0, overlap 포함, 녹음 전체), oracle 정보 없음.
    - 녹음당 화자 수(≤ 4, 5–8, ≥ 9~10)와 overlap 비율 구간별로 보고합니다.
    - 구조적 상한을 넘는 화자는 잘라내지 않습니다. 놓친 화자는 오류로 그대로 세고, "구조적 제한"으로 표시합니다.
  - **화자별 ASR** (DiCoW, Dixtral):
    - DiCoW는 공통 화자 분리 front-end(DiariZen)를 쓰는 system 조건을 주 결과로 합니다.
    - oracle 구간 결과는 상한으로만 따로 표시합니다.
    - Dixtral은 oracle diarization이 반드시 필요하므로, oracle 조건이라고 표시한 결과만 냅니다.
  - **목표 화자 추출** (SPATEX):
    - reference가 있는 시뮬레이션·실측 RIR 장면에서만 SI-SNRi와 공간 단서로 평가합니다.
    - oracle DOA 조건과, 추정 DOA(예: PhaseCoder)를 쓰는 cascade 조건을 따로 둡니다.
    - 호출당 마이크 8개, 6–10 s 이하입니다.
  - **위치 추정** (PhaseCoder):
    - 연구용 경로(33 프레임 + 고정 gain)를 씁니다.
    - 검출 지표와 MAE/Acc@10으로 평가합니다. 다중화자는 가장 가까운 화자 기준으로 채점하고, 두 번째 화자를 찾지 못하는 점을 명시합니다.
- **평가 프로토콜 분리:**
  - 우리 공통 데이터셋에 쓰는 평가 조건은 태스크별로 실행 전에 등록합니다.
  - 지표는 태스크마다 다릅니다: 화자 분리는 DER, 화자별 ASR은 tcpWER/cpWER, 목표 화자 추출은 SI-SNRi와 공간 단서, 위치 추정은 검출 지표와 MAE/Acc@10입니다.
  - 이 결과는 원 논문 재현 결과와 섞지 않습니다.

## 10. 미해결 문제와 필요한 조건

| 범위 | 필요한 것 |
|---|---|
| Nemotron Strict | VRAM 24 GB 이상 GPU(사용자 승인), 또는 compatibility patch 경로를 Strict에 인정할지 사용자 결정. 2026-12-02 10시간 지시: 패치 = 기본 경로 12/12 비트 동일이지만, 인정하려면 판정 코드 변경(READY 4 binding 무효)이 필요하고 그래도 8조건 중 최대 4개만 통과하므로 Strict 라운드를 열지 않음 |
| LS-EEND Strict | 저자 답변(8 kHz 변환, max_speakers, 채점 해상도). CALLHOME·DIHARD는 유료라 제외 |
| SPATEX Strict | 저자 테스트셋은 2026-12-02 확보·평가 완료. 공차 미등록 지표(dIPD/dITD/dILD/PESQ/Pres@5)에 대한 사용자 결정, 또는 범위 변경 |
| SPATEX fixed-array 모델 | 저자 97.pt 공개. 16 GB 메모리 문제는 해결(activation checkpointing overlay, 동등성 확인)했고 750 step 축소 재학습은 재현하지 못함(SI-SNRi −2.22); 논문 규모는 약 225 GPU-h 더 필요 |
| SPATEX 실제 녹음 | 실측 RIR 합성 장면(MIRD)은 통과했지만 실제 녹음 2종은 실패했습니다. 필요한 것: 학습 계열 배열로 평면 위 음원을 녹음하고 정답 신호가 있는 실제 녹음 데이터, 또는 저자 안내 |
| PhaseCoder Strict | 평가 목록, speech-frame rule, 격자 확인, 1.5M checkpoint. 전체 시스템은 Gemma LoRA와 projector, Gemma licence 수락(사용자). 1.5M 독립 재학습(103k step)은 위치를 배우지 못했고, 논문 일정(약 70만 step, 약 28 GPU-h)이 필요 |
| DiCoW 승인 범위 밖 | LSMix-3, Libri3Mix를 GPU에서 진행 중. 끝나면 결과표를 한 번 재생성하고 바뀐 행만 감사 |
| Community-1 Ego4D | licence key 설정 후 진행(후순위) |

- 4개 READY 모델은 변경하지 않았습니다. binding, frozen manifest, 판정 코드 hash가 그대로입니다.
- UNKNOWN 파일 15개는 삭제하지 않았습니다.

## 11. 고정 상태와 Git
- branch `baseline-community-ready`. 2026-12-01 기준점은 7a7a83c36(태그 `baseline-4ready-35pass-20261201`)이고, 2026-12-02 지시의 작업은 그 뒤 commit들에 추가만 했습니다(보호 파일 변경 0줄). 최신 상태는 `git log -1`로 확인할 수 있습니다.
- 4개 READY 모델의 binding, `BASELINES_FROZEN.json`, `audit/REAUDIT.json`, 판정 코드 5개는 변경하지 않았습니다.
- 이후 방침:
  - 새로운 구체적 근거(저자 답변, 새 공식 자산, 24 GB 이상 GPU)가 없으면 반복 재현은 하지 않습니다.
  - DiCoW 승인 범위 밖 추가 조건은 GPU가 비어 있을 때만 계속 돌립니다.
  - 공통 benchmark 실험은 위 §9의 제안을 태스크별로 PROTOCOL에 등록한 뒤 시작합니다.
