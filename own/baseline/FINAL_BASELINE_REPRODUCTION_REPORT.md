# FINAL BASELINE REPRODUCTION REPORT (2026-12-02)

지시: "FINAL AUTONOMOUS BASELINE REPRODUCTION DIRECTIVE" (2026-12-02). 기준점: commit 7a7a83c36, 태그
`baseline-4ready-35pass-20261201` (STRICT READY 4/8, Strict PASS 35/149).

세 상태를 모델마다 따로 판정합니다. 하나의 성공률로 합치지 않습니다.

- **A. STRICT OFFICIAL REPRODUCTION**: 기존 기준 그대로입니다(공식 코드·가중치·데이터·평가기, A/B 두 설치, 공차 0.10, 독립 재감사,
  freeze, acceptance). 이번 작업에서 판정 코드 5개, `master_evaluation.csv`, 승인 범위, freeze 파일은 **바꾸지 않았습니다**.
- **B. PAPER-FAITHFUL REPRODUCTION**: 공식 구조·checkpoint·평가 데이터를 우선 쓰고, 공식 자료가 빠진 부분은 가장 강한 기술 근거로
  복원한 뒤(실행 전 PROTOCOL.md 등록), 가능한 전체 분할을 실제로 추론·채점하고, 논문 차이와 공식 구현과 달라진 부분을 모두
  공개하며, 독립 재실행 또는 독립 검증을 갖춘 경우입니다. 논문과 수치가 다르다는 이유만으로 거부하지 않습니다.
- **C. IMPLEMENTATION COMPLETE**: 동작하는 모델, 학습된 checkpoint(또는 명확히 구분한 재학습 모델), 재현 가능한 환경, 실제 데이터셋
  평가, 비교 가능한 지표, 추론·채점 명령, 검증과 실패 분석, 재실행 문서를 모두 갖춘 경우입니다. 공개 구성요소 일부만 갖춘 경우는
  **COMPONENT COMPLETE**로 따로 적습니다.


## SPATEX — 저자 공개 평가셋 7개 (2026-12-02 신규, 공식 원본 데이터)

- **데이터:** 저자가 공개한 `Heiheihaha17/SPATEX-testsets` @ e644e8496c99 (CC BY 4.0). 3,500장면, WAV 10,500개, 8 kHz PCM16.
  - 7개 archive는 LFS sha256으로 검증했고, 압축을 푼 14,007개 파일의 sha256 목록을 남겼습니다
    (`.artifacts/data/spatex-official-testsets-e644e84/files.sha256`).
  - 이전 복원 장면(CE1)과 비교하면 PCM16 기준 ±1 LSB 안에서 일치합니다(`evidence/inputs/spatex-ce1-vs-released-20261202.json`).
    이번 평가는 복원 장면이 아니라 공개 원본 WAV로 했습니다.
- **모델·코드:** 공개된 variable-array epoch-85 checkpoint(`spatex_variable.pt`, 99d87335…)와 공식 트리 9d0cd2d5(수정 없음)를
  썼습니다. GPU 환경은 A `spatex-gpu`, B `spatex-gpu-b`(복사 설치)이고 둘 다 torch 2.8 / cu128입니다.
- **평가 명령:** README의 `run_testsets --paper_metrics`와 문서에 적힌 `eval_doa_preservation`(SRP-PHAT, offset 0, fixed-4는
  ±5/10/15°)을 그대로 썼습니다.
- **공식 명령과 다른 점 (모두 실행 전 등록, 점수와 무관한 근거):**
  1. **9·10마이크 세트:** README에 명령이 없습니다. 공식 run_testsets는 config의 `max_n_mics`=8을 넘겨 9·10채널을 앞 8채널로
     자르므로, loader 문서의 기본값(세트 meta.json의 max_n_mics = 9/10)을 썼습니다. config 사본에서 이 값 하나만 바꿨습니다.
     네트워크 구조는 마이크 수와 무관합니다. 이 선택은 독립 경로(모든 채널을 그대로 넣은 `pact.infer`)와 장면별로 일치했습니다.
  2. **오디오 디코딩:** torchaudio 2.8의 ffmpeg는 9채널 WAV를 열지 못해서 `TORIO_USE_FFMPEG_VERSION=5`로 soundfile 백엔드를
     쓰게 했습니다. ffmpeg가 열 수 있는 9,500개 파일에서는 두 백엔드 결과가 비트 단위로 같습니다.
  3. 그 밖의 차이: `--n_workers 0`(loader만), `--detailed`(장면별 export), torch 2.8(공식 pin은 2.4.1, CPU 독립 검증은 2.4.1).
- **결과 (A = B, 모든 값이 바이트 단위로 같음):**

  | 논문 조건 | 지표 | 논문 | 재현 | 차이 | 등록 공차 |
  |---|---|---:|---:|---:|---|
  | 4ch fixed (Table 3) | ref SI-SNRi | 12.9 | 12.8975 | −0.0025 | 0.10 안 |
  | 4ch fixed | dIPD / dITD | 0.614 / 5.0 | 0.6162 / 5.2917 | +0.0022 / +0.29 | 없음 |
  | 4ch fixed (Figure 2) | SI-SNRi / DOA drift | 12.8984 / 2.1661 | 12.9057 / 2.1674 | +0.007 / +0.001 | 0.10 안 |
  | 2–8 matched (Table 1·2) | SI-SNRi / SNRi / STOI | 14.23 / 14.81 / 0.891 | 14.2310 / 14.8143 / 0.8910 | +0.001 / +0.004 / 0.000 | 안 |
  | 2–8 matched | PESQ / dIPD / dITD / dILD | 3.41 / 0.615 / 6.0 / 0.165 | 3.4116 / 0.6145 / 6.2685 / 0.1651 | +0.002 / −0.0005 / +0.27 / +0.0001 | 없음 |
  | 2–8 matched | DOA drift / Pres@5 | 2.871 / 90.4 | 2.8704 / 90.8 | −0.001 / +0.4 | 안 / 없음 |
  | 2–8 unmatched (Table 2) | SI-SNRi | 13.82 | 13.8000 | −0.020 | 안 |
  | 9–10 matched (Table 2) | SI-SNRi | 15.04 | 15.0276 | −0.012 | 안 |
  | 9–10 unmatched (Table 1·2) | SI-SNRi / SNRi / STOI | 15.98 / 16.26 / 0.923 | 15.9697 / 16.2496 / 0.9207 | −0.010 / −0.010 / −0.002 | 안 |
  | 9–10 unmatched | PESQ / dIPD / dITD / dILD | 3.65 / 0.604 / 6.89 / 0.203 | 3.6465 / 0.6078 / 7.3542 / 0.2035 | −0.004 / +0.004 / +0.46 / +0.0005 | 없음 |
  | 9–10 unmatched | DOA drift / Pres@5 | 1.235 / 97.0 | 1.2359 / 96.9 | +0.001 / −0.1 | 안 / 없음 |
  | cue error 5° (Figure 2) | SI-SNRi / drift | 12.0742 / 2.3224 | 12.0666 / 2.3223 | −0.008 / 0.000 | 안 |
  | cue error 10° | SI-SNRi / drift | 9.1193 / 3.1467 | 9.1098 / 3.1495 | −0.010 / +0.003 | 안 |
  | cue error 15° | SI-SNRi / drift | 4.6999 / 4.8868 | 4.6938 / 4.8866 | −0.006 / 0.000 | 안 |

  - 허용오차가 등록된 19개 값은 A·B 모두 공차 안입니다.
  - 상대 차이는 dITD(+5.8 %, +4.5 %, +6.7 %)를 빼면 모두 0.7 % 이하입니다.
- **일곱 공개 세트 각각의 결과 (A = B):**

  | 세트 | 마이크 | SI-SNRi | SNRi | PESQ | STOI | dIPD | dITD | dILD | DOA drift | Pres@5 | 출력 DOA 오차 |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | 1_4ch_fixed | 4 | 12.898 | 13.819 | 3.229 | 0.868 | 0.616 | 5.29 | 0.137 | 2.167 | 88.8 | 16.72° |
  | 3_var_match | 2–8 | 14.231 | 14.814 | 3.412 | 0.891 | 0.615 | 6.27 | 0.165 | 2.870 | 90.8 | 9.66° |
  | 4_var_unmatch | 2–8 | 13.800 | 14.809 | 3.379 | 0.876 | 0.658 | 12.60 | 0.218 | 4.158 | 85.2 | 7.91° |
  | 9ch_match | 9 | 15.072 | 15.372 | 3.568 | 0.915 | 0.625 | 12.21 | 0.211 | 2.596 | 93.4 | 4.95° |
  | 9ch_unmatch | 9 | 16.207 | 16.419 | 3.654 | 0.921 | 0.617 | 7.93 | 0.210 | 1.191 | 96.4 | 2.54° |
  | 10ch_match | 10 | 14.983 | 15.452 | 3.536 | 0.906 | 0.641 | 14.23 | 0.238 | 1.761 | 94.0 | 4.94° |
  | 10ch_unmatch | 10 | 15.732 | 16.080 | 3.639 | 0.921 | 0.599 | 6.78 | 0.197 | 1.281 | 97.4 | 2.50° |

  (DOA drift는 출력과 정답 신호의 SRP-PHAT 방향 차이, 출력 DOA 오차는 출력 방향과 실제 목표 방위각의 차이입니다.)
- **장면별 검증 (저자 export와 대조, 같은 checkpoint, `results/per_scene/pact_full`, 1_4ch_fixed·3_var_match·4_var_unmatch 각 500장면):**
  - 마이크 수는 500/500 모두 같습니다.
  - ref SI-SNRi의 장면별 차이는 평균 0.028–0.037 dB, 95번째 백분위수 0.07–0.13 dB입니다.
  - dITD는 487 / 486 / 493장면에서 정확히 같습니다. 나머지 장면은 GCC-PHAT 정수 lag 한 칸씩 다르고(최대값이 거의 동점일 때
    수치 차이로 뒤집힘), 이것이 dITD 차이 전체를 설명합니다. 따라서 **dITD 차이는 데이터 복원 문제가 아닙니다.**
  - Figure 2의 부호별 offset 값도 저자 값과 0.01 dB / 0.01° 이내입니다.
- **독립 검증:** 저자 고정 환경(CPU, torch 2.4.1, fp32)에서 공식 `pact.infer`로 7개 세트 × 25장면을 추론하고, SI-SNRi를 직접
  구현해 계산했습니다. GPU 장면별 값과의 차이는 평균 0.008–0.020 dB, 최대 0.13 dB입니다
  (`evidence/inputs/spatex-official-independent-20261202.json`).
- **감사 지적 M1–M4 처리:**
  - **M1 (방향 오차 명령):** 공식 문서(`docs/DATA_AND_METRICS.md`)가 cue error에 지정한 `eval_doa_preservation --offsets`를
    공식 데이터 실행 전에 등록해 썼습니다. 등록된 `eval_doa_mismatch`는 공개 checkpoint에서 실행되지 않습니다(KeyError).
    CE1 수치는 이미 알고 있었다는 점을 함께 공개합니다.
  - **M2 (허용오차 미등록 지표, dITD):** 모든 지표를 공식 데이터로 다시 계산했고, dITD 차이의 원인을 장면 단위로 밝혔습니다.
    허용오차는 바꾸지 않았습니다.
  - **M3 (장면 동일성):** 해결했습니다. 저자가 공개한 WAV를 직접 썼습니다.
  - **M4 (사후 결정 기록):** 이번 트랙의 결정은 `PROTOCOL.md`(01:42, 01:45 등록)와
    `research_baseline/paper_faithful/post_hoc_decisions_20261202.json`에 적었습니다. 기존 Strict 등록부는 freeze 대상이라
    바꾸지 않았습니다.
- **판정:**
  - **IMPLEMENTATION COMPLETE: 예** (variable-array 모델).
  - **PAPER-FAITHFUL: 예.** 공식 checkpoint, 공식 데이터, 공식 평가기를 썼고, 논문 표 전체 셀을 재현했습니다.
  - **STRICT: READY 아님 (기준 유지).**
    - 모든 지표에 공차가 있는 5개 조건(2–8 unmatched, 9–10 matched, cue error 5/10/15°)은 공식 데이터에서 A·B 모두 공차 안입니다.
    - 4ch fixed, 2–8 matched, 9–10 unmatched에는 공차가 등록되지 않은 행(dIPD, dITD, dILD, PESQ, Pres@5)이 있어 기존 기준으로는
      PASS가 될 수 없습니다. 2026-12-01 결정(사후 공차 추가 없음, 범위 축소 없음)도 그대로 유지했습니다.
    - 이번 지시 8절(판정 코드 변경 금지)에 따라 `master_evaluation.csv`와 판정 코드는 바꾸지 않았습니다.
- **fixed-array 학습 모델 (Table 3 fixed-4 행, Figure 2 fixed 곡선):** 저자 checkpoint(97.pt)는 공개되지 않았습니다.
  공식 `train.py`로 재학습하는 계획을 등록했고(02:17), 학습 데이터(train-clean-100, dev-clean)는 바이트 단위로 검증해 복원했습니다.
  - 공식 학습 단계는 16 GB GPU에 들어가지 않았습니다. batch 8, micro-batch 2(누적 4), 원 학습의 GPU당 배치와 같은 micro-batch 1(누적 8)
    모두 첫 forward에서 OOM이 났고, 마지막 시도에서도 프로세스 하나가 15.28 GB를 썼습니다.
  - 그래서 **하드웨어 한계(HARDWARE-BLOCKED)** 로 기록했습니다. 공식 학습 코드를 고치는 우회(activation checkpointing 등)는
    쓰지 않았습니다.
  - 더 큰 GPU에서 바로 돌릴 수 있도록 환경 `env/spatex-train-gpu`, 데이터 `data/librispeech-spatex-train`, 실험 폴더
    `outputs/spatex-fixed4-retrain-20261202/exp`를 남겨 두었습니다.
  - Table 3의 fixed-4 행과 Figure 2의 fixed-array 곡선(조건 4개)은 재현하지 못했습니다.
- **비용:** 공식 평가 7세트(3,500장면) 전체가 설치당 약 55분입니다. 이 중 run_testsets(PESQ·STOI 포함) 약 18분, DOA 13개 실행이
  약 37분입니다. 피크 GPU 메모리는 run_testsets batch 8에서 약 12.4 GB(board), DOA 실행당 약 4–5 GB입니다.
- **재실행:** `bash recipes/spatex_official_20261202_labels.sh` → `bash recipes/spatex_official_20261202_gpu.sh` →
  `python3 recipes/spatex_official_20261202_collect.py`. 독립 검증은 `bash recipes/spatex_official_20261202_independent2.sh` →
  `recipes/spatex_official_20261202_independent_score.py`입니다.

<!-- SECTIONS BELOW ARE FILLED IN AS RESULTS ARRIVE -->
