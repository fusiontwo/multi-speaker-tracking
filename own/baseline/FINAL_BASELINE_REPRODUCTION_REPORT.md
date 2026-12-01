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

## 요약 (2026-12-02 06시 기준)

| 모델 | C. IMPLEMENTATION | B. PAPER-FAITHFUL | A. STRICT | 논문 대비 (주 결과) |
|---|---|---|---|---|
| pyannote Community-1 | COMPLETE | 예 | **READY** (6 PASS) | 6셀, −0.057 … +0.049 DER |
| DiariZen s80-md / v2 | COMPLETE | 예 | **READY** (10 PASS) | 10셀, −0.055 … +0.062 DER |
| Dixtral_QA | COMPLETE | 예 | **READY** (3 PASS) | 3셀, −0.046 … +0.004 cpWER |
| DiCoW v3.3 | COMPLETE | 예 | **READY** (16 PASS, 승인 8) | 16셀, −0.070 … +0.056 tcpWER |
| Nemotron-3-Diarization | **COMPLETE** (무료 24조건 × 2 stack) | **예** | READY 아님 (16 GB 하드웨어) | 24셀, −0.124 … +0.442 DER, 19/24가 두 stack 모두 0.10 이내 |
| LS-EEND (AMI) | **COMPLETE** | **예** | MISMATCH | eval +0.233 / dev +0.481 DER |
| SPATEX (variable-array) | **COMPLETE** (fixed-array 재학습은 HARDWARE-BLOCKED) | **예** (저자 공개 평가셋) | READY 아님 (공차 미등록 지표) | 31셀, 공차 등록 19개 모두 0.10 이내, dITD +0.27–0.46 |
| PhaseCoder | **COMPONENT COMPLETE** (6M만; 1.5M·Gemma INCOMPLETE) | 6M RAW만 예 | BLOCKED | RAW: RSL dev +0.28° / test −1.37°, LOCATA −3.62°(recall 12 %) |

- **C:** 7/8 COMPLETE + PhaseCoder COMPONENT COMPLETE. 다만 SPATEX는 공개된
  variable-array 모델 기준이고(논문의 fixed-array 모델은 checkpoint 미공개, 16 GB에서 재학습 불가), LS-EEND는 AMI checkpoint
  기준입니다(다른 checkpoint의 평가 데이터는 유료 LDC).
- **B:** 7/8 + PhaseCoder 6M RAW 구성요소.
- **A:** 4/8, Strict PASS 35/149 그대로입니다. 판정 코드, `master_evaluation.csv`, 승인 범위, freeze 파일은 시작 commit
  7a7a83c36 이후 한 줄도 바뀌지 않았습니다(`git diff --stat 7a7a83c36 HEAD -- <보호 파일>` 결과 0줄, 이번 작업은 추가만 했음).
- 모델별 20개 항목 표: `research_baseline/paper_faithful/FINAL_MODEL_TABLE_20261202.csv`
  (`python3 recipes/final_model_table_20261202.py`. 차이 열은 결과표에서 계산하며 손으로 적지 않음).
- 논문 Table·Figure 셀별 대응표: `research_baseline/paper_faithful/PAPER_VS_REPRODUCTION_20261202.csv`
  (715행, `python3 recipes/final_paper_vs_reproduction_20261202.py`).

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

## LS-EEND — AMI checkpoint, 공식 전처리 복원 (2026-12-02)

- **설정 (01:59 실행 전 등록, 점수가 아니라 구현 근거로 선택):**
  - **오디오·정답:** AMI Mix-Headset 16 kHz(논문 v2 tex:437/459, release YAML 경로 `ami/mhs`), BUT `only_words` RTTM
    (Table II overlap 13.4/14.1/14.6이 13.39/14.13/14.58과 일치). eval 16회의, dev 18회의 전체.
  - **16→8 kHz:** 기존 ffmpeg soxr(근거 없음)를 버리고 `sox -R -t wav - -t wav - rate 8000`으로 바꿨습니다.
    FS-EEND README:38이 Hitachi EEND recipe로 보내고, 그 recipe의 유일한 16→8 kHz 단계가 `make_mixture.py:39`(b851eec)입니다.
    Kaldi `resample_data_dir.sh`도 같은 SoX `rate`이며, Kaldi s5c 경로와 PCM이 같다는 것을 확인했습니다.
  - **PCM 스케일:** 공식 `kaldi_data.py:90`이 soundfile로 읽으므로 float [-1, 1)입니다.
  - **checkpoint·프로그램·채점:** 공개 `ami.ckpt`(5b1df8f0…), README의 `train_dia_fintun_real.py --test_from_folder`(key rename
    patch만), CPU 1 thread. 채점은 **`metrics.py` 10 ms 평가기를 유지**했습니다(collar 0, median 1, threshold 0.5, overlap 포함).
  - **max_speakers:** 논문 규칙(학습셋 최대 화자 수, v1 tex:256, v2 tex:330)에 따라 AMI Train 최대 5명을 paper-faithful로
    정했습니다. release YAML 값 4는 공식 config로, README의 "arbitrarily set to 8"은 세 번째 읽기로 함께 보고합니다.
    soxr 결과로는 4가 논문에 더 가까웠으므로 근접성으로 고른 값이 아닙니다.
  - **공개:** 이 SoX 명령은 2026-11-29에 "X variant"로 이미 실행했던 것이라 등록이 완전히 blind는 아닙니다.
- **결과 (DER %, A = B: PCM·예측·h5·DER 성분이 모두 바이트 단위로 같음):**

  | 읽기 | eval DER | dev DER | eval MS / FA / SC | dev MS / FA / SC | oracle SAD eval / dev |
  |---|---:|---:|---|---|---|
  | 논문 Table VII | 20.76 | 20.97 | 미공개 | 미공개 | 16.66 / 16.74 |
  | **paper-faithful (S=5, sox -R)** | **20.993 (+0.233)** | **21.451 (+0.481)** | 11.484 / 3.814 / 5.694 | 9.699 / 4.981 / 6.770 | 17.306 / 17.837 |
  | 공식 config (S=4, sox -R) | 21.130 (+0.370) | 21.287 (+0.317) | 11.480 / 3.646 / 6.005 | 9.786 / 4.793 / 6.707 | 17.519 / 17.621 |
  | 세 번째 읽기 (S=8, sox -R) | 20.562 (−0.198) | 21.984 (+1.015) | 11.236 / 3.856 / 5.471 | 9.760 / 5.407 / 6.818 | 17.110 / 18.388 |
  | 기존 Track B (S=4, ffmpeg soxr) | 21.213 | 21.568 | | | 17.597 / 17.922 |

  - 상대 차이(paper-faithful): eval +1.1 %, dev +2.3 %. 공차 0.10 안에 들어오는 읽기는 없습니다.
  - S=8의 eval만 논문보다 낮지만 dev는 +1.0이라, 어느 한 읽기를 고르지 않았습니다.
- **dither 진단 (등록된 진단, 선택에 쓰지 않음):** `-R` 없이(시계 seed TPDF dither) S=5로 3번 돌리면 eval 21.07–21.15,
  dev 21.55–22.31입니다. dev 분산은 거의 ES2011d 한 회의(29.1–46.6 %) 때문입니다. 저자 변환의 dither 결과는 알 수 없으므로
  논문과 dev 차이 0.48 중 상당 부분이 이 불안정성 범위 안에 있습니다.
- **공식 구현과 다른 점:** decoder key rename(공식 `streaming_infer_dia.py:128-129`와 같은 rename), oracle SAD 행에만
  `sad_post_process.py:61` 수정(공개 파일은 shape 오류로 멈춤), `metrics.py`를 `__main__` 대신 `gen_ref`로 호출(collar 0, median 1;
  README:35), 8 kHz 변환은 저자 진술이 아니라 코드 계보로 복원, reference는 BUT 파일(저자 파일 미공개), CPU 1 thread(저자는 GPU),
  A·B가 오프라인으로 구할 수 있는 같은 SoX 14.4.2 binary를 공유, `ami.ckpt`가 Table VII 모델이라는 증거는 없음.
- **재현하지 못한 논문 셀:** Table III(simulated, LDC Switchboard/SRE), IV(CALLHOME, LDC 유료), V·VI(DIHARD II/III, LDC 유료),
  IX(ablation checkpoint 미공개), Table VIII RTF(하드웨어 의존, 우리 CPU RTF는 따로 보고).
- **비용:** CPU 1 thread, end-to-end RTF 0.015–0.025, peak RSS 4.7–7.3 GiB, GPU 사용 없음.
- **판정:** IMPLEMENTATION COMPLETE **예**, PAPER-FAITHFUL **예**(논문 차이 eval +0.233 / dev +0.481 공개), STRICT **MISMATCH**
  (기준·판정 코드·master 변경 없음).
- **기록:** `evidence/inputs/lseend-paperfaithful-20261202.json`, `research_baseline/paper_faithful/lseend_20261202.csv`,
  출력 `.artifacts/outputs/lseend-paperfaithful-20261202`(5.5 GB).
- **재실행:** `setsid nohup nice -n 10 bash recipes/lseend_paperfaithful_20261202.sh > .artifacts/logs/lseend-paperfaithful-20261202-driver.log 2>&1 < /dev/null &`
  → `.artifacts/env/lseend/bin/python -I -B recipes/lseend_paperfaithful_20261202.py collect` →
  `.artifacts/env/lseend/bin/python -I recipes/lseend_paperfaithful_20261202_record.py`.

## PhaseCoder — 구성요소별 판정 (2026-12-02)

전체 시스템은 **INCOMPLETE**입니다. 공개된 6M encoder만 COMPONENT COMPLETE이고, 1.5M encoder와 Gemma 기반 LLM은 INCOMPLETE입니다.
Strict 7개 조건은 BLOCKED 그대로입니다.

- **공식 자료 재검색 (01:55–02:01, 20개 경로):** 새 자료 없음. GitHub HEAD 7db2e47c(branch `main`만, tag·release·issue·PR
  없음), arXiv v3 없음, Kaggle·TF Hub·Hugging Face 0건. OpenReview는 403 bot 확인 페이지라 우회하지 않았습니다.
  1.5M checkpoint, 평가 목록, speech-frame 규칙, projector·LoRA 모두 미공개입니다.
- **(1) 6M encoder — COMPONENT COMPLETE.** 공개 checkpoint와 코드 수정 없음, 16 kHz, 4000-sample(33 STFT frame) 비중첩 입력,
  38-class decoding(class 37 = 음원 없음, Appendix B 격자). 공개 녹음 전체를 썼습니다(LOCATA Task 1/2/3, RSL2019 dev 25,920개
  전체, test 80개). 01:59 등록 규칙: GI-DOAEnet의 2/3 활성 임계값, LOCATA 공식 VAD, RSL은 WebRTC mode 0, 녹음별 평균.
  설치 A·B의 출력은 245,299 frame 전체에서 비트 단위로 같습니다.

  | 데이터 | 논문 MAE / Acc@10 | RAW (논문 진폭) | GAIN (연구용 causal gain, 논문 아님) |
  |---|---|---|---|
  | RSL2019 dev | 4.33° / 95.54 % | 4.61 (+0.28) / 97.99 (+2.45), recall 96.2 % | 4.61 (+0.28) / 98.05 (+2.51) |
  | RSL2019 test | 11.63° / 82.31 % | 10.26 (−1.37) / 83.38 (+1.07), recall 84.4 % | 12.44 (+0.81) / 80.79 (−1.52) |
  | LOCATA Task 1+2 | 7.44° / 86.96 % | 3.82 (−3.62) / 92.59 (+5.63), recall 12.2 % | 5.87 (−1.57) / 87.04 (+0.08), recall 88.3 % |
  | LOCATA Task 3 (Sec. 4.1) | 9.85° | 5.67 (−4.18), recall 10.9 % | 6.67 (−3.18) |

  - 주 읽기는 "speech frame 중 모델이 방향을 낸 frame, 녹음별 평균"입니다. RAW는 LOCATA에서 speech frame의 12.2 %에서만
    방향을 내므로, 모든 speech frame 기준 Acc@10은 11.2 %에 그칩니다. RAW의 낮은 LOCATA 오차는 매우 적은 frame에 대한 값입니다.
  - MAE와 Acc@10 쌍이 0.10° / 0.10 %p 안에 함께 들어온 조건은 없습니다. GAIN LOCATA Acc@10 한 칸만 0.10 %p 안인데, MAE는 1.57°
    차이고 gain은 논문에 없으므로 우연한 일치로 봅니다.
  - RAW는 어디서도 clipping이 없습니다. GAIN은 RSL test에서 57 sample(최대 진폭 2.20)을 clip하고, LOCATA에서는 speech frame의
    95 %에서 gain이 상한 20 dB에 붙습니다. **gain 설계는 바꾸지 않았습니다**(2026-11-30 23:21 동결).
  - 오검출(RAW, 비음성 frame): LOCATA 0 %, RSL test 0.9 %, RSL dev 15.7 %. GAIN LOCATA 단일 화자 5.19° / 91.6 %, 2명 이상
    7.94° / 67.9 %. RSL test의 노트북 가림 녹음은 24.07° / 52.6 %.
  - 다른 임계값·VAD mode·평균 방식·colab 격자 결과는 모두 기록에 있고 주 결과로 고르지 않았습니다. 모든 녹음은 이전 작업에서
    처리한 적이 있어 holdout이 아닙니다.
  - 첫 RSL 실행이 6채널 dev 파일 8개를 등록과 달리 건너뛰어, 설정 변경 없이 고친 뒤 A·B 모두 다시 돌렸습니다(첫 실행 결과는
    보존, 차이 < 0.01). 채점기는 기존에 검토한 frame metric 함수와 LOCATA에서 정확히 같습니다.
  - 판정: RAW는 PAPER-FAITHFUL **예**(논문 차이 공개), GAIN은 논문 조건이 아니므로 PAPER-FAITHFUL **아니오**(연구용 조건).
- **(2) 1.5M encoder — INCOMPLETE (학습하지 않음, random weight 보고 없음).**
  - 구조는 충분히 명시돼 있습니다. 공식 코드에 논문 Small 설정을 넣으면 1,533,253 parameter로 논문 1.5M과 맞습니다.
    (논문 Large 행은 84.7M으로 계산돼 논문의 34M과 맞지 않습니다.)
  - 학습 데이터는 충분히 명시돼 있지 않습니다: LibriSpeech subset, room simulator와 분포, 음성·RIR 레벨, Freesound subset,
    optimizer 세부, Small 모델의 step 수가 없습니다.
  - 계산량은 약 7.1e17 FLOP으로 RTX 5080 30 % 활용 기준 6–12시간, RIR 150만 개 생성에 6코어 약 8시간, 학습 오디오도 없습니다.
- **(3) Gemma spatial audio LLM — INCOMPLETE (실행한 것 없음).** projector, LoRA weight, special token id, QA 데이터, 채점기가
  모두 미공개입니다. `google/gemma-3n-E4B-it`는 gated이고 이 계정 HF token은 HTTP 403이라 **licence 수락은 사용자 조치**가
  필요합니다. 15.7 GB weight의 LoRA 학습은 16 GB 공유 GPU에서 불가능합니다(논문은 H100).
- **비용:** CPU 추론(4코어, nice 10). 기존 측정 frame당 13–29 ms(250 ms 블록), GPU 사용 없음.
- **기록:** `evidence/inputs/phasecoder-paperfaithful-20261202.json`, `research_baseline/paper_faithful/phasecoder_20261202.csv`
  (논문 표 셀마다 1행, 224행), 출력 `.artifacts/outputs/phasecoder-paperfaithful-20261202/`(383 MB). RSL2019 원본 archive
  18 GB(`data/rsl2019-archive-20261202`, MD5·SHA-256 검증)는 남겨 두었습니다. 삭제하려면 사용자 확인이 필요합니다.
- **재실행:** `bash recipes/phasecoder_paperfaithful_fetch_20261202.sh` →
  `CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 10 taskset -c 12-15 .artifacts/env/phasecoder/bin/python -I -B recipes/phasecoder_paperfaithful_20261202.py infer-locata --label A`
  (B는 `env/phasecoder-independent`), `infer-rsl --label A|B`, `... phasecoder_paperfaithful_20261202.py score`, `... params`,
  마지막으로 `python3 -I -B recipes/phasecoder_paperfaithful_record_20261202.py`.

## NVIDIA Nemotron-3-Diarization — 16 GB 메모리 경로와 남은 조건 (2026-12-02)

- **등록:** PROTOCOL.md 02:07 등록, 02:44 수정(v1 OOM), 05:49 메모(spy 파일 진단), 05:53 Outcome.
- **메모리 경로 (호환 patch, 공식 트리 밖, Strict에는 쓰지 않음):**
  - 카드 기본 batching(`max_batch_dur` 36000)은 AMI에서 약 21.4 GiB, AliMeeting에서 약 21.1 GiB가 필요합니다.
    원인은 첫 sub-batch의 batched `torch.stft` 하나입니다. NOTSOFAR-1은 9.07 GiB로 그대로 들어갑니다.
  - 검토한 대안:
    - 공식 옵션은 `max_batch_dur`뿐이고, `expandable_segments`는 약 0.23 GiB만 줄여 부족합니다.
    - CPU feature 추출은 cuFFT와 값이 달라 쓰지 않았습니다.
    - unified memory는 swap 보호 장치에 막혀 다시 시도하지 않았습니다.
  - `tools/nemotron_lean_frontend.py`(sha256 9483387f…): 같은 연산을 같은 tensor에 수행하되 waveform을 host에 두고 중간
    tensor를 일찍 해제합니다(v2는 magnitude를 batch 행 단위로 계산). 카드 batching 피크는 **13.84–13.89 GiB / 15.47 GiB**입니다.
  - **feature 수준 검사 10개(2 stack × 5 channel) 모두 비트 단위 일치:**
    - NOTSOFAR-1 SC 160/160: patch 적용 카드 기본 경로 = 수정 없는 카드 경로.
    - AMI SDM/MHM 16/16, AliMeeting Far/Near 20/20: patch 적용 카드 기본 경로 = 공식 3000 경로.
    - cu12에서는 2026-11-28 unified memory로 수정 없이 계산한 카드 기본 feature와도 같습니다.
  - **end-to-end 32회 실행:** 31회가 기존 `max_batch_dur=3000` 실행과 예측·RTTM이 비트 단위로 같습니다. 나머지 1회(cu12
    AliMeeting Near 30.4)는 비교할 기존 실행이 없고 오늘의 B 실행과 같습니다. 세 조건은 제가 따로 RTTM 해시로도 확인했습니다.
  - queue.log의 "exit 1 / NOT PASSED" 32줄은 실패가 아닙니다. `torch._inductor` compile worker가 같은 hook을 읽어 spy 기록
    파일을 0으로 덮어쓴 문제였고, 기록 주체만 고친 v3로 AMI SDM과 AliMeeting Far 30.4를 두 stack에서 다시 돌려 모두 PASSED를
    확인했습니다(공식 featurizer 호출 0회, patch 경로 사용 확인).
- **결과 (DER %, A cu13 / B cu12, 괄호 안은 논문·카드 값; NOTSOFAR-1 MHM은 오늘 새로 실행):**

  | 조건 | 30.4 s | 1.04 s | 0.64 s | 0.32 s |
  |---|---|---|---|---|
  | AMI SDM | 11.110 / 11.128 (11.14) | 12.815 / 12.697 (12.80) | 13.176 / 13.080 (13.06) | 13.392 / 13.089 (12.95) |
  | AMI MHM | 9.200 / 9.241 (9.25) | 9.510 / 9.487 (9.48) | 9.690 / 9.608 (9.62) | 10.015 / 10.045 (10.05) |
  | AliMeeting Far | 10.473 / 10.485 (10.47) | 10.821 / 10.838 (10.80) | 11.020 / 11.039 (11.03) | 11.639 / 11.628 (11.60) |
  | AliMeeting Near | 6.410 / 6.420 (6.40) | 6.580 / 6.596 (6.59) | 6.738 / 6.717 (6.74) | 7.209 / 7.213 (7.19) |
  | NOTSOFAR-1 SC | 10.994 / 10.956 (11.00) | 12.895 / 12.748 (12.77) | 13.320 / 13.294 (13.35) | 14.406 / 14.377 (14.53) |
  | NOTSOFAR-1 MHM | 6.757 / 6.749 (6.77) | 7.790 / 7.757 (7.70) | 8.027 / 7.987 (7.99) | 8.575 / 8.685 (8.65) |

  - 24개 조건 중 19개는 두 stack 모두 논문과 0.10 이내입니다. 0.10 밖: AMI SDM 1.04(B −0.103), 0.64(A +0.116),
    0.32(A +0.442, B +0.139), NOTSOFAR-1 SC 1.04(A +0.125), 0.32(A −0.124, B −0.153). A/B 최대 차이는 0.30(AMI SDM 0.32)입니다.
  - NOTSOFAR-1 MHM 화자 수 구간별 DER(A, 3–4명 / 5–7명): 5.20 / 7.89(5.25 / 7.86), 5.88 / 9.18(5.85 / 9.02),
    6.05 / 9.46(6.07 / 9.39), 6.57 / 10.03(6.57 / 10.16).
  - **화자 수 추정(SCA / MAE, NeMo 채점기):** 24개 중 15개 조건에서 카드와 같습니다. 다른 조건: AliMeeting Near 30.4
    (95 / 0.05 대 90 / 0.10), AliMeeting Far 0.64 B(90 / 0.10 대 85 / 0.15), NOTSOFAR-1 SC 4개 지연, NOTSOFAR-1 MHM 1.04·0.64·0.32
    (예: 0.32 A 76.25 / 0.25 대 74.38 / 0.2687).
- **지연·속도·메모리 (RTX 5080; 카드는 RTX PRO 5000):**

  | 지연 | step 시간 A / B (ms) | RTFx batch 1 eager A / B (카드) | RTFx batch 32 eager A / B (카드) |
  |---|---|---|---|
  | 30.4 s | 10.6 / 11.6 | 303 / 290 (1340) | 6780 / 7069 (12196) |
  | 1.04 s | 9.5 / 11.5 | 52 / 46 (38) | 422 / 410 (581) |
  | 0.64 s | 9.3 / 11.2 | 39 / 34 (25) | 285 / 279 (391) |
  | 0.32 s | 9.1 / 11.4 | 24 / 20 (12.5) | 144 / 142 (199) |

  - step 시간은 단일 스트림(IS1009a) 중앙값이고, A는 2026-11-30 측정값을 재사용, B는 오늘 측정했습니다. compiled 모드 RTFx는
    재지 않았습니다(카드 평가 명령은 `compile_encoder=false`).
  - 피크 VRAM: 카드 batching(AMI/AliMeeting, patch) 13.84–13.89 GiB, 3000 경로 5.6 GiB, NOTSOFAR-1 9.06–9.07 GiB, 단일 스트림 약 1.5 GiB.
- **공식과 다른 점:** AMI/AliMeeting의 카드 batching에는 메모리 patch가 필요합니다(보고 값은 이와 같다고 증명된 수정 없는 3000
  실행). `chunk_left_context=0`, `ignore_overlap=false`는 기본값과 같은 값을 명시했습니다. 로컬 `.nemo`를 `model_path`로 씁니다.
  AliMeeting Far는 배열 channel 0(카드에 명시 없음)입니다. AliMeeting Near와 NOTSOFAR-1 MHM 입력은 우리가 headset 녹음을 더해
  만든 것이고(NVIDIA mix 미공개) CSV에 `official_dataset=no`로 표시했습니다. 새 실행은 `expandable_segments`를 씁니다(수치 영향 없음).
- **판정:** IMPLEMENTATION COMPLETE **예**(무료 조건 24개 × 두 stack 모두 채점), PAPER-FAITHFUL **예**, STRICT **READY 아님**
  (카드 명령은 16 GB에서 수정 없이 돌지 않고, 기존 Track B MISMATCH 4행은 그대로, 기준·판정 코드 변경 없음).
  DIHARD III와 CALLHOME Part 2는 유료 LDC 오디오라 범위 밖입니다.
- **기록:** `evidence/inputs/nemotron-paperfaithful-20261202.json`, `research_baseline/paper_faithful/nemotron_20261202.csv`(156행),
  출력 `.artifacts/outputs/nemotron-paperfaithful-20261202/`.
- **재실행:** `bash recipes/nemotron_paperfaithful_20261202_gpu.sh`(각 단계가 두 GPU lease를 잡음) →
  `python3 tools/nemotron_paperfaithful_summary_20261202.py`. 기존 3000 경로는 `python3 -u tools/run_nemo_latencies.py <channel> --latencies <lat> --stack cu13|cu12`.

## STRICT READY 4개 모델 — 보호 (변경 없음)

지시 8절에 따라 다시 추론하거나 다시 감사하지 않았습니다. binding, `BASELINES_FROZEN.json`, `audit/REAUDIT.json`, 판정 코드 5개,
`master_evaluation.csv`는 이번 작업에서 바뀌지 않았습니다. 아래 수치는 `master_evaluation.csv`의 PASS 행에서 계산했습니다
(`recipes/final_model_table_20261202.py`).

| 모델 | Strict PASS | 논문 대비 절대 차이 | 최대 상대 차이 | 공식 checkpoint | 재실행 |
|---|---:|---|---:|---|---|
| pyannote Community-1 | 6 | −0.057 … +0.049 (DER) | 0.51 % | `pyannote/speaker-diarization-community-1` @3533c8cf | `python3 tools/reproduce.py community` |
| DiariZen s80-md / v2 | 10 | −0.055 … +0.062 (DER) | 0.68 % | s80-md @6285693d, v2 @027b3e22 | `python3 recipes/ami.py <model> <corpus> <out> --resume` |
| Dixtral_QA | 3 | −0.046 … +0.004 (cpWER) | 2.10 % | `BUT-FIT/Dixtral_QA` @83d1ee56 | `python3 -u tools/run_dixtral_asr.py --pinned-runtime lsmix-1 lsmix-2 lsmix-3` |
| DiCoW v3.3 | 16 (승인 8) | −0.070 … +0.056 (tcpWER) | 2.11 % | `BUT-FIT/DiCoW_v3_3` @c34b64d9 | `python3 -u tools/dicow_official_full.py dicow-<split>-<...> --installation a` |

- 네 모델 모두 IMPLEMENTATION COMPLETE, PAPER-FAITHFUL(Strict 경로가 곧 paper-faithful 경로), STRICT READY입니다.
- 독립 재감사(VERIFIED)와 acceptance(승인 범위 실패 0)는 2026-12-01 기준 그대로입니다.

## 공식 구현과 달라진 점 (전체)

모든 결정은 실행 전에 PROTOCOL.md에 등록했고, paper-faithful 트랙의 사후 결정은
`research_baseline/paper_faithful/post_hoc_decisions_20261202.json`에 모았습니다. 기존 Strict 등록부는 freeze 대상이라 그대로입니다.

| 모델 | 달라진 점 | 근거 |
|---|---|---|
| SPATEX | 9·10마이크 loader budget, soundfile 백엔드, `n_workers 0`, torch 2.8 | loader 문서 기본값, 9,500파일 비트 일치, 독립 CPU 경로 일치 |
| LS-EEND | `sox -R` 8 kHz 변환, max_speakers 5, key rename, oracle SAD patch, `gen_ref` 호출, BUT reference, CPU 1 thread | Hitachi `make_mixture.py:39`, 논문 규칙, 공식 `streaming_infer_dia.py:128-129` |
| Nemotron | 16 GB tensor-lifetime patch(비트 일치 증명) 또는 같은 값의 3000 경로, AliMeeting channel 0, headset 합 입력 2종 | feature 10/10, end-to-end 31/31 비트 일치 |
| PhaseCoder | speech-frame 규칙·녹음 목록·평균 방식(미공개), 공개 녹음 전체, 격자 원점 −180°, RSL 축, GAIN은 연구용 추가 | GI-DOAEnet 논문·코드, Appendix B |
| READY 4 | 기존 Strict 기록 그대로(torch 2.8, 단일 process 등) | 2026-12-01 감사 |

## 남은 한계와 필요한 조건

| 범위 | 상태 | 필요한 것 |
|---|---|---|
| SPATEX fixed-array 모델 | HARDWARE-BLOCKED | 저자 97.pt 공개, 또는 24 GB 이상 GPU(환경·데이터·실험 폴더는 준비됨) |
| SPATEX Strict | READY 아님 | dIPD/dITD/dILD/PESQ/Pres@5 공차에 대한 **사용자 결정**, 또는 범위 변경. 공차 안인 5개 조건을 master에 넣는 것도 판정 코드 변경·재binding 승인이 필요 |
| Nemotron Strict | READY 아님 | 24 GB 이상 GPU(수정 없는 카드 명령), 또는 compatibility patch 경로를 Strict에 인정할지 사용자 결정 |
| LS-EEND | MISMATCH | 저자 답변(8 kHz 변환, dither, max_speakers). CALLHOME·DIHARD·simulated는 유료 LDC |
| PhaseCoder 1.5M | INCOMPLETE | 저자 checkpoint, 또는 학습 데이터 생성기·설정 + 6–12 GPU 시간 |
| PhaseCoder Gemma LLM | INCOMPLETE | projector·LoRA 공개, **Gemma licence 수락(사용자 조치)**, QA 평가셋, 80 GB급 GPU |
| 디스크 | 82 GB 여유 | RSL2019 archive 18 GB(`data/rsl2019-archive-20261202`)는 남겨 둠. 삭제하려면 사용자 확인 필요 |

## Git과 재개

- branch `baseline-community-ready`, 로컬 commit만 했습니다(push 안 함; push는 사용자 승인 후, 승인되면 main에도 반영).
- 진행 상태와 재개 명령: `FINAL_DIRECTIVE_STATE.md`. 모델별 재실행 명령은 각 절과 `FINAL_MODEL_TABLE_20261202.csv`의
  `rerun_command` 열에 있습니다.
- 금지 사항 준수: 유료 클라우드·비용 지출 없음, root 명령·시스템 설정 변경 없음, 재부팅 없음, 기존 데이터 삭제 없음(우리가
  만든 parquet 중복본 6.7 GB만 지우고 sha 목록과 `REMOVED.txt`를 남김), 외부 업로드 없음, 인증 우회 없음(OpenReview 403,
  Gemma gated는 그대로 둠). RECOVER-16 야간 캡처는 건드리지 않았습니다.
