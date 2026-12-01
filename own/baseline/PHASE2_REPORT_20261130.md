# PHASE 2 보고 (2026-11-30): Nemotron 우선 처리, 공식 자료 심층 조사, Track B

지시: "PHASE 2 — Nemotron Priority & Deep Official Artifact Recovery". 모든 수치는 각 기록 파일에서 옮겼습니다.
Track B 결과는 Strict PASS와 BASELINE READY 집계에 넣지 않았습니다.

## 요약
- **BASELINE READY 4/8** (Community-1, DiariZen, Dixtral, DiCoW): 바뀌지 않았고, 재추론이나 재감사도 하지 않았습니다.
  Strict PASS도 그대로 **27/149** (무료 범위 81개 중 27).
- **Track B (공식 구현 검증):** 3개 모델이 독립 검증 VERIFIED를 받았습니다 (SPATEX, PhaseCoder, LS-EEND).
- **Nemotron:** BLOCKED (자원). 메모리 gate가 통과하지 못했습니다.
- **심층 조사:** 4개 모델, 51개 항목. Strict 차단 요인을 푸는 공식 자료는 없었습니다 (`research_baseline/deep-search-20261130/`).

## 모델별

### Nemotron 3 Diarization
- **Strict:** BLOCKED (자원), PASS 0 / 32.
- **Track B:** 진행하지 못했습니다.
- **새 공식 자료:**
  - NeMo examples @9b3fd80: GPU 메모리가 부족하면 `max_batch_dur`를 낮추라는 NVIDIA의 안내.
  - 같은 commit의 test: 분할해도 부동소수 오차 안에서 출력이 같도록 설계됐다는 의도 (OFFICIAL PARTIAL).
  - HF model card @52a4326: 이 GPU에서 실행하는 것은 지원 범위입니다.
  - card의 batch-32 명령을 15.44 GiB 안에서 그대로 실행할 공식 방법은 없습니다.
- **해결된 차단 요인:** 없습니다.
- **남은 차단 요인:** 11:26:18 메모리 gate 실패 (`evidence/inputs/nemotron-memory-gate-20261130-112618.json`).
  - kernel_clean 실패: 10:11:46 NVRM NV_ERR_NO_MEMORY (big-page 할당 실패 후 기본 page로 재시도, Xid 아님).
  - PSI full 0.27 (허용 0.1).
- **새 추론:** 없습니다.
- **남은 GPU 시간:** 약 2 h (추정, gate 통과 후).
- **논문 대비 차이:** 측정값이 없습니다.
- **사용 가능 범위:** 없습니다.
- **다음 명령 (사용자 결정 후):**
  - (a) 재부팅 후 데스크톱 앱을 최소로 켜고 `sudo sysctl -w vm.swappiness=1` → 메모리 gate → smoke 1회 → AMI SDM, AliMeeting Far → 승인 범위.
  - (b) `max_batch_dur`를 쓴 별도 조건을 PROTOCOL에 먼저 등록하고 실행. 이 결과는 card 명령의 Strict PASS로 세지 않습니다.

### LS-EEND
- **Strict:** MISMATCH 4, 승인 범위 없음 (PASS 0 / 17).
- **Track B:** **VERIFIED, 결과 MISMATCH** (`audit/trackb-review-lseend-20261130/VERDICT.json`).
- **새 공식 자료:**
  - FS-EEND commit 635691f: max_speakers가 AMI 4인데 논문 Table II는 5 (CONFLICTING).
  - arXiv 2410.06670v2: 구분에 쓸 정보가 없습니다 (PARTIAL).
  - 체크포인트 Drive 파일이 바뀌지 않았음을 확인.
- **리뷰에서 새로 공개한 사항:** 같은 공식 실행이 100 ms 해상도 DER도 출력하며, 값은 20.736 / 21.051로 논문과 0.10 이내입니다.
  - 등록된 평가기는 README와 저자 issue #5, #14가 지정한 metrics.py (10 ms)이므로 MISMATCH는 그대로입니다.
  - 100 ms 값은 채택하지 않았습니다. 점수를 본 뒤 평가기를 고르는 것은 금지입니다.
- **해결된 차단 요인:** 없습니다.
- **남은 차단 요인:**
  - 8 kHz 변환 명령 (UNKNOWN).
  - max_speakers 4 대 5 (CONFLICTING).
  - 채점 해상도와 reference (PARTIAL).
- **새 추론:** 리뷰어가 수정 없는 첫 release abb1e53을 CPU로 다시 실행했고, 34개 회의 모두 비트 단위로 같았습니다.
- **Track B 결과 (AMI raw, 8 kHz, median filter 없음, A = B):**
  - eval 21.213 % (논문 20.76, +0.45)
  - dev 21.568 % (논문 20.97, +0.60)
- **제한사항:**
  - A와 B는 uv hard link로 파일 대부분을 공유합니다. 반복 재현이지 독립 설치가 아닙니다.
  - ffmpeg soxr을 고른 근거가 기록에 없습니다.
- **남은 GPU 시간:** 0 (저자 답변 전까지).
- **사용 가능 범위:** AMI eval/dev raw. 단, 우리가 만든 8 kHz 입력에 공식 구현을 돌린 결과로만 씁니다 (Table VII 재현이 아님). Oracle-SAD 행은 범위 밖입니다.

### SPATEX
- **Strict:** BLOCKED (자료), PASS 0 / 12.
- **Track B:** **VERIFIED**, label "OFFICIAL MODEL — INDEPENDENT EVALUATION".
  - 기록: `evidence/inputs/spatex-trackb-20261130.json`, 검증: `audit/trackb-review-20261130/`.
- **새 공식 자료:**
  - 논문 arXiv 2611.03119v1은 데이터셋이 저장소에 공개돼 있다고 쓰지만, 저장소에는 없습니다 (CONFLICTING).
  - `scripts/build_*` @9d0cd2d: 저자의 seg_6s 파일이 복원한 seed 규칙을 따릅니다 (PARTIAL).
  - results/table1 @9f9f2b5: 13.80인데 논문은 13.82 (CONFLICTING).
  - 평가 지표 코드가 공개 코드와 같습니다 (CONFIRMED).
- **해결된 차단 요인:** 없습니다.
- **남은 차단 요인:** 저자 테스트셋 또는 scene manifest.
- **새 추론:** 공식 생성기로 500장면 × 3 subset을 만들고 (CPU), 공식 평가기로 평가했습니다 (GPU 12:40–12:46, 약 6분). 공식 트리는 바뀌지 않았습니다.
- **결과 (reference SI-SNRi, dB):**

| subset | 실측 | 논문 | 차이 |
|---|---:|---:|---:|
| fixed-4 | 13.205 | 12.9 | +0.30 |
| 2–8 matched | 14.404 | 14.23 | +0.17 |
| 2–8 unmatched | 13.460 | 13.82 (CSV 13.80) | −0.36 |

- **리뷰어 확인:**
  - 생성기를 다시 돌려 6,003개 파일이 바이트 단위로 같았습니다.
  - 고정 CPU 환경에서 unmatched를 평가하면 13.471 (+0.010)입니다.
- **제한사항:**
  - GPU 환경은 torch 외에 Python 3.12, numpy 등도 고정 버전과 다릅니다.
  - 생성기 스레드 수에 따라 출력이 1 LSB 이하로 달라질 수 있습니다.
  - dITD는 장치에 민감합니다 (unmatched CPU 12.31, GPU 13.79).
- **남은 GPU 시간:** 0.
- **사용 가능 범위:** 공식 생성기로 만든 장면에 대한 공개 모델의 성능. 저자 테스트셋 결과는 아닙니다.

### PhaseCoder (6M encoder)
- **Strict:** BLOCKED (자료), PASS 0 / 7. FULL SYSTEM도 BLOCKED입니다.
- **Track B:** **VERIFIED**, label "OFFICIAL ENCODER — INDEPENDENT EVALUATION", 공개 LOCATA.
  - 기록: `evidence/inputs/phasecoder-trackb-20261130.json`.
- **새 공식 자료:**
  - Orbax 소스 @c5c3bdf: release 체크포인트에 `_METADATA`가 빠져 있어 loader가 실패한다는 진단을 확인했습니다.
  - arXiv 2601.21124v2 e-print Appendix B: 방위각은 +x에서 반시계 방향입니다.
  - 공식 colab의 격자와 bin 중심이 논문과 다릅니다 (CONFLICTING).
  - LOCATA 공식 프로토콜: zenodo 3630471, sap_locata_eval @2787cda.
- **해결된 차단 요인:**
  - loader 실패 원인 (`_METADATA` 재생성).
  - 방위각 기준 (Appendix B).
- **남은 차단 요인:**
  - 평가 목록과 speech-frame rule.
  - 1.5M 체크포인트.
  - 격자 정의 (저자 확인 필요).
- **새 추론:** CPU에서 LOCATA Task 1·2 공개 녹음 31개, 채점 frame 540개. A·B posterior가 비트 단위로 같습니다.
- **결과:**

| 해석 | MAE | Acc@10 | 비고 |
|---|---:|---:|---|
| 등록된 colab 격자 (0–360°) | 155.44° | 0 % | |
| 채택한 사후 결정 부호 격자 (−180–+180°) | 12.00° | 59.63 % | 사용자 결정. Munkres 8.86°, 연결 89.4 % |
| 논문 6M LOCATA | 7.44° | 86.96 % | |

  - 부호 격자의 점수와 무관한 근거: 수정 없는 공식 패키지로 돌린 합성 방향 대조 (부호 격자 2.81°, colab 격자 172.40°).
- **제한사항:**
  - 채점 frame의 98 %에서 no-source 클래스가 argmax이고, 결과가 입력 음량에 따라 달라집니다.
  - LOCATA 정답은 22–148°에만 있습니다.
  - 정답 TDOA 검증은 60개 음원 중 31개만 했습니다.
- **남은 GPU 시간:** 0.
- **사용 가능 범위:** 공개 LOCATA Task 1·2에 대한 6M encoder 성능. 사후 결정 격자라는 점을 함께 밝혀야 합니다. Table 1 재현은 아닙니다.

### DiCoW (READY 유지), 승인 범위 밖 추가 조건 (낮은 우선순위로 실행 중)
- **Libri2Mix clean:**
  - oracle: A = B 3.758 %.
  - DiariZen: a 3.452 %. b는 decode 중입니다 (14:15 시작).
- **남은 조건:** libri2-both, lsmix-3, libri3-clean. 직전 조건의 실측 시간 기준으로 약 17 GPU-h (추정).
- **결과표:** 표 재생성은 DEFERRED입니다. 마지막 조건이 끝나면 한 번 다시 만들고, 감사자가 바뀐 범위 밖 행만 확인합니다.

## 시스템 안정성 (2026-11-29 11:45 부팅 이후)
- CUDA OOM 4건: AMI DiariZen driver, 11-30 02:10. 재실행해 통과했습니다.
- NVRM 경고: 11-29 16:54 2줄, 11-30 10:11 5줄.
- Host OOM 0, Xid 0, panic 0, 재부팅 0. 12:00 이후 kernel log에는 apparmor 거부와 USB 분리 각 1줄만 있습니다.

## 사용자 결정이 필요한 것
1. Nemotron: (a) 재부팅 후 재시도, 또는 (b) `max_batch_dur` 별도 조건.
2. 저자 추가 질문 발송 여부 (초안은 각 deep-search JSON에 있습니다).
   - LS-EEND: Table VII이 10 ms와 100 ms 중 어느 해상도인지.
   - PhaseCoder: Table 1 격자.
   - SPATEX: 데이터셋 공개 위치.
3. UNKNOWN 15개 파일 삭제 (cleanup branch의 `CODEBASE_CLEANUP.md`).
4. (선택) Ego4D licence key.

## 업데이트 2026-11-30 21:2x: Nemotron
- **재부팅 후 재시도:** 사용자 결정 (a)로 19:52에 다시 시도했습니다. 메모리 gate는 통과했지만, 마지막 smoke 테스트가 swap 안전장치에 걸려 멈췄습니다(7초에 +1.40 GiB). 등록한 대로 unified-memory 경로는 BLOCKED이고, 다시 시도하지 않습니다.
- **Strict 공식 재현:** 이 16 GB GPU에서는 불가능으로 확정했습니다.
- **Track B (사용자 결정): VERIFIED.** 독립 리뷰 결과는 `audit/trackb-review-nemotron-20261130/VERDICT.json`에 있습니다.
  - 공식 NeMo 9b3fd80, checkpoint 52a4326, 카드 인자에 max_batch_dur=3000을 더한 설정입니다.
  - AMI SDM과 AliMeeting Far를 지연 4종으로 돌렸고, A(cu13)·B(cu12) 16개 실행 모두 공식 scorer로 다시 계산해 일치했습니다.
  - 빠져 있던 B 실행 2개는 새로 추론했습니다(21:09-21:18, GPU 약 9분).
  - 8개 조건 중 4개가 두 환경 모두 ±0.10 안에 들어왔습니다. MISMATCH 4개는 숨기지 않고 기록했습니다. SDM 1.04 (B −0.103), SDM 0.64 (A +0.116), SDM 0.32 (A +0.442, B +0.139), Ali Far 0.64 (B 화자 수)입니다.
- **연구용 실행 경로와 제한사항:** `research_baseline/OPEN_MODELS.md`의 "Nemotron: research execution path"에 정리했습니다.
- **READY와 Strict PASS:** 바뀌지 않았습니다. READY 4/8, Strict PASS 27/149입니다.
