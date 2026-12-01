# 야간·PHASE 7 보고 (2026-12-01, 15:30 기준)

지시: "OVERNIGHT FINAL STRICT REPRODUCTION DIRECTIVE" (03:23~11:00), "PHASE 7"(14:xx). 모든 수치는 기록 파일에서 옮겼습니다.
Track B와 RESEARCH READY는 Strict 집계에 넣지 않았습니다.

**중단 공지:** 03:30~13:46 사이 로그인 만료로 조정 작업이 멈췄습니다. 그동안 자동 작업은 계속 돌았습니다. SPATEX GPU 평가는 04:12에, DiCoW 추가 대기열은 12:26에 실패 없이 끝났습니다. 승인 절차는 13:46 이후에 진행했습니다.

## 1. 결과
| 항목 | 값 |
|---|---|
| STRICT READY | **4/8** (Community-1, DiariZen, Dixtral, DiCoW). 신규 READY 없음 |
| Strict PASS (149개 조건) | **35/149** (어제 27, DiCoW 승인 범위 밖 8개 증가) |
| 무료 공식 평가 범위 (81개) | **35/81** |
| acceptance | 254/266. **승인 범위 실패 0건** (`evidence/inputs/acceptance-test-20261201-1528.json`). 승인 범위 밖 실패 12건은 기존과 같은 RAMC·MSDWild 항목 |
| reuse 검증 | EXIT 0 (`evidence/inputs/reproduce-baselines-reuse-20261201-1426.log`) |
| fresh inference | 판정 코드와 재현 도구를 바꾸지 않아 11-30 fresh sample 증거가 유효 |

## 2. 모델별 Paper / A / B / Verdict

### SPATEX: READY 보류 (기준 유지, 사용자 결정)
- **방식:** 복원 seed 규칙으로 만든 장면(CE1, 사후 결정)에서 공식 CUDA 평가를 했습니다.
- **판정 지표 13개:** 모두 A = B이고 허용오차 안입니다.
- **허용오차 미등록 지표:** dITD 5.29 / 6.26 (논문 5.0 / 6.0), dIPD, dILD, PESQ, Pres@5.

| 조건 | 지표 | 논문 | A = B | 판정 |
|---|---|---:|---:|---|
| 4ch fixed | ref SI-SNRi / Figure 2 / DOA drift | 12.9 / 12.898 / 2.166 | 12.898 / 12.906 / 2.167 | 판정 지표 안. 허용오차 미등록 행 때문에 PASS 불가 |
| 2–8 matched | SI-SNRi / SNRi / STOI / drift | 14.23 / 14.81 / 0.891 / 2.871 | 14.231 / 14.814 / 0.891 / 2.870 | 위와 같음 |
| DOA 오차 5 / 10 / 15° | SI-SNRi | 12.074 / 9.119 / 4.700 | 12.067 / 9.110 / 4.694 | 명령 대체 수정안을 채택하지 않아 미확정 |

- **독립 감사 (`audit/reaudit-spatex/VERDICT.json`):** NOT VERIFIED. Critical 0, Major 4.
  - M1: 명령 대체 수정안을 결과를 본 뒤에 등록했습니다.
  - M2: 허용오차가 없는 행은 기존 기준으로 PASS가 될 수 없습니다.
  - M3: 장면 동일성 라벨이 증거보다 강하게 표현돼 있습니다.
  - M4: 사후 결정이 등록부에 기록되지 않았습니다.
- **사용자 결정:** 기준을 바꾸지 않고 READY를 보류합니다. 판정 코드, 범위, 등록부 모두 변경하지 않았습니다.

### DiCoW: READY 유지, 승인 범위 밖 8개 조건 PASS (재감사 VERIFIED, `audit/reaudit-dicow-20261201/`)
tcpWER %, 5 s collar. A = B이고 8-process 결과도 같습니다.

| 조건 | 논문 | A = B |
|---|---:|---:|
| LSMix-3 oracle / DiariZen | 3.3 / 21.7 | 3.293 / 21.705 |
| Libri2Mix both oracle / DiariZen | 9.7 / 9.7 | 9.693 / 9.674 |
| Libri2Mix clean oracle / DiariZen | 3.8 / 3.5 | 3.758 / 3.452 |
| Libri3Mix clean oracle / DiariZen | 16.0 / 31.6 | 16.032 / 31.569 |

- 판정 코드를 바꾸지 않은 상태에서 결과표만 재생성했고, 바뀐 행은 정확히 14개입니다(DiCoW 8, Nemotron B 값 6).
- DiCoW binding만 다시 묶었고, 승인 범위는 8개 조건 그대로입니다.
- 카드를 고쳤습니다(16 Strict PASS). 고친 뒤 acceptance 1차에서 카드 문구 문제 2건이 나와 수정했고, 1차 기록은 남겨 두었습니다.

### LS-EEND: MISMATCH 확정
- **평가기:** metrics.py 10 ms로 확정했습니다. 근거는 FS-EEND 커밋 805ab3c/8969648에서 test-step 값의 이름이 `preliminary_DER`로 바뀐 것입니다.
- **max_speakers 공식 해석 세 가지 (AMI eval / dev DER %, 논문 20.76 / 20.97):**

  | max_speakers | eval | dev |
  |---:|---:|---:|
  | 4 | 21.213 | 21.568 |
  | 5 | 21.030 | 21.760 |
  | 8 | 20.632 | 22.427 |

  모두 허용오차 밖이고, 채택한 해석은 없습니다.
- **남은 차단 요인:** 16→8 kHz 변환 명령(공개된 적 없음), 저자가 쓴 reference 파일, 학습 설정.

### Nemotron: Strict 불가 (현재 상태 유지 결정)
- **메모리:** 카드 명령은 21.5 GiB가 필요합니다. 첫 sub-batch STFT에서 frame 6.80 GiB와 복소 출력 6.83 GiB가 동시에 잡히기 때문이고, 모델 자체는 0.19 GiB입니다. 출력이 같은 상태로 메모리를 줄이는 공식 옵션은 없습니다.
- **MISMATCH 4개:** 스택 간 수치 편차가 AMI SDM 저지연에서 0.17–0.50으로, 허용오차 0.10보다 큽니다. 카드 수치도 그 범위 안에 있습니다.
- **준비해 둔 것:** 23.5 GiB 이상 GPU에서 쓸 패키지 `recipes/nemotron_card_e2_24gb.sh`(실행하지 않음).

### PhaseCoder: BLOCKED
- 새 공식 자료는 없습니다.
- 4000 샘플(N1)과 격자(N2) 해석의 근거는 보강했습니다. SPHERE의 스케일링은 참고 근거로만 씁니다(N10).
- 다음은 여전히 공개되지 않았습니다: 평가 목록, speech-frame 규칙, 1.5M checkpoint, Gemma LoRA·projector.

## 3. 밤사이 해결한 기술 문제
- 재부팅 뒤 /dev/shm의 AMI dev, MOSS, RSL2019 폴더가 일부만 복원돼 있었습니다. 디스크 사본의 inventory hash를 확인한 뒤 그 사본으로 다시 연결했고, 불완전한 폴더는 지우지 않고 옆으로 옮겨 두었습니다(`evidence/inputs/shm-relink-after-reboot-20261201.json`).
- SPATEX의 `eval_doa_mismatch`는 공개 checkpoint로는 실행되지 않습니다. 공식 문서가 안내하는 명령을 확인해 두었지만, 채택하지는 않았습니다.
- SPATEX DOA 실행 중 시작 시 CUDA OOM이 5건 났고, 같은 설정으로 다시 실행했습니다. 프로세스 내부 OOM이라 시스템에는 영향이 없었습니다.

## 4. 무결성, GPU, 시스템
- **기존 READY 4개:** Community-1, DiariZen, Dixtral의 fingerprint는 바뀌지 않았습니다. DiCoW는 재감사 후 다시 묶었습니다. 판정 코드 5개의 hash도 변경이 없습니다.
- **GPU 실사용:** SPATEX 03:06–04:12(약 1.1 h), DiCoW 추가 조건 04:12–12:26(약 8.2 h). 남은 GPU 작업은 없습니다.
- **시스템:** 재부팅(11-30 19:44) 이후 Host OOM, Xid, panic, 재부팅 모두 0건입니다.

## 5. 사용자 개입이 필요한 최소 조치
- **Nemotron Strict:** 23.5 GiB 이상 GPU(RTX 3090/4090급)를 사용하도록 승인해 주셔야 합니다. 승인되면 `recipes/nemotron_card_e2_24gb.sh`를 실행하면 됩니다. 단, 저지연 MISMATCH가 해소된다는 보장은 없습니다.
- **SPATEX Strict:** 저자의 2초 장면 meta 파일이 필요합니다. 또는 허용오차가 없는 지표에 대한 공식 근거가 필요합니다.
- **LS-EEND Strict:** 저자의 8 kHz 변환 명령이나 평가 WAV 해시가 필요합니다.
- **PhaseCoder Strict:** 평가 목록, speech-frame 규칙, 1.5M checkpoint가 공개돼야 합니다.
- **remote push 승인:** 이번 지시에 따라 승인 전에는 push하지 않았습니다.

## 6. Git과 재개 명령
- **최종 로컬 커밋:** 이 보고서가 들어간 커밋입니다. `git log -1`로 확인하세요. 브랜치는 `baseline-community-ready`입니다.
- **복구 태그:** `baseline-4ready-35pass-20261201`(로컬).
- **재검증 명령:**
  ```
  python3 tools/reproduce.py --baselines
  python3 tools/reproduce.py --freeze
  python3 tools/acceptance_test.py
  ```
- **상태 확인:** `python3 tools/status_levels.py`
