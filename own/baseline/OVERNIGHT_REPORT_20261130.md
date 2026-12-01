# 밤사이 실행 보고 (2026-11-30, 00:42 지시 수신 ~ 10:0x)

지시: "FINAL OVERNIGHT EXECUTION DIRECTIVE" (00:42), "FINAL RESEARCH INTEGRITY GATE" (01:58). 모든 수치는 각 기록 파일에서
옮겼습니다. 완료되지 않은 것을 성공으로 적지 않았습니다.

## 1. 8개 모델의 최종 상태

| 모델 | 상태 | Strict PASS (전체 조건) | 근거 / 차단 요인 |
|---|---|---|---|
| pyannote Community-1 | BASELINE READY (유지) | 6 (12) | binding 재확인 (verdict code 변경), scope 행 불변 |
| DiariZen s80-md / v2 | BASELINE READY (유지) | 10 (16) | binding 재확인, scope 행 불변 |
| Dixtral | BASELINE READY (유지) | 3 (10) | binding 재확인, scope 행 불변 |
| **DiCoW v3.3** | **BASELINE READY (신규, 네 번째)** | **8 (20)**, 승인 범위 8/8 | 공식 트리 A/B, 독립 재감사 VERIFIED, fresh sample, freeze, acceptance 승인 범위 실패 0 |
| Nemotron 3 | BLOCKED (자원) | 0 (32) | `vm.swappiness=1` 사용자 조치 없음 (현재 60). 조치 후 메모리 gate → smoke 1회 |
| LS-EEND | MISMATCH 4, 승인 범위 없음 | 0 (17) | 8 kHz 전처리·Table VII 채점 세부 미공개 (저자 답변 필요) |
| SPATEX | BLOCKED (자료) | 0 (12) | 저자 테스트셋·scene manifest 미공개 |
| PhaseCoder | BLOCKED (자료) | 0 (7) | 평가 목록·speech-frame rule·1.5M 체크포인트 미공개 |

새 BASELINE READY: **DiCoW v3.3** (네 번째). 종료 조건 A(8개 모두 READY)는 충족되지 않았습니다. 남은 4개는 사용자 권한 또는
외부 자료 없이는 진행할 수 없습니다 (아래 7절, 상세 근거 `research_baseline/OPEN_MODELS.md`).

## 2. Strict PASS 집계
- 전체 149개 중 **27** (`tools/status_levels.py`; community 6, diarizen 10, dicow 8, dixtral 3). 무료 공식 범위 81개 중 **27**
  (`tools/remaining_conditions.py`). 어젯밤 시작 시 22였고, 밤사이 DiCoW 5개 조건이 늘었습니다 (LSMix-2 DiariZen, AMI IHM-mix
  oracle, AMI SDM DiariZen, AMI IHM-mix DiariZen; AMI SDM oracle은 어제 이미 개별 검증, 통합 표에는 오늘 반영).
- 개별 기록과 통합 표: 일치합니다. `evidence/dicow-official-condition-status.md` 8/8 "verified individually"와
  `master_evaluation.csv`의 DiCoW 8 PASS가 같고, 통합 표 생성은 더 이상 DEFERRED가 아닙니다.

## 3. DiCoW: 논문 수치와 A/B 실측값 (tcpWER %, collar 5 s; 공식 트리 무수정, 조건 전체를 한 src/main.py 프로세스로)

| 조건 | 논문 | A | B | release의 8-process batch 기준 (a / b) |
|---|---:|---:|---:|---|
| AMI SDM, oracle | 14.5 | 14.43004 | 14.43004 | 14.43449 / 14.43449 (마지막 batch 다름, 공식 scorer로 재채점) |
| AMI SDM, DiariZen | 18.6 | 18.58136 | 18.58136 | 18.58248 / 18.58248 (재채점) |
| AMI IHM-mix, oracle | 11.0 | 10.98303 | 10.98303 | 10.98303 / 10.98303 (재채점, 오류 수 동일) |
| AMI IHM-mix, DiariZen | 15.2 | 15.25563 | 15.25563 | 항목 74개 짝수: batch 동일 |
| LibriSpeechMix 1, oracle | 1.7 | 1.69629 | 1.69629 | 짝수 |
| LibriSpeechMix 1, DiariZen | 1.8 | 1.77348 | 1.77348 | 마지막 batch 동일 |
| LibriSpeechMix 2, oracle | 2.1 | 2.14436 | 2.14436 | 짝수 |
| LibriSpeechMix 2, DiariZen | 3.1 | 3.08852 | 3.08852 | 마지막 batch 동일 |

- launcher 동등성은 항목 수의 짝/홀만으로 정하지 않았습니다. batch 분할 라이브러리 파일 9개가 실제 8-process 실행 런타임과
  바이트 동일함(`evidence/inputs/dicow-launcher-rule-basis-20261130.json`)과 독립 재감사의 실제 8-process CPU 실행(환경 A·B)으로
  확인했고, 홀수 조건은 그 마지막 batch를 공식 프로세스로 decode해 재채점했습니다.
- 제한사항(카드에 명시): AMI SDM DiariZen은 논문 Table 1의 18.6(점수 이전 11-26 등록)을 기준으로 PASS이며, 체크포인트 카드의
  18.7을 기준으로 하면 0.119 차이로 공차 밖입니다. AMI DiariZen driver는 `expandable_segments` allocator로 실행(하드웨어 강제,
  DiariZen 승인 측정과 동일 설정, 실행 전 등록, 실행 중 캡처). driver의 DiariZen 두 환경은 파일 공유(반복이지 독립 설치 아님).
  공식 측정 도구는 실행 전 수정 트리 roster를 요구(검증 근거로는 쓰이지 않음). LibriSpeechMix cut 순서는 재현 불가.

## 4. 독립 감사, binding 재확인, fresh sample, freeze, acceptance
- 독립 재감사(fresh context, `audit/reaudit-dicow/`, phase 1 / 2a / 2b 1·2부 / 최종 확인): 8개 조건 모두 VERIFIED. 저장된
  출력에서 모든 값을 독립 재채점, 공식 출처 대조에서 공통 오류 없음 (AMI ref.json = EMMA reference, EMMA 평가기로 공식 결과와
  같은 수치, LibriSpeechMix reference = 공식 목록, 오디오 digest 일치).
- 감사의 Major 7건(판정 코드가 요약 기록만 믿음, launcher 기록 미사용, acceptance의 공식 출력 미검증, launcher/driver attempt
  미개봉, 수정 트리 기록 인용)은 승인 전에 v3~v6로 고쳤고, v7은 감사 파일 판독기를 고쳤습니다. 모든 수정은 PROTOCOL.md에
  먼저 등록한 뒤 적용했고, 기준을 강화하는 방향만 있었습니다 (조작 사례 35/35 거부, negative test 전부 통과).
- binding 재확인: community, diarizen, dixtral의 scope 행·scope 항목이 `audit/REAUDIT.json`과 완전히 같고, 바뀐 것은 판정 코드
  hash뿐이라 감사자가 재확인 기록 (09:45, v7 뒤 09:55). DiCoW binding은 신규.
- fresh sample (승인된 option 1, GPU 09:12~09:25): 4개 모델 모두 저장 결과와 일치
  (`evidence/inputs/fresh-sample-check-20261130-0912.json`; DiCoW 48/48·48/48·RTTM 4/4).
- reuse: 09:43 1차는 EXIT 1(감사 파일 형식 때문에 판독기가 멈춤, 보존), v7 후 09:50 EXIT 0 (재decode 없음).
- freeze: community, diarizen, dicow, dixtral. acceptance: 254/266, **승인 범위 실패 0** (범위 밖 12건은 라운드 이전과 같은
  RAMC·MSDWild 항목). 감사자의 최종 확인 뒤 카드 문구 2곳(FC-m1, FC-m2)을 고치고 freeze·acceptance를 다시 실행: 10:04,
  254/266, 승인 범위 실패 0 (`evidence/inputs/acceptance-test-20261130-1004.json`).
- 최종 확인(감사자, `audit/reaudit-dicow/VERDICT.json` final_confirmation): Major 7건 모두 해결, binding·코드 hash·freeze·
  acceptance가 같은 코드와 증거를 가리킴, Strict PASS의 근거는 공식 트리 A/B뿐, 18.6은 점수 이전 등록, 수정 트리 roster는 실행 전
  확인용 관리 자료일 뿐 추론·순서·reference·채점에 영향 없음(코드 경로 확인), 제한사항 4개의 영향 범위 확인(LibriSpeechMix cut
  순서의 공식 트리 영향은 미검증, 카드에 공개).

## 5. GPU 사용
- 밤사이 실제 GPU 사용: 00:42~09:25 약 8.5시간 (마지막 decode 09:09, fresh sample 09:12~09:25). 어제 21:34부터 계속 사용했고,
  유휴는 driver OOM 직후 02:12~02:13 약 1분 30초뿐입니다. 동시 GPU 실행 없음 (lease 직렬화 유지).
- 남은 예상 GPU 시간: DiCoW 0. Nemotron은 사용자 조치 후 약 2시간(추정). 나머지 3개 모델은 자료가 생겨야 산정 가능.

## 6. 시스템 안정성과 오류
- 현재 부팅(2026-11-29 11:45:21) 이후 집계: CUDA OOM 4건 (AMI DiariZen driver 4개, 02:10-02:12, pyannote가 batch 32에서
  "batch_size (32) is probably too large"로 보고한 프로세스 내부 OOM, 실패 cut 64줄; 시스템 영향 없음), NVRM 경고 2줄 (어제
  16:54, big-page 할당 실패 후 기본 page로 재시도; Xid 아님), Host OOM kill 0, GPU Xid 0, kernel panic 0, 재부팅 0.
  MemAvailable 약 48-50 GiB.
  SwapFree는 밤사이 5.1 → 3.3 GiB로 점차 감소 (acceptance의 대량 파일 읽기 시기에 주로; 메모리 PSI는 낮음).
- 실행 오류: AMI DiariZen driver 4개가 02:10에 CUDA OOM (등록된 allocator 설정으로 재실행해 통과, 실패 기록 보존); 09:43 reuse
  실패 (위 4절). 그 외 실패 없음.

## 7. 사용자 또는 저자에게 필요한 최소 조치
- Nemotron: `sudo sysctl -w vm.swappiness=1` (그 뒤 메모리 gate → smoke 1회 → 통과 시 승인 범위 실행), 끝나면
  `sudo sysctl -w vm.swappiness=60`으로 복구.
- 저자 요청 4건 발송 여부 (LS-EEND, SPATEX, PhaseCoder, Nemotron; 초안 `AUTHOR_REQUESTS.md`, 발송하지 않음).
- (선택) Ego4D licence key: 승인 범위 밖 Community-1 추가 조건용.

## 8. 최종 로컬 Git commit
eafded192 (DiCoW v3.3 BASELINE READY) 및 이 보고서 커밋. 원격 push 없음.
