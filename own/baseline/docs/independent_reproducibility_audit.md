# 6개 다중화자 Baseline 독립 감사

[최종 보고서 PDF](../results/observations/independent_reproducibility_audit.pdf) · [모델별 네 가지 판정](../results/tables/independent_qualification.csv) · [오류 수정 전후 비교](../results/tables/independent_corrections.csv) · [원문 수식, 구현 함수, 행 번호, 실제 경로](../results/tables/independent_paper_to_code.csv) · [원문 파일 해시 및 공식 소스 커밋](../results/metrics/independent_audit/primary_sources.json) · [가중치, 환경 및 실행 증거](../results/metrics/independent_audit/receipt.json)

## 재실행

프로젝트의 `own/baseline` 디렉터리에서 아래 명령을 실행한다. 새 결과 디렉터리에서 시작하면 SpatialNet은 4,479개 시험 발화의 두 출력을 다시 추론하고 Kaldi로 전사한다. 동일한 디렉터리에서는 완료된 배치를 원래 기록과 대조하고 이어서 실행한다. ASR의 대형 중간 격자는 배치마다 전용 임시 디렉터리를 만들어 RAM 파일시스템에서 처리한다. 원 자료와 동결된 가중치는 읽기 전용 입력이다.

```bash
export INDEPENDENT_AUDIT_DIR="$(mktemp -d /dev/shm/baseline-audit.XXXXXXXX)"
bash scripts/independent_audit.sh beyond
bash scripts/independent_audit.sh equations
bash scripts/independent_audit.sh mca
bash scripts/independent_audit.sh patse
bash scripts/independent_audit.sh phase
bash scripts/independent_audit.sh array
bash scripts/independent_audit.sh array-meetings
bash scripts/independent_audit.sh spatial
bash scripts/independent_audit.sh rescore
bash scripts/independent_audit.sh tests
```

필요한 기존 환경은 PyTorch 및 Kaldi용 `.venv-gpu`, 공통 채점용 `.venv`, 공식 JAX용 `.venv-phasecoder`다. 표와 PDF의 제출본은 저장소의 보존 결과를 사용한다. `unset INDEPENDENT_AUDIT_DIR` 후 `bash scripts/independent_audit.sh report`로 재생성할 수 있다. `bash scripts/independent_audit.sh verify`는 모든 최종 가중치·설정·감사 결과의 SHA-256을 다시 검산한다. 원본 모델을 훈련할 필요는 없다. 가중치와 평가 음원은 공개 Git 소스만 체크아웃해도 자동으로 내려오는 자료가 아니다. 정확한 입력 경로와 SHA-256은 receipt와 각 평가의 protocol에 있다. 별도 호스트에서는 원래 WAV의 채널 순서, 표본 시계, LibriCSS 공개 ASR 자산과 Kaldi 바이너리도 일치시켜야 한다.

## 변경 사항 및 적용 범위

- Beyond DER의 Eq. 3–9 경로는 튜플 PIT 배정을 받으면 1차원 existence logits에 다차원 인덱싱을 시도했다. 배정을 명시적인 슬롯 목록으로 정규화했다. 실제 동결 모델의 기존 학습 호출은 목록을 전달했다. 실험 결과의 화자 수 편향은 별도로 검증했다.
- Beyond DER의 표준 `paper_finetune` 진입점은 한 옵티마이저 스텝에서 각 녹음마다 별도 BN 통계를 갱신했다. 이제 각 녹음의 유효 프레임을 합친 배치 통계를 사용하고 배치 평균 로스를 한 번 역전파한다. 패딩된 프레임이 통계에 유입되지 않는다. `local_supplemental`은 과거 학습 규칙을 재생할 수 있고 `--batch-statistics simultaneous`도 지원한다. 기존 모델을 재현할 때의 원본 코드 스냅숏은 `ffc78373f1d2dd3eaa7591e09e547a3837b5437c`이다. 출처가 검증된 80,000시간 공통 사전학습 가중치는 확보되지 않았다.
- PhaseCoder 공개 체크포인트는 이 환경의 저자 Orbax 로더 단독으로 열리지 않았다. 임시 디렉터리에 공식 모델의 트리 메타데이터만 보완한 뒤 저자 로더를 실제 실행했고 원래 저장소의 가중치 95개와 네 출력 모두 로컬 복원과 정확히 일치했다.
- PhaseCoder 공식 모델은 시간 우선으로 펼친 오디오 패치에 마이크 좌표를 마이크 우선 순서로 더한다. 공개 가중치 비교에는 기존 `release`를 사용한다. 좌표가 각 패치의 물리 마이크와 일치하도록 한 `paper_frame_major`는 별도 진단 모드이며, 같은 가중치로 바꾸면 정확도가 하락했다. 기존 가중치의 학습 시 구현은 공개 자료만으로 확인할 수 없다.
- ArrayDPS의 로컬 어댑터가 prior 파라미터의 gradient를 꺼서 저자 프로그램의 첫 guidance부터 출력이 달라졌다. 기본 공개 레시피에서 저자 파라미터 그래프를 복구했다. 이전 결과는 `--legacy-frozen-prior`로 재생할 수 있다. 36개 실제 구간 재평가는 기존에 등록된 구간과 동일한 ASR로 실행한다.
- MCA-DCF-DS 시험 점수는 추정 RTTM으로 평가한 로컬 MC 분기에 한정한다. 독립 RTM과 완전한 저자 KD 학습 계보는 확인되지 않았다. PATSE 결과에는 목표 방위, ArrayDPS의 통제 분리 평가에는 음원 수 2가 주어진다. 이 입력 조건은 향후 비교에도 동일하게 적용해야 한다.

전체 CPU 회귀 실행에서 PhaseCoder 입력 검증보다 먼저 추론 객체에 접근하는 문제가 드러났다. 입력 시계·좌표를 먼저 검증하도록 순서를 복구했다. ArrayDPS도 CPU에서 회귀 테스트를 수집할 수 있도록 CUDA 실행용 설정 의존성을 CLI 진입 시 로드한다. 두 변경 후 CPU 테스트와 별도 JAX 테스트를 통과했고, PhaseCoder 네 출력 및 물리 채점 결과 파일의 바이트 일치도 재확인했다.

[전체 회귀 실행](../results/logs/independent_full_regression_checked.log) · [별도 CUDA/JAX 회귀 실행](../results/logs/independent_regression_v3.log) · [PhaseCoder 출력 재검산](../results/logs/independent_phase_final.log)

[원음부터 재실행한 각 모델의 결과](../results/metrics/independent_audit/) · [채점부터 독립 재실행한 기존 실제 녹음 결과](../results/metrics/independent_audit/real_rescores.json) · [실행 명령](../scripts/independent_audit.sh)
