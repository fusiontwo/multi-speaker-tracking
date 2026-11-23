# 다중화자 연구 방향 결정 자료

**판정일 2026-11-23.** 우선 조사할 문제는 중첩 중 누락 화자의 첫 ID 공개다. 현재 방법은 실제 화자 부족을 검출하고도 거짓 ID를 더 많이 내보냈다. 최종 시스템과 논문 기여는 보류했다.

| 산출물 | 소스 | 인쇄본 |
|---|---|---|
| Research Observation Report | [관측·실패 유형·여섯 모델](research_observation_report.md) | [PDF](research_observation_report.pdf) |
| Novelty Comparison Report | [후보별 직접 선행연구](novelty_comparison_report.md) | [PDF](novelty_comparison_report.pdf) |
| Feasibility Experiment Report | [조건·검출·행동·훼손·비용](feasibility_experiment_report.md) | [PDF](feasibility_experiment_report.pdf) |
| Final Research Direction Proposal | [후보 순위·수식·시스템 설계 가설·중단 조건](final_research_direction_proposal.md) | [PDF](final_research_direction_proposal.pdf) |

| Figure | 편집·제출 | 미리보기 | 재사용 자료 |
|---|---|---|---|
| 1. 놓친 발화와 추가 ID의 결과 | [PDF](figures/01_discovery.pdf) · [SVG](figures/01_discovery.svg) | [600 dpi PNG](figures/01_discovery.png) | [영문 caption](figures/01_discovery.txt) · [수치](figures/01_discovery.csv) |
| 2. 장기 복귀에서 KEEP와 정보별 식별 | [PDF](figures/02_identity.pdf) · [SVG](figures/02_identity.svg) | [600 dpi PNG](figures/02_identity.png) | [영문 caption](figures/02_identity.txt) · [수치](figures/02_identity.csv) |
| 3. 같은 cap에서 고정·동적 정책 | [PDF](figures/03_budget.pdf) · [SVG](figures/03_budget.svg) | [600 dpi PNG](figures/03_budget.png) | [영문 caption](figures/03_budget.txt) · [수치](figures/03_budget.csv) |
| 4. 잔차 검출률과 ID 훼손 | [PDF](figures/04_residual.pdf) · [SVG](figures/04_residual.svg) | [600 dpi PNG](figures/04_residual.png) | [영문 caption](figures/04_residual.txt) · [수치](figures/04_residual.csv) |

그림은 로컬 MobiSys/MobiCom 컬렉션의 TimelyLLM Fig. 6에서 작은 다중 패널·직접 표기·패턴 구분을 참고해 실측 CSV로 새로 그렸다. [그림 생성 코드](../../experiments/research_direction/figures.py)

## 입력과 집계

원 baseline 소스·가중치·이전 점수는 최종 감사 커밋 `900789627c8a62215d7e268c641669d9ab73a668`에서 동결했다. 여섯 모델 중 Beyond DER 로컬 성능은 BLOCKED, MCA는 비적응 MC 분기만 유효하다. 새 계산은 22개 회의의 PCM, 추정 활동과 여기에 사용된 ESPnet/Kaldi 음성 embedding을 읽는다. 각 파일의 SHA, split·입력 경로, 정책 결정과 참조 채점을 따로 제공한다. SCOPE 결과는 원 보고서에서만 인용했다. [감사 결과](../../docs/final_audit/report.md) · [동결 SHA 및 입력 출처](provenance.json) · [참조를 제거한 cohort](audio_cohort.json) · [원문 서지 파일](literature_sources.csv)

- [프로토콜](protocol.md)과 [dev 보정값](calibration.json), [test를 포함한 블라인드 결정](blind_decisions.csv.gz), [참조 결합 블록](scored_blocks.csv.gz), [A/B 요약·회의 bootstrap](pilot_summary.json)
- [등록 첫 순간](birth_events.csv), [참조 event당 한 번 재채점](return_events.csv), [잔차 blind 결정](residual_blind.csv.gz), [잔차 대조 결과](residual_summary.json)
- [같은 예산의 실행 행동](budget.csv), [화자별 선택 oracle](speaker_budget.csv), [현재 호스트에서 별도 scratch 재실행 및 검산](validation.json)

## 재현

작업 디렉터리는 `own/baseline`이다. 기존 7채널 16 kHz PCM, MC·NSD 및 Kaldi 모델, 기존 측정 원장, 감사 시점의 CUDA 환경이 있는 호스트에서 실행한다. CPU probe는 Python 3.11, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.1, kaldiio 2.18.1, webrtcvad 2.0.10에서 실행했다. Dev NSD만 GPU용 환경을 쓴다. 기존 test NSD는 당시 확인된 녹음·checkpoint digest를 대조해 재사용한다. 아래 명령은 별도 scratch에 새 출력만 만든다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export DIRECTION_RESULTS="$(mktemp -d /dev/shm/direction-replay-XXXXXX)"
feature_cache="$(mktemp -d /dev/shm/direction-features-XXXXXX)"
.venv/bin/python -m experiments.research_direction.common
.venv-gpu/bin/python -m experiments.research_direction.prepare
.venv/bin/python -m experiments.research_direction.features --cache "$feature_cache"
.venv/bin/python -m experiments.research_direction.decisions dev --cache "$feature_cache"
.venv/bin/python -m experiments.research_direction.score calibrate
.venv/bin/python -m experiments.research_direction.decisions blind --cache "$feature_cache"
.venv/bin/python -m experiments.research_direction.score evaluate
.venv/bin/python -m experiments.research_direction.residual --cache "$feature_cache"
.venv/bin/python -m experiments.research_direction.budget
.venv/bin/python -m experiments.research_direction.speaker_budget
.venv/bin/python -m experiments.research_direction.diagnostics
.venv/bin/python -m experiments.research_direction.figures
```

원본 결과와 새 재생성 결과를 비교할 때는 `DIRECTION_RESULTS`를 해제하고 아래 검산을 실행한다. 실행 시간은 재현 허용오차 대상이며 점수·행동에 영향을 미치는지 따로 확인한다. 결과의 공개판은 음성으로부터 만든 compact CSV/JSON과 그림으로 구성된다. 임시 x-vector·PCM을 새 데이터셋으로 배포하지 않는다.

```bash
replay_dir="$DIRECTION_RESULTS"
unset DIRECTION_RESULTS
.venv/bin/python -m experiments.research_direction.verify --replay "$replay_dir"
python -m experiments.research_direction.render
```
