# 6종 Baseline 논문 비교 기준

본편에서 SpatialNet-Small은 제공된 발화 경계에서의 7채널 LibriCSS 인식, MCA-DCF-DS 로컬 MC 분기는 추정 RTTM 기반 NOTSOFAR 회의 전사에 사용한다. 두 태스크는 입력 구간과 채점 단위가 다르다. 최종 [판정표 CSV](../results/tables/paper_baseline_qualification.csv)에 모델별 가중치 경로, SHA-256, 재현 명령, 종단 추론 범위, 실측 결과와 원문 차이를 기록했다.

| 등급 | 모델 | 비교가 성립하는 조건 |
|---|---|---|
| A | SpatialNet-Small, 10,000 updates | 원음과 분리음에 동일한 발화 경계와 ASR. 본편은 파형 에너지로 스트림 선택. 전사 기반 선택은 Oracle 표 열에만 사용 |
| A | MCA-DCF-DS, 로컬 MC 분기 | 회의 전체, 물리 어레이 하나, 동일 추정 화자·RTTM 구간·Whisper Large-v3·tcpWER |
| B | PATSE | 실제 측정된 목표 방향이 제공된 추출. 기존 LOCATA 녹음과 소스 지연 규칙 |
| B | PhaseCoder | 공식 공간 인코더. 동일 채널 순서·기하·등록 조건에서 정량 특징 비교 |
| B | ArrayDPS | 공식 prior. 입력 구간·화자 수·채널·샘플 수와 선택 규칙을 명시한 분리 실험 |
| C | Beyond DER, 로컬 TA | 학습 가중치와 종단 추론은 검증됨. 로컬 데이터로 학습한 분할·화자 수 진단 자료. 원 논문의 사전학습 부재와 기존 시험 진단 이력을 함께 표시 |

## 보고서와 채점 원자료

- [Evaluation Report](../results/observations/paper_qualification_evaluation_report.pdf) · [Research Observation Report](../results/observations/paper_qualification_research_observation_report.pdf)
- [SpatialNet의 원음·두 체크포인트·Oracle별 WER 및 I/D/S](../results/tables/paper_spatialnet_wer.csv) · [시험 발화별 정답·원음 전사·편집 수·선택 결정](../results/metrics/paper_qualification/spatialnet/test/paired.jsonl)
- [MCA 회의별 분모·I/D/S·화자 누락·중복](../results/tables/paper_mca_meetings.csv) · [네 신규 독립 회의와 기존 독립 회의를 구분한 집계](../results/metrics/paper_qualification/mca/scores.json)
- [A–E 검증 범위와 근거](../results/tables/paper_observation_scope.csv) · [6종의 4개 코퍼스 적합성 기록](../results/tables/active_baseline_datasets.csv)
- [논문 Figure와 영문 Caption](../results/figures/paper_qualification) · [산출물 SHA-256](../results/logs/paper_qualification_delivery.json)

## 동일 조건 재실행

프로젝트 루트에서 실행한다. 기존 실험과 원본 음원은 읽기 전용 입력으로 사용한다. SpatialNet은 기존 가중치로만 추론하며, 완료한 배치의 발화 키와 동결 설정을 확인해 이어간다. 자체 ASR 모델과 그래프가 설치된 메모리 파일시스템 경로는 `/dev/shm/multispeaker_libricss_asr/AM`이다. 재부팅 후 복원 방법과 원본 아카이브는 [원 인식기 환경](original_asr_followup.md)에 있다. 다음 명령은 별도의 가중치를 생성하지 않는다.

```bash
.venv-gpu/bin/python -u -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("experiments.spatialnet_paper_streams",run_name="__main__")'
.venv/bin/python -m experiments.mca_paper_cohort freeze
.venv-gpu/bin/python -m experiments.mca_paper_cohort run
.venv/bin/python -m scripts.paper_qualification
.venv/bin/python -m pytest -q tests/test_paper_qualification.py
```

고정한 MCA 원 체크포인트와 소스 파일 해시는 [기존 동결 기록](../results/metrics/baseline_qualification/mca_final/frozen.json)에 있다. [추가 회의 사전 선정](../results/metrics/paper_qualification/mca/cohort.json)은 동일한 적격 집합·해시 순서에서 다음 네 회의를 사용했다. 개발·디버깅 회의와 최초 독립 시험을 집계에서 구분했다. 해시와 세션 배정 기록은 해당 MCA 분기의 미사용 여부를 판정한다. 다른 연구가 해당 음원을 사용했을 수 있다.

SpatialNet의 발화별 선택기는 각 출력 파형의 제곱합을 계산하고 동률일 때 슬롯 0을 사용한다. 정답 전사·화자 ID·타임라인은 선택 함수의 입력에 없다. 두 스트림 인식은 사후 Oracle 비교를 위한 것이다. 개발셋에서 이미 사용한 LM weight 15, insertion penalty 0.5를 고정했다. 모형·원본·전사기 출처는 [계획](../results/metrics/paper_qualification/spatialnet/plan.json), 개발 결과는 [시험 전 동결 기록](../results/metrics/paper_qualification/spatialnet/dev_frozen.json)에 있다. 개발/시험 녹음의 상위 세션은 겹치지 않는다. 공식 발화 소스 중 일부가 반복 재생되어 소스가 겹치지 않는 부분집합 결과를 함께 제공한다. 더 엄격한 민감도 분석은 2,100회 가중치로 앞서 검토한 216발화도 제외한다. 다른 이전 모델과 원음은 전체 시험에서 평가한 이력이 있다.

MCA의 화자 누락은 추정 활동 트랙과 양의 중첩으로 매칭되지 않은 정답 화자 수로 정의한다. 올바른 단어가 전혀 없는 정답 화자 수도 ASR 편집 정렬에서 별도로 집계한다. 화자 간 중복은 서로 다른 출력 ID에서 같은 정규화 단어의 추정 구간이 양의 길이만큼 겹치는 쌍이다. 중복쌍 수, 그에 참여한 삽입 단어 수, 전체 삽입 수는 분모가 다르다.

Figure는 [기존 참고 Figure 전수 검토](../results/reference_review/individual_design_review.csv)와 실제 참고 이미지의 소형 패널 구성, 짧은 축 제목, 직접 표식, 공통 범례를 반영했다. 점 추정치는 발화 또는 회의 수가 아닌 정답 단어 수로 가중한 집계이며, 회의 단순평균을 함께 표시한 열에는 macro를 명시했다.
