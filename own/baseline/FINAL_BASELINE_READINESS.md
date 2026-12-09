# 최종 baseline 연구 투입 범위

2026년 12월 8일의 126개 등록 조건 중 **Strict 35개, Practical 69개**를 완료로 동결했다. Practical은 Strict를 포함하므로 새로 종결한 조건은 34개다. 8개 모델 모두 아래에 지정한 공개 inference 용도로 사용할 수 있다. 독립 학습까지 포함한 필수 구현은 6/8, 기존 승인 범위의 Strict READY는 4/8이다. [판정 정책](PRACTICAL_REPRODUCTION_POLICY.md) · [조건별 수치·실행 근거](PRACTICAL_REPRODUCTION_LEDGER.csv)

| 모델 | Strict PASS | Practical PASS | 필수 구현 완료 | 연구 투입 가능 범위 | 추가 작업 | 실제 미해결 문제 |
|---|---:|---:|---|---|---|---|
| Community-1 | 6/12 | 7/12 | 완료 | 공개 단일채널 diarization, 8월 판본 MSDWild 포함 | 외부 자료 | RAMC 공식 RTTM/UEM, 접근 제한 데이터 |
| DiariZen | 10/16 | 12/16 | 완료 | 2·4화자 powerset, AISHELL-4 포함 | 외부 자료 | RAMC 참조·채점 구간, DIHARD3 접근 |
| DiCoW v3.3 | 16/20 | **20/20** | 완료 | 등록 oracle·estimated 화자별 ASR | 종결 | 등록 조건 없음 |
| Dixtral_QA | 3/10 | 4/10 | 완료 | LibriSpeechMix와 AMI SDM oracle cpWER | 내부·외부 | NOTSOFAR-1 decoder 반복, Mixer 6 및 공식 QA·요약 평가 |
| Nemotron-3 | 0/32 | 16/32 | 완료 | 원본 NOTSOFAR-1 SC 및 16 GB 호환 streaming RTTM | 외부 자료·장비 | AliMeeting Near/NOTSOFAR MHM 믹스, 비공개 음성, 일부 카드 세부 지표 |
| LS-EEND | 0/17 | 2/17 | 완료 | AMI 일반 eval/dev, 8 kHz offline·streaming RTTM | 내부·외부 | Oracle SAD 2조건의 DER, 제한 음성과 원본 모의 혼합 |
| SPATEX | 0/12 | 8/12 | 부분 | 공개 variable-array epoch 85, 4채널 입력 포함 | 내부·외부 | fixed-4 학습의 독립 방향·quiet-target 일반화, 공식 97.pt |
| PhaseCoder | 0/7 | 0/7 | 부분 | 공개 6M의 3–8채널 방위 및 무출력 inference | 내부·외부 | 6M 공식 채점, 1.5M G4, Gemma 거리 추정·공식 평가 |
| **전체** | **35/126** | **69/126** | **6/8** | **8/8, 지정 범위** | **5개 내부 문제군** | **Gemma 24셀은 별도** |

## 수치의 분모

| 집계 | 조건 수 | 해석 |
|---|---:|---|
| 논문 표 핵심 지표 재현 | 58/106 | 원래 126조건 중 논문 표에서 직접 주장한 조건 106개. 전체 등록 분모 기준 58/126 |
| 공개 카드 전용 대표 조건 재현 | 11/20 | Community-1 7개, Nemotron 0.64초 4개. 58개와 합해 69개 |
| 전체 split 실측이 있는 조건 | 88/126 | 현재 평가 판본 기준 A/B 양쪽 84, 단독 4. 참조나 프로토콜이 보류된 실측도 포함 |
| 전혀 미측정 | 38/126 | 공식 자산 또는 접근 부재 |
| Practical 통과 | 69 | Strict 35 포함 |
| 수치 통과, 중요 절차 미확인 | 10 | RAMC 2, Nemotron 믹스 8 |
| 공개 inference 연구 가능, 공식 점수 미승인 | 4 | PhaseCoder 6M의 RSL·LOCATA. 현재 비교의 핵심 지표도 범위 밖 |
| 절차 확인, 수치 실패 | 3 | LS-EEND Oracle SAD eval/dev와 Dixtral NOTSOFAR-1 |
| BLOCKED | 40 | 미측정 38 및 대체 참조·집계로만 측정한 2개(DiariZen RAMC 2화자, Dixtral 요약) |
| 외부 자료가 공식 판정을 제한하는 조건 | 54/126 | 위 BLOCKED 40, 수치만 통과한 10, 6M 4. fixed-4·1.5M에는 별도 내부 학습 실패도 있음 |

전체 283지표의 역할은 논문 핵심 155, release benchmark 20, 카드 부가 108이다. Nemotron은 원장을 합쳐 24개 공개 조건의 전체 DER 양쪽 값이 Practical 공차 안에 있다. 이 중 8개는 원래 입력 믹스를 확인할 수 없어 보류했다. 16 GB 호환 경로의 AMI·AliMeeting 전체를 원본 최대 CUDA 배치 검증으로 집계하지 않았다. 원본 CUDA의 NOTSOFAR-1 SC·MHM 8조건과 동일 입력 호환 대조를 재사용했다. [CUDA 실행 근거](audit/resolution-20261207/nemo-vram.json)

## 이번에 종결한 범위

- DiCoW는 Libri3Mix 3,000회 세션의 독립 재채점과 NOTSOFAR-1 160개 녹음의 화자별 전사를 사용했다. 동일 입력·점수에서 관찰된 배치 의존성은 기록했다. NOTSOFAR-1 oracle 15.899720%와 발표 16.0%의 차이는 0.100280%p다. [Libri3Mix 근거](audit/completion-20261203/dicow/adjudication.md) · [NOTSOFAR-1 근거](audit/completion-20261203/dicow/nsf-decisions.json)
- Community-1 MSDWild는 8월 공개판을 명시하여 490개 few.val의 22.846463%를 승인했다. 원래 비교 판본은 A/B 모두 23.416193%였다. 논문 당시 revision은 미확인이다. DiariZen AISHELL-4는 SoX repeatable mono에서 20개 녹음씩 2화자·4화자 모두 설치 간 RTTM이 일치했다. 발표 9.8%와 10.1%에 대해 9.939412%, 10.049998%다. [8월 판본 근거](audit/completion-20261203/community/august-score.json) · [SoX 근거](audit/resolution-20261207/diarizen-repeatable.json)
- LS-EEND 일반 AMI는 20.992594%, 21.451234%로 종결했다. Dixtral AMI SDM은 한쪽 전체 실행 19.685118%와 원본 재생·채점 증거로 종결했다. SPATEX는 3,500장면의 기존 결과를 재사용했다. 공차가 이미 있던 19지표가 모두 충족되었고 matched SI-SNRi는 14.230959 dB였다. [AMI 전수 채점](audit/resolution-20261207/lseend-oracle.json) · [Dixtral](audit/dixtral-meeting-followup/asr-results.json) · [SPATEX 공개 평가](research_baseline/paper_faithful/spatex_official_20261202.csv)
- 공통 입력 처리의 실제 오류 **1건**을 수정했다. PhaseCoder에서 float WAV의 UMA16 채널을 선택할 때 유효한 진폭이 잘렸다. LS-EEND에는 공식 Oracle SAD를 명시적으로 실행할 수 있는 공통 경로 **1개**를 추가했다. 여전히 공차 밖인 공식 성능과 실패한 진단 분기는 해결 건수에서 제외했다. [새 파형 및 전수 마스크 검증](audit/practical-20261208/audio-verification.json)
- Gemma 로컬 SFT는 Adam 11,000/11,000에서 완료했다. 2,000 이후 실제 9,000 update와 학습 시간 17.906 GPU-h를 확인했다. 최종 등록 G3는 8/8이며 공간 위치를 맞바꾼 개발 거리 질문은 0/3이다. 로컬 4,096문항·24/24셀의 자유 생성과 독립 채점을 완료했다. 저자 공식 평가는 **0/24**다. [로컬 지표와 분모](audit/sprint-20261208/gemma-terminal/REPORT.md) [최종 등록 판정](audit/final-20261206/gemma/original-g3-11000/g3-verdict.json) · [실제 Adam과 과제별 표본](audit/sprint-20261208/gemma-terminal/optimizer.json) · [Gemma 공식 24셀](FINAL_GEMMA_METRICS.csv)
