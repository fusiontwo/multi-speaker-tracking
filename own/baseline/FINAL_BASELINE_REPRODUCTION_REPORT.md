# 베이스라인 재현 결과

## 2026년 12월 8–9일 스프린트

Practical 69/126, Strict 35/126, 전체 split 실측 88/126, 공개 inference 8/8, 필수 구현 6/8이다. Gemma 로컬 SFT가 Adam 11,000을 저장했고 8개 독립 장면의 등록 G3는 3/8에서 8/8로 올랐다. 2,000 이후 9,000 update의 학습 시간은 17.906 GPU-h였다. 마지막 단계에서 실제 두 화자가 있는 T1 개발 30장면의 방위는 42/60, 공간 입력 제거 시 1/60이었다. 여섯 위치 필드의 동시 일치는 0/30이다. 동일한 두 발화의 위치만 교환한 T4의 양방향 전사 선호는 3/4쌍, T2 거리 순서 선호는 0/3쌍이다. 저자 공식 Gemma 평가는 0/24다. Small 평가와 SPATEX fixed-4의 학습·재개 오류를 수정했으며 두 모델의 독립 일반화는 미달이다. Dixtral Plaza 원음 음량을 바꾼 대조에서 오류 3,711개가 감소했으며 원본 cpWER는 25.677269%다. [모델별 결과·체크포인트·잔여 의존성](audit/sprint-20261208/REPORT.md)

Gemma 로컬 재구성 평가에서 Synthetic·RSL 각 2,048문항, 24/24개 지표를 두 채점기로 실측했다. T1 방위 MAE는 7.45°·33.29°, T2 정확도는 80.08%·77.73%였다. RSL2019의 원음으로 사용한 RSR2015 원문을 확보하고 실제 파형으로 문장 ID 한 건을 수정했다. 같은 RSL 응답의 T3·T4 평균 WER는 48.57%·79.99%에서 43.45%·74.71%가 됐다. [전체 로컬 평가 결과](audit/sprint-20261208/gemma-terminal/REPORT.md) · [참조별 독립 채점](audit/sprint-20261208/rsl-published-scores.json)

SPATEX fixed-4는 같은 학습 파형 64개로 기존·수정 CUDA 경로가 각각 Adam 750→758을 저장했다. 독립 개발 작은 화자는 모두 0/32였고 등록 G3는 기존 7/16이다. Dixtral은 두 원래 배치에서 다섯 번째 음향 창의 decoder 입력 375개를 교환해 원본 Plaza의 반복이 사라지는 구간을 확인했다. 독립 구현의 새로운 Practical PASS는 0건이다. [SPATEX의 실제 update와 개발 결과](audit/sprint-20261208/spatex-amp-continuation.json) · [Dixtral의 두 마이크 원본과 개입 결과](audit/sprint-20261208/dixtral-encoder-exchange.json)

## 2026년 12월 7일 검증 상태

| 모델 | 08:38 Strict PASS | 신규 | 검증 후 Strict PASS | 필수 구성요소 | 이번에 확인한 결과 | 남은 문제 |
|---|---:|---:|---:|---|---|---|
| Community-1 | 6/12 | 0 | 6/12 | 완료 | MSDWild 490개 중 실제 분할이 달랐던 259/259개를 VBx 슬롯 처리 교체로 복원. DER 차이 0.569730%p 전부 설명 | 논문 당시 pipeline revision과 RAMC RTTM·UEM |
| DiariZen | 10/16 | 0 | 10/16 | 완료 | 역사적 PCM을 재입력해 두 모델의 대표 회의 RTTM 4/4 복원. 4화자 동일 PCM 20회의 전 단계·RTTM·pooled DER 비교 완료 | 논문 당시 PCM 및 AISHELL-4 DER 차이 |
| DiCoW v3.3 | 16/20 | 0 | 16/20 | 완료 | Plaza에서 decoder 연산 단위와 마지막 창의 실제 유효 길이를 통제해 594토큰·55개 구간 전체 일치. 독립 개발 음성 2개에서 패딩 차이 제거. 양 설치에서 160회의 oracle·estimated 전체 재채점 | 논문 batch 명세와 NOTSOFAR-1 oracle 공차 초과 |
| Dixtral_QA | 3/10 | 0 | 3/10 | 완료 | 읽기 전용 원본 가중치 복구. 원본 decoder token 47에서 최초 11-token 주기 확인 | 원음 반복과 요약 마이크·QA judge 프로토콜 |
| Nemotron-3 | 0/32 | 0 | 0/32 | 완료 | AMI SDM 16회의 두 설치 간 화자 활동 차이를 704.19초에서 0.03초로 줄임. NOTSOFAR-1 SC·MHM 8조건에서 두 설치의 원본 배치 실행을 검산 | 논문 DER와 AMI·AliMeeting 최대 묶음의 원본 CUDA 출력 |
| LS-EEND | 0/17 | 0 | 0/17 | 완료 | 34회의 raw·oracle 오류 성분 재채점. 두 AMI 개발 회의에서 CPU·CUDA decoder 활동 판정 10,000/10,000 일치. 공통 recurrent CLI의 49분 32초 출력이 원본 1,250구간과 바이트 일치 | AMI raw·oracle 4조건의 논문값과 해당 저자 입력·설정 |
| SPATEX | 0/12 | 0 | 0/12 | 부분 | 공개 3,500장면에서 FP32 배치 간 dITD lag 차이 1,171쌍에서 0쌍. fixed-4의 무음 감독·분석식 지연 교정 | fixed-4 독립 방향 전환, 저자 97.pt, variable 논문 평가 명세 |
| PhaseCoder | 0/7 | 0 | 0/7 | 부분 | 중심 좌표 NaN, 선택된 optimizer 소실, 무음 감독 및 평행이동한 배열의 직접파 지연 수정. Gemma 질문·sampler 교정 및 32개 개발 장면 자유 생성 | 1.5M 임의 배열·잔향 일반화, 6M frame 명단·분모, Gemma SFT·공식 24셀 |

공개 inference 8/8, 필수 구현 6/8, 승인 범위 Strict READY 4/8, 논문 전체 Strict 완료 0/8이다. 126개 중 35개, 승인 조건 35개 중 27개가 Strict PASS다. 사후 결정을 제외하면 각각 29/126과 21/35다. 동일 물리 호스트에서 두 소프트웨어 설치의 기존 출력 70건을 다시 채점해 기존 PASS 35건을 확인했다. 데이터·모델·학습 결함 10종, 공통 inference 입력 검증 결함 1종, 로컬 채점 결함 3종을 수정하고 각각 실패의 소실을 검증했다. 공식 Gemma 추가 평가 완료는 0/24다. 외부 의존성은 19개 요청 묶음, 내부 잔여 조사는 10개 작업 단위다. Community-1 두 공개판의 분할 차이 원인 1건을 추가로 규명했다.

동결 인수 패키지의 승인 검사는 223/223, 범위 밖 검사는 33/43으로 전체 256/266이었다. 12월 3일과 266개 항목의 판정이 모두 같았다. 범위 밖 10개 중 6개는 RAMC 참조 출처, 4개는 Community-1의 MSDWild·RAMC 재채점이었다. 검증기의 고장 주입 대조 73개도 모두 검출했다. [항목별 결과](evidence/inputs/acceptance-test-20261207-1710.json) · [이전 검사와 차이](audit/resolution-20261207/package-acceptance.json)

[126개 개별 조건·가중치·명령](FINAL_REPRODUCTION_LEDGER.csv) · [Gemma 24셀](FINAL_GEMMA_METRICS.csv) · [수정·개입·회귀 증거](ROOT_CAUSE_RESOLUTION.md) · [모델별 연구 사용 범위](FINAL_MODEL_READINESS.md) · [외부 의존성](BLOCKED.md) · [설치·재개·평가 명령](REPRODUCE.md)


SPATEX 개발에서 두 화자의 끝단 마이크 직접파 lag가 다른 quiet-target 요청은 30개였다. 공개 epoch 85는 30/30을 맞혔고, 고정 배열 두 Adam 3,400 분기는 각각 1/30이었다. 같은 lag인 두 요청은 세 모델 모두 0/2였다. [실제 RIR과 추출 결과](audit/resolution-20261207/spatex-linear-array.json)

### 독립 학습 경로

| 경로 | 마지막 검증 지점 | 개발 결과와 논문 재현 상태 |
|---|---|---|
| SPATEX fixed-4 single-target | Adam 3,400 | 독립 방향 전환 4/48, quiet-target 1/32 |
| SPATEX paired / activity-corrected paired | 각각 Adam 3,400 | 각각 11/48·6/32, 4/48·2/32 |
| SPATEX single-target, 매 update 새 발화 | Adam 3,096에서 304회 재개, 최종 3,400 | 같은 조건에서 5/48·0/32. G3 기록 7/16, 등록 기준 12/16. 공식 학습으로 인정한 update 0/125,000 |
| SPATEX single-target, 매 update 새 발화와 방 | Adam 3,096에서 304회 재개, 최종 3,400 | 방향 전환 7/48, quiet-target 1/32. 음량이 다른 32장면 중 31개에서 두 방향 모두 큰 화자를 선택 |
| SPATEX single-target, 매 update 새 발화·방·방위 | Adam 3,096에서 독립 재개, 최종 3,400 | 훈련 방위 360개. 같은 개발 장면에서 방향 전환 3/48, quiet-target 0/32 |
| PhaseCoder 1.5M 회전 | Adam 98,656 | 알려진 배열 MAE 12.39°, Acc@10 92.97%. 새 회전각 18.55°, 83.01% |
| PhaseCoder 1.5M 임의 배열 전환 | 붕괴한 Adam 122,656 | 독립 512개 모두 +130°. G4 미통과. 논문 학습으로 인정한 update 0/700,000 |
| PhaseCoder 1.5M 무음 정답 교정 대조 | 정상 98,656에서 출발, Adam 102,656 | 독립 512개 원본·교정 모두 단일 class 5, MAE 94.29°, Acc@10 3.52%. 첫 단일 클래스 배치는 2,503에서 2,506으로 이동 |
| Gemma T1-first | Adam 2,000 저장, 독립 평가 Adam 2,000. optimizer·sampler·RNG 보존 | 개발 dry T1–T4 자유 생성 4/4·0/4·3/4·0/4. 전체 개발 32장면 중 위치 여섯 필드가 모두 맞은 사례는 무음 1/1, 유성 0/31 |
| Gemma mixed-task | Adam 133 | T1-first와 분리해 보존 |

SPATEX 전체 공식 규모의 훈련만 약 326 GPU시간으로 추정했다. PhaseCoder 전체 경로의 25.52 GPU시간은 로컬 부분 RIR 스트림 처리량을 외삽한 값이다. Gemma 2,000에서 최근 50회 저장 포함 중앙값은 9.885초/update였다. 같은 처리량에서 단계 2,000까지 0.00, 로컬 11,000까지 24.71 GPU시간이 필요하다. [분기별 근거와 실행 명령](REPRODUCE.md)

<!-- validated-long-runs -->
### 완료된 전체 평가와 등록 대조

- SPATEX GPU FP32 3,500장면에서 단일·배치 추론의 GCC-PHAT lag가 다른 마이크 쌍은 원본 1,171개, DC/Nyquist 교정 후 0개였다. [실행 증빙](audit/resolution-20261207/spatex-inverse-scores.json)
- SPATEX GPU AMP 3,500장면에서 단일·배치 추론의 GCC-PHAT lag가 다른 마이크 쌍은 원본 1,169개, DC/Nyquist 교정 후 22개였다. [실행 증빙](audit/resolution-20261207/spatex-inverse-scores.json)
- SPATEX 훈련 고정 파형에서 실제 방위와 거울 방위 입력의 quiet-target 성공은 fixed-4 32/32·6/32, 공개 epoch 85 32/32·32/32였다. 실제 방위의 CPU FP32 두 목표 선택이 기존 GPU AMP와 모두 같은 요청은 모델별 32/32·32/32였다. [실행 증빙](audit/resolution-20261207/spatex-mirror-cues/complete.json)
- SPATEX 개발 고정 파형에서 실제 방위와 거울 방위 입력의 quiet-target 성공은 fixed-4 1/32·4/32, 공개 epoch 85 30/32·30/32였다. 실제 방위의 CPU FP32 두 목표 선택이 기존 GPU AMP와 모두 같은 요청은 모델별 32/32·32/32였다. [실행 증빙](audit/resolution-20261207/spatex-mirror-cues/complete.json)
- AMP 교정 후 남은 22쌍 중 스펙트럼을 따르는 쌍은 22개, 역변환 배치 크기를 따르는 쌍은 0개였다. [실행 증빙](audit/resolution-20261207/spatex-amp-cross/complete.json)
- DiariZen v2 동일 PCM 20회의 RTTM 바이트 일치는 20/20, 두 설치의 pooled DER는 10.05004196%와 10.05004196%였다. [실행 증빙](audit/diarizen-v2-followup/full-meeting/complete.json)
- 같은 PCM에서 powerset argmax 차이는 2/22,741,937개 창 내부 프레임(중첩 포함)이었다. 20개 회의 중 embedding 바이트가 같은 회의는 19개, 활성 슬롯의 화자 분할이 같은 회의는 20개였다. 회의별 중간 배열 비교는 각 녹음의 stages.json에 있다. [실행 증빙](audit/diarizen-v2-followup/full-meeting/per-record.tsv)
- diarizen의 repeatable SoX 20회의 두 설치 DER는 9.939412477943140%와 9.939412477943140%, 바이트 일치 RTTM은 20/20이었다. [실행 증빙](audit/resolution-20261207/diarizen-repeatable.json)
- diarizen-v2의 repeatable SoX 20회의 두 설치 DER는 10.049998346158581%와 10.049998346158581%, 바이트 일치 RTTM은 20/20이었다. [실행 증빙](audit/resolution-20261207/diarizen-repeatable.json)
- DiariZen 과거 PCM 재주입 후 원래 화자 분할을 복원한 회의 수는 diarizen/A 20/20, diarizen/B 20/20, diarizen-v2/A 20/20, diarizen-v2/B 20/20였다. [실행 증빙](audit/resolution-20261207/diarizen-cross/complete.json)
- Community-1 MSDWild 화자 분할이 바뀐 259개 녹음 중 clustering 교차 적용 후 8월 판본의 분할이 복원된 녹음은 259개였다. [실행 증빙](audit/resolution-20261207/community-cross/complete.json)
- SPATEX의 발화·방위·학습량을 맞춘 Adam 3,400에서 같은 방을 쓰면 개발 방향 전환 5/48, quiet-target 0/32였고, 방·RIR을 새로 뽑으면 7/48, 1/32였다. [실행 증빙](audit/resolution-20261207/spatex-room-resampling/dev-304.json)
- 새 방 학습 분기의 −9/0/+9 dB 개발 장면에서 두 방위가 모두 맞은 수는 각각 0/16, 6/16, 1/16이었다. 음량이 다른 32개 장면 중 31개에서 두 방향 요청 모두 더 큰 화자를 선택했다. [실행 증빙](audit/resolution-20261207/spatex-room-resampling/dev-304.json)
- 같은 방·음원·음량의 Adam 3,400 대조에서 훈련 방위를 새로 뽑아 360개 방위를 사용했다. 개발 방향 전환은 고정 방위 7/48, 새 방위 3/48이고 quiet-target은 각각 1/32, 0/32였다. [실행 증빙](audit/resolution-20261207/spatex-direction-resampling/dev-304.json)
- PhaseCoder Adam 102,656에서 무음 입력 16개의 정답을 교정한 뒤 독립 512개 Acc@10은 3.515625%였고, 방위 클래스 1종을 출력했다. [실행 증빙](audit/resolution-20261207/phase-carry-silence.json)
- Gemma Adam 1,071에서 기존 160토큰 안에 종료한 개발 응답은 59/64개였다. 나머지 중 논문의 1,024토큰 안에 종료한 응답은 0개였다. [실행 증빙](audit/resolution-20261207/gemma-decode-1071/complete.json)
- Gemma Adam 2,000 반복 개발 4쌍에서 두 방향의 절대 방위가 모두 정확한 화자는 6/8, 정확히 180° 반응한 화자는 7/8였다. 생성 답변의 여섯 위치 필드 완전 일치는 0/8이었다. [실행 증빙](audit/final-20261206/gemma/matched-dev/dev-02000.json)
- Gemma T1-first Adam 2,000에서 기존 G3 방향 대조는 3/8이었다. T1–T4 순으로 2/2·0/2·1/2·0/2였다. [실행 증빙](audit/final-20261206/gemma/original-g3-2000/g3-verdict.json)
- 같은 Adam 2,000의 dry mono 개발 자유 생성에서 양쪽 실제 위치를 선호한 쌍은 T1–T4 순으로 4/4·0/4·3/4·0/4였다. [실행 증빙](audit/final-20261206/gemma/tasks-dry-2000)
- LS-EEND의 AMI TS3004b 전체 녹음에서 5슬롯을 사용한 공통 recurrent CLI의 698개 발화 구간은 보존한 5슬롯 posterior에서 만든 698개 구간과 바이트 단위로 달랐다. [실행 증빙](audit/resolution-20261207/lseend-s5-cli.json)
- LS-EEND TS3004b에서 원본 AMI RTTM과 바이트 일치한 decoder는 단일 WAV 판독 시 0/2개, 공식 Kaldi 일반 파일 판독 시 2/2개였다. [실행 증빙](audit/resolution-20261207/lseend-frontends/complete.json)
- LS-EEND IB4001에서 원본 AMI RTTM과 바이트 일치한 decoder는 단일 WAV 판독 시 2/2개, 공식 Kaldi 일반 파일 판독 시 2/2개였다. [실행 증빙](audit/resolution-20261207/lseend-frontends/complete.json)
<!-- end-validated-long-runs -->

## 12월 4일 09:00 KST 최종 결과

**필수 구성요소 구현 6/8, 승인 범위 Strict READY 4/8, 논문 전체 Strict 재현 0/8.** 대표 공개 구성 추론은 8/8이다. 00:55 인수 이후 새 Strict PASS는 0건, 새 핵심 학습 Gate 통과는 0건이다. 아래 수치는 같은 물리 호스트의 A/B 소프트웨어 설치와 별도 채점기의 결과다. 물리적으로 독립된 두 번째 장비 검증은 미완료다.

| Model | Component | Previous status · 00:55 | Current status | Actual new result | Remaining blocker | Evidence |
|---|---|---|---|---|---|---|
| pyannote Community-1 | 공식 pipeline | 승인 READY, MSDWild 불일치 | 승인 READY | 2024 UEM 종료 규칙 A/B DER 23.331004%. 배포 사이에 바뀐 VBx의 화자 수 강제 KMeans 분기를 복수 화자 296/490개에서 배제. 나머지 194개에서도 유한 정규화 시 최대 혼합계수는 분기 임계값의 5,995배 이상 | 원래 DER 23.416193%, 카드 22.8%. benchmark 당시 UEM·clustering 및 RAMC 참조 규칙 필요 | [UEM 실측](audit/completion-20261203/community/clipped.json) · [VBx 분기](audit/completion-20261203/community/branch-scope.json) · [혼합계수 하한](audit/completion-20261203/community/vbx-normalization.json) |
| DiariZen | s80-md·v2 | 승인 READY, AISHELL-4 12/20 | 승인 READY, 12/20 | 13번째 회의에서 segmentation 45/45, embedding 128/177배치의 입력 순서·출력 SHA 검증. 별도 RAMC에서 제3자 공개 RTTM 34/43 바이트 일치, 원음 길이 안 활동 40/43 일치 | 이 회의 embedding 49배치와 clustering/RTTM/DER, 나머지 7회의 | [13번째 회의](audit/completion-20261203/diarizen/meeting13-cache.json) · [RAMC 외부 43개](audit/completion-20261203/diarizen/ramc-external-provenance.json) |
| Dixtral | Dixtral_QA | 승인 READY, 삽입 원인 미확정 | 승인 READY | 270개 저장 출력에서 어떤 화자 배정에서도 필요한 삽입은 AMI ≥321/2,510, NSF ≥4,206/11,328. 1,181개 화자 모두 채점기에 한 행씩 전달됨. Plaza 반복 3,953단어는 Beth 단일 행 내부에 존재. 원래 배치 재개 회귀 3/3 | NTFS 인증 또는 9.353 GB 공개 복사본, 원래 GPU 배치의 raw decoder token | [채점 전 행·단어 대조](audit/completion-20261203/dixtral/assembly.json) · [원래 배치 검사](audit/completion-20261203/acceptance/overnight-dixtral-batch.log) |
| DiCoW v3.3 | NOTSOFAR-1 DiariZen B | 승인 READY, B 35/389 | 승인 READY, B 부분 완료 | +126배치로 161/389. 화자 입력 322/777개. 69/160개 녹음에서 A와 10,763개 구간의 시각·92,281개 정규화 단어 전부 일치. 7/8개 무전사 후보가 B에서도 제어 토큰만 출력 | 228배치와 전체 공식·독립 tcpWER, 마지막 무전사 트랙 | [구간·어휘 해시](audit/completion-20261203/dicow/track-coverage/prefix-words.json) · [화자 소속](audit/completion-20261203/dicow/track-coverage/prefix-tokens.json) |
| NVIDIA Nemotron-3-Diarization | streaming CUDA | 첫 posterior부터 16/16 불일치 | 원본 전체 CUDA 0/24 | 별도 EN2002b 30.4초 첫 GELU의 9,799개 차이 전부를 CUDA별 erff 계산으로 재현. 환경별 778,240/778,240개 일치. 같은 trace의 후속 두 층에서 동일 입력의 차이 9,275/9,275개 설명 | 첫 CUDA 연산과 24조건 원본 실행. 현재 GPU 16 GB | [0.32초 posterior](audit/completion-20261203/nemotron/sdm-first.json) · [30.4초 수치 원인](audit/completion-20261203/nemotron/archived-gelu.json) |
| LS-EEND | AMI 8 kHz checkpoint | eval/dev 불일치 | PAPER-FAITHFUL / MISMATCH | 현재 저자 배포 49,977,074바이트 SHA가 로컬과 일치. 가중치 최초 명시적 공개 링크 2025-08-26. 파일은 FP32 tensor 229개만 포함하며 학습 step·분할·resampler를 기록하지 않음 | 논문 당시 체크포인트 hash, 실제 8 kHz 변환과 회의별 출력 | [배포 이력](audit/completion-20261203/lseend/public-checkpoint.json) · [checkpoint 내부 구조](audit/completion-20261203/lseend/checkpoint-metadata.json) |
| SPATEX | variable-array, 공개 85.pt | 9–10채널 dITD 불일치 | 공식 AMP 전수 측정, dITD 불일치 | 저자 신호 경로가 CUDA AMP FP16 batch 8임을 대조. 공식 경로 7세트 3,500장면·31개 A/B 지표 셀 일치. GPU batch 재개와 전체 신호 지표 누락 검출 수정, 9/9 회귀 통과 | GPU FP32로 dtype·장치·배치 영향 분리. dITD 사전 공차 없음 | [공식 경로](audit/completion-20261203/variable/release-protocol.json) · [1,000장면 FP32](audit/completion-20261203/variable/target-1000.json) · [재개·지표 회귀](audit/completion-20261203/acceptance/overnight-precision-cache.log) |
| SPATEX | fixed-4 단일 목표 재학습 | Gate 3 7/16, Gate 4 미진입 | Gate 3 미통과 | Gate 4 샘플러의 첫 64개 순서를 0/64에서 64/64 일치로 복구. AMP skip, 중단 복원과 Gate 자동 인계 수정. 단일 목표 Adam 750→757에서 6개 DOA 층의 16,518개 성분 모두 새 gradient 근거, 16,517개 가중치 변화. 각도상 최근접 목표 6,000/6,000. 선형 배열의 직접경로 시간차는 23/6,000에서 간섭 화자가 더 가까움 | 단일 목표 원본·좌표수정 양쪽의 동일 예산, 역사·독립 holdout 전환/조용한 목표 각각 ≥12/16, Gate 4 | [학습 경로](audit/completion-20261203/spatex/single/continuation/overnight-resume.md) · [직접경로 대조](audit/completion-20261203/spatex/single/projected-cue.json) · [실제 가중치·Adam 변화](audit/completion-20261203/spatex/single/continuation/retained/branch-updates.json) |
| PhaseCoder | 공개 6M encoder | 추론 가능, 공식 roster·mask 부재 | 부분 검증 | 공식 VAD 15개 중 순간 2인 발화가 있는 녹음 15개, 250 ms 전체가 2인인 녹음 12개, 최대 동시 인원 2명인 녹음 5개. 논문 14개 명단 미식별. 저자 프레임 선택기 중단 복원·파일 결합 검사 10/10 | 저자의 14개 녹음 명단, speech-frame 선택 및 RSL dev 정의 | [15개 녹음별 실측](audit/completion-20261203/phasecoder/locata-simultaneous.json) · [배포 명세](audit/completion-20261203/phasecoder/release-protocol.json) |
| PhaseCoder | 1.5M encoder | 48k에서 +50° 고정 | G4·G5 미진입 | 화자 수와 elevation을 교차한 두 방향 진단 4개를 각각 600회 학습. 미사용 화자의 정답 22–25/48, 물리 대조 48/48. 고정 표현 AdamW는 중간 상수 방향 11/41개와 마지막 +50°에 일치 | 최초 붕괴 update 원인 미확정, 미지 배열 일반화 실패 | [학습 결과](audit/completion-20261203/phasecoder/diversity/elevation/result.json) · [시간축 대조](audit/completion-20261203/phasecoder/prior-timeline.json) · [기존 checkpoint 비교](audit/completion-20261203/phasecoder/history-panel.json) |
| PhaseCoder | 실제 Gemma 3n-E4B-it | G1·G2 통과, G3 0/8 | G3 미통과 | 저장한 실제 생성·hook 33건을 검증. 음향 교차 T2에서 4쌍 중 3쌍의 답변 logit 차이가 변했으나 생성은 모두 yes/yes. 독립 0/4. 미지 4쌍에서 무음 패딩이 회전 전후 입력 제곱차의 0.55–19.18% | 공간 반전 시 양쪽 정답 생성, 논문 규모 SFT 및 공식 24셀 | [무음 패딩](audit/completion-20261203/gemma/t2-learning/padding.json) · [G3](audit/completion-20261203/gemma/g3-verdict.json) |

### 요청 KPI 1–27

| 번호 | 실측 판정 |
|---|---|
| 1–3 | 필수 구성요소 구현 6/8. 승인 범위 Strict READY 4/8. 논문 전체 필수 조건 Strict 재현 0/8. |
| 4–6 | 전체 35/126 → 35/126 (+0). 승인 범위 27/35 → 27/35 (+0). 사후 등록 제외 전체 29/126 (+0), 승인 범위 21/35 (+0). 로컬 평가 경로 88/126, 측정 근거 88/88. |
| 7 | DiCoW B 161/389. A의 62,578/235,740단어 오류, tcpWER 26.545347%와 짝지을 B의 전체 점수는 미산출. B와 같은 입력이 확인된 69개 녹음의 기존 A 소계는 26,205/99,607. |
| 8 | SPATEX CUDA AMP 7.354167 µs, CPU FP32 A/B 6.907639 µs, 논문 6.89 µs. 공개 평가 코드의 CUDA AMP FP16·batch 8을 확인했다. 논문 표 생성 당시 저자 실행 명령은 미공개다. CPU GCC 상위 두 피크가 1% 이내인 마이크 쌍이 있는 장면은 152/320에서, 없는 장면은 111/680에서 AMP와 장면 점수가 달랐다. 장치·정밀도·배치의 개별 기여는 미확정. [동결 점수 교차검산](audit/completion-20261203/variable/archived-peaks.json) |
| 9–10 | fixed-4 기존 Gate 3 7/16로 미통과(기준 12/16), Gate 4 미진입. 새 holdout 방향 전환은 단일 목표 4/16, paired 1/16, 활동 정답 수정 paired 0/16. 조용한 목표는 각각 5/16, 공개 85.pt는 양쪽 15/16. 다른 사전 고정 자연음량 명단에서 공개 85.pt는 두 지표 모두 16/16이었다. [별도 16개 양성 대조](audit/completion-20261203/spatex/single/continuation/independent-endpoints.json) |
| 11–14 | +50° 붕괴 지속. 48k의 2,816개 대조와 기존 1,024개 모두 class 23. 최초 update의 직접 원인 미확정. 1k 간격 기록에서 3k가 +120° 상수 출력과, 16k가 +50° 상수 출력과 처음 양립. 미지 배열 MAE 85.71°, Acc@10 7.62%. G4·G5 미진입. |
| 15–17 | 실제 Gemma G3 미통과. T1·T2·T3·T4 각 0/2, 전체 0/8. 추가 T2 학습 4/4, 독립 및 +10 dB 독립 모두 0/4. 공식 SFT 평가 0/24셀. |
| 18–19 | Nemotron AMI SDM 0.32초 CUDA A/B 16/16에서 첫 posterior frame 불일치. 이 0.32초 조건의 최초 내부 연산 미확정. 별도 30.4초 첫 GELU의 9,799/9,799개와 후속 두 층의 9,275/9,275개 차이는 CUDA별 erff 연산으로 재현. 원본 CUDA 전체 0/24, 양쪽 필수 지표 동시 충족은 기존 경로 12/24. |
| 20–23 | LS-EEND AMI eval 20.992594%, dev 21.451234%. Community-1 MSDWild DER 23.416193%. DiariZen 버전 비교 12/20. Dixtral 삽입 직접 원인 미확정. Plaza는 끝단 어휘 길이만으로 어떤 화자 배정에서도 ≥3,583/3,613 삽입이 필요하다. 표식 제거 시 AMI 오류 수 불변, NOTSOFAR-1에서 1단어 감소. |
| 24–25 | 최신 전체 acceptance 256/266 (12월 3일). 12월 4일 별도 negative controls 73/73. 보호 파일 SHA-256 최근 대조 100/100. |
| 26–27 | 인수 뒤 관측한 재부팅·OOM 0건. 인수 전 00:23:18 system-wide OOM kernel panic은 EFI pstore 21개 조각으로 확인. N03 예약은 01:00·01:05·01:10에 실행되었고 UMA-16 인식, Jieli 출력 0개로 녹음 0건, 사용 가능 0/4쌍. |

DiCoW NOTSOFAR-1 oracle은 A/B 모두 37,482/235,740, 15.899720%로 16.0% ±0.1%p 경계를 0.000280%p 벗어났다. 판정은 Strict MISMATCH다. Libri3Mix both의 전체 3,000개 녹음·독립 채점은 oracle 27.701354%, DiariZen 38.583833%다. 두 조건은 사용자가 지정한 별도 검증 결과로 보존하며 Strict 변경에는 새 승인이 필요하다. NOTSOFAR-1 참조 38,662구간에서는 논문 시점 CHiME-8 정규화와 실제 사용 코드의 출력이 모두 같았다. 현재 확보한 DiariZen B 원시 전사 10,763구간에서도 차이가 없었다. DiCoW와 Dixtral의 160개 입력에서 원본 38,662개 구간은 모두 같았다. Dixtral의 `#ignore` 처리 분기가 6개 구간을 비워 두 배포본의 분모 차이 14단어 전부를 설명한다. 데이터 배포처의 2024년 코드와 원래 80개 회의 GT에서도 160개 녹음의 화자·시각·235,740단어가 모두 일치했다. Oracle 원시 디코더 토큰은 미확보다. [배포처 참조 대조](audit/completion-20261203/dicow/challenge-reference.json) · [두 배포본 전수 대조](audit/completion-20261203/dicow/cross-reference.json) [원본 정규화 비교](audit/completion-20261203/dicow/reference-normalization.json) [NOTSOFAR 판정](audit/completion-20261203/dicow/nsf-decisions.json) · [Libri3Mix 증거](audit/dicow-direct-reaudit-20261203/libri3-both-launcher.json)

같은 16개 fixed-4 holdout 녹음에서 세 번째 방향까지 포함한 48개 실제 요청을 모델별로 대조했다. 세 방향을 모두 맞힌 녹음은 단일 목표·paired·활동 수정 paired 각각 0/16, 공개 85.pt는 12/16이었다. 세 화자 중 음량이 가장 작은 화자의 선택은 각각 1/16과 공개 14/16이었다. 단일 목표 모델은 48회 중 33회 가장 큰 화자를 선택했다. 이 검사는 기존 두 방향 Gate와 별도로 보존한다. [요청·음량 순위별 원본 선택](audit/completion-20261203/spatex/native-standard/three-requests.json)

같은 9·10채널 파형 50개를 대상으로 CPU FP32와 CUDA AMP에서 계산한 7개 신호 지표를 대조했다. dITD 오차합이 달라진 장면은 11/50, 50개 장면의 SI-SNRi 차이 절댓값 평균은 0.018696 dB, PESQ는 0.000887, STOI는 0.001476이다. [50장면의 신호 지표](audit/completion-20261203/variable/perceptual-panel.json) · [Nemotron 두 층 추가 검증](audit/completion-20261203/nemotron/gelu-holdout.json) · [PhaseCoder 선택기 재개 검사](audit/completion-20261203/acceptance/overnight-phase-selection.log)

실제 E4B의 기존 G3 8쌍에서 첫 번째로 다른 정답 토큰의 두 후보 logit을 대조했다. 회전만 바꾼 T1–T3 6쌍에서 공간 입력이 정답 방향으로 두 조건의 마진 차이를 늘린 사례는 1개, 줄인 사례는 2개, 동률은 3개였다. 같은 공간 입력에서 질문이 바뀐 T4는 증가·감소 각각 1개였다. 공간 입력을 0으로 만든 대조보다 양쪽 정답 마진이 모두 개선된 사례는 0/8이었다. [실제 G3 쌍별 logits·원본 결속](audit/completion-20261203/gemma/interaction.json)

DiCoW 감시기와 새 대기열이 CUDA 등록 전에 서로 다른 잠금을 사용하던 경합을 수정했다. 디코더가 시작부터 종료까지 같은 GPU 잠금을 보유하며, 20초 연속 자원 검사부터 프로세스 시작까지 같은 잠금을 통해 다른 작업의 입장을 조정한다. 보호 조건·예외·161개 저장 배치 검사 5/5가 통과했고, 디코더가 정지한 상태에서 감시기를 교체해 실제 잠금 소유를 확인했다. Nemotron은 반환 시점에 입력을 읽어 중첩 호출·제자리 연산에서 최초 차이를 놓치던 추적기를 수정했다. 입력·출력을 실제 호출 순서로 구분하는 회귀 8/8을 통과했다. [DiCoW 보호 검사](audit/completion-20261203/acceptance/overnight-dicow-admission.log) · [Nemotron 추적기 검사](audit/completion-20261203/acceptance/overnight-nemotron-trace.log)

### 마감 자원과 사용자 조치

마감 시각 가용 RAM은 43.24 GiB, 녹음 볼륨 여유는 30.78 GB, swap 사용은 6.04 GiB, 메모리 full PSI avg10은 0.00%였다. 재개 기준인 디스크 43.50 GB까지 12.72 GB가 더 필요하고, swap은 2 GiB 미만으로 내려가야 한다. 09:00에 실제 디코더가 없는 것을 확인하고 이 실행의 대기 감시기 25개를 종료했다. DiCoW B는 161/389배치이며 162번째 배치(인덱스 161)에서 재개한다. 남은 228배치의 디코딩 추정은 2시간 6분–2시간 11분이다. 재시작·채점 시간은 별도다. 기존 Strict PASS 35개 조건의 A/B 실행 70건, 조건·환경별 녹음 항목 87,676건에서 예측·명단과 ASR 참조의 SHA-256이 이전 증거와 모두 일치했다. 마감 재검사에서 보호 SHA-256은 100/100 일치했다. 인수 후 새 재부팅·OOM은 관측되지 않았다. N03는 Jieli 출력 0개로 사용 가능 0/4쌍이었다. 다음 녹음에는 S01–S09 Jieli 출력 장치 9개를 물리적으로 연결하고 해당 예약의 사전 점검에서 각 출력을 확인해야 한다. Dixtral 가중치와 RSL 원본이 있는 NTFS는 소유자의 로컬 읽기 전용 마운트 인증이 필요하다. [마감 시각의 서버·프로세스 기록](audit/completion-20261203/resources/events.jsonl) · [배치별 잔여 시간 근거](audit/completion-20261203/dicow/recovery/remaining-runtime.json) · [보호 조건이 포함된 재개 명령](audit/completion-20261203/RESUME.md)

### 학습 상태와 재개 지점

이전 실행의 optimizer, GPU 메모리와 실제 경과 시간을 대조했다. 수치는 현재 하드웨어에서 얻은 계획용 관측치다. 현 Gate를 통과한 뒤 실제 구성으로 다시 측정한다. [측정 근거와 checkpoint 해시](audit/completion-20261203/resources/training-costs.json)

| 학습 | 논문 optimizer step | 마지막 실제 checkpoint와 검증 | 실측 속도 및 남은 GPU 시간 | 보호된 재개 |
|---|---:|---|---|---|
| SPATEX fixed-4 | 0/125,000 | 단일 목표 CPU 원본 Adam 757, 방위 보정 750. [원본 resume.pt](.artifacts/outputs/spatex-fixed4-single-radial-20261203/bounded-epoch-2/original/resume.pt) · [공통 750 가중치](.artifacts/outputs/spatex-fixed4-retrain-20261202/run/1.pt). 별도 수정 paired 12회/24제시, 독립 방향 0/16 | 단일 목표 GPU의 실제 effective batch 8에서 750회, 평균 6.398 optimizer steps/min. 같은 훈련 속도면 125k 계산 325.6 GPU-h(검증 제외). 기존 별도 추정 226 GPU-h. Gate 4 재측정 대기 | 대기열의 `fixed-native-cuda`. 독립 통과하면 `training_route.py advance`에서 Gate 4와 본학습 연결 |
| PhaseCoder 1.5M | 0/700,000 | [48k 진단 가중치](audit/phasecoder-continuous-rotation/final-params.npz). 과거 48k에는 중간 optimizer 없음. 미지 배열 85.71°/7.62% | 이전 독립 103,433회 학습 effective batch 512에서 1·2단계 각각 464.32·340.13 steps/min. 당시 속도로 670k+30k는 약 25.52 GPU-h. 논문 전체 RIR 준비·대기시간 제외 | 대기열의 `phase-replay`가 원래 seed·scheduler에서 시작. 추후 중간 Adam·양 RNG·sample cursor로 재개 |
| PhaseCoder Gemma | 0/11,000 | [T2 축소 학습 step 13](.artifacts/outputs/phasecoder-llm-20261202/gemma-runs/t2-physical-20261203/resume.pt), 282,811,346바이트. 학습 4/4, 독립 0/4 | 실제 E4B 축소 CPU BF16 effective batch 8의 T2 추가 8회는 평균 309.3초/update. 공식 GPU SFT 속도·잔여 시간 미측정 | 대기열의 `gemma-modality`가 보존된 응답부터 재개. G3 통과 전 SFT 대기 |

PhaseCoder의 16,000-step 진단 재생이 마지막 가중치·Adam·두 RNG를 저장하기 전에 완료를 기록하던 오류를 수정했다. 최종 상태를 저장한 뒤 완료 기록을 복원하는 검사와 변조 거부 등 6/6이 통과했다. [진단 재개 회귀 검사](audit/completion-20261203/acceptance/overnight-phase-replay.log)

모델별 실행 환경과 자원 제한을 포함한 명령은 [복구 명령표](audit/completion-20261203/RESUME.md)에 있다. 조건별 검증·재개·실패 분기는 [126개 작업표](audit/completion-20261203/conditions.csv), 지표별 원래 명령과 공차는 [283행 조건 근거](research_baseline/paper_faithful/CONDITION_EVIDENCE_20261203.csv)에 있다. [최신 보호 파일 실측](audit/completion-20261203/acceptance/protected.json) · [전체 acceptance](evidence/inputs/acceptance-test-20261203-1206.json) · [N03 녹음 로그](../../uma16-data-gen/data/N03_2026-12-04/night.log)

## 12월 4일 야간 실행 인수

00:24 재부팅의 직접 원인은 **시스템 전체 OOM에 따른 kernel panic**이었다. 00:23:18의 EFI pstore 21개 조각을 저널에서 복원했다. 커널은 메모리 할당 실패로 `panic_on_oom` 경로에 들어갔다. 당시 세 `llama-server` 프로세스의 RSS는 각각 14.73, 14.72, 3.99 GiB였다. 직전 메모리를 소진한 단일 작업은 식별되지 않았다. [커널 원문·조각별 해시·재검증 명령](audit/completion-20261203/resources/boot-20261204.json).

02:44 KST 중간 확인에서 신규 Strict 승격은 0개다. DiCoW B는 161/389배치를 저장했다. DiCoW A에서 전사 구간이 없는 8개 추정 트랙 전부에 실제 PCM 및 단어 주석과 겹치는 시간이 있었다. 9.100초 중 단어와 겹친 시간은 8.537초였고 다른 추정 트랙과 겹치지 않은 단어 시간은 0.187초였다. 회의 전체 단어 시간으로 계산한 최대 겹침 일대일 배정에서 8개 모두 미배정이었다. [원본 단어·파형, 독립 배정](audit/completion-20261203/dicow/track-coverage/word-coverage.json)

MSDWild 490개에서 2024년의 UEM 종료점 규칙을 복원했다. 두 환경에서 같은 기존 예측에 이 규칙을 적용한 DER은 23.331004%, 기존 공식 경로는 23.416193%, 카드 목표는 22.8%다. LS-EEND 저자 저장소가 현재 배포하는 AMI checkpoint 49,977,074바이트와 기존 eval/dev에 쓴 파일의 SHA-256이 일치했다. [MSDWild 채점](audit/completion-20261203/community/clipped.json) · [LS-EEND 원격 파일 검증](audit/completion-20261203/lseend/public-checkpoint.json)

PhaseCoder 1.5M의 두 방향 진단에서 학습 화자 수와 고도 정답을 교차해 네 경로를 각 600회 업데이트했다. 실제 고도 정답으로 학습한 16화자와 128화자 경로의 독립 화자 정답은 각각 22/48, 24/48이었다. 동일 파형의 시간차 관측기는 48/48이었다. 이는 논문 규모 학습 및 48k checkpoint의 붕괴 판정과 별개다. [네 경로의 예측](audit/completion-20261203/phasecoder/diversity/elevation/result.json) · [물리 대조](audit/completion-20261203/phasecoder/diversity/elevation/controls.json)

12월 3일 10:53 이후 실제 Gemma 3n-E4B-it 가중치와 G1을 검증했고, KV 공유 오류를 수정한 실제 모델이 [전체 G2](audit/completion-20261203/gemma/kv/g2.json)를 통과했다. 수정본의 59개 정답 위치 전체 어휘 logits가 원본 캐시 경로와 일치했다. 40예제·5회 업데이트 후 실제 공간 대조 응답 50개를 독립 재채점했다. 회전·요청 화자 변경 양쪽에서 모두 정답을 선호한 사례는 0/8개로 [G3 미통과](audit/completion-20261203/gemma/g3-verdict.json)다. DiCoW·SPATEX·PhaseCoder의 현재 실행, 등록 공차 및 Gate 결과는 [후속 실행 결과](audit/completion-20261203/STATUS.md)와 [126개 조건별 대조표](audit/completion-20261203/conditions.csv)에 기록한다.

## 12월 3일 오전 후속 실행

Libri3Mix both의 전사와 독립 채점이 oracle·DiariZen 양쪽에서 끝났다. 각 설치가 3,000개 녹음 전체를 처리했다. Oracle은 45,651/164,797단어(27.701354%), DiariZen은 63,585/164,797단어(38.583833%)로 A/B가 일치했다. 등록값은 27.7%와 38.6%, 허용차는 각각 0.1%p다. 8-rank 배치를 복원해 oracle 9,000개, DiariZen 6,034개 화자 입력의 원래 배치가 모두 유지됨을 확인했다. 동결 Strict 판정기는 기존 실행기의 발행 기록을 요구하므로 두 조건을 수치·전체 평가 완료로 반영했다. 사용자가 두 조건을 기존 Strict 밖의 별도 검증 결과로 보존하기로 결정했다. NSF는 두 설치의 160개 화자분리 입력을 생성했고 oracle A 전사가 진행 중이다. [런처 대조와 동결 판정기 결과](audit/dicow-direct-reaudit-20261203/libri3-both-launcher.json) · [최신 조건표](research_baseline/paper_faithful/CONDITION_EVIDENCE_20261203.csv)

- 현행 승인 범위는 35조건이다. 동결 PASS는 승인 범위 27/35, 범위 밖 8개, 합계 35/126이다. 사후 등록 표시 6개는 Community-1의 AISHELL-4·AliMeeting·AVA-AVD, DiariZen의 NSF 두 checkpoint, DiCoW AMI SDM DiariZen이다. 이들을 분자에서 제외한 값은 승인 범위 21/35, 전체 대상 29/126이다. 제외되지 않은 모든 결정의 등록 시각까지 증명한 수치는 아니다. 측정 근거가 있는 조건은 86개, 입력을 준비한 NSF 2개를 합하면 로컬 평가 경로는 88/126이다.
- Nemotron TS3003c의 전체 2,570초를 CPU FP32로 비교했다. 10,709개 update와 2,056,000개 posterior 원소, 최종 RTTM이 동일했고 DER 8.710604%, 화자 수 4/4였다. [독립 posterior 재처리와 7개 화자 수 조건 분해](audit/nemo-phase-followup/section6/README.md)
- PhaseCoder 1.5M은 48,000-step 연속 회전 학습 후 처음 보는 원형 회전과 임의 배열에서 각각 39/512, MAE 85.71°였다. 같은 128개 음성에 22가지 물리·좌표 대조를 적용한 2,816개 출력이 전부 +50°였다. 독립 GCC-PHAT 기반 추정은 두 원래 배열군 모두 128/128개 방향을 복원했다. [배열별 측정과 독립 재계산](audit/phasecoder-geometry-followup/CONTINUOUS_RESULTS.md) 입력 의존 성분을 표준화해 azimuth head만 재학습한 통제도 사전 기준을 충족하지 못했다. [상수 출력과 최적화 순서 대조](audit/phasecoder-geometry-followup/attribution/RESULTS.md)
- SPATEX fixed-4에서 6개 방향 주입 블록과 출력 모두 방향에 반응했고, native 방향 gradient도 0이 아니었다. 독립 dev 16장면의 조용한 목표 선택은 hold 3이 4/16, 공개 85.pt가 15/16이었다. 두 방향을 번갈아 학습시키는 진단 경로에서는 등록 음성을 고정해도 활동 BCE의 정답이 추출 목표를 따라 바뀌어 gate 프레임 660/2,080개에서 충돌했다. 등록 화자를 활동 정답으로 유지하는 수정은 원래 방향의 파형·손실·gradient를 보존했다. 별도 16장면 holdout 기준을 등록하고 수정 모델의 실제 학습을 P0 뒤에 대기시켰다. 기존 단일 목표 Gate 3 실패 전체를 이 오류로 설명할 수 없다. [중간 표현과 gradient](audit/spatex-full-pair-training/direction/FINDINGS.md) · [수정 전후 회귀와 학습](audit/spatex-full-pair-training/direction/corrected/README.md)
- SPATEX fixed-4의 750-step 독립 학습본은 Table 3과 Figure 2의 11셀 모두 A/B 집계가 일치한다. SI-SNRi는 −2.218839 dB이다. 실제 CUDA FP16 학습 프로세스를 두 지점에서 중단·복원해 GradScaler, Adam, RNG, batch 순서와 모델 상태가 연속 실행과 같음을 확인했다. [CUDA 복원 판정](audit/spatex-resume-followup/cuda/RESULT.md)
- 재감사자가 점수 산출 전에 고정됐던 저자 MSDWild RTTM 490개를 두 설치에서 실제 사용한 980개 파일과 대조했다. 독립 출처 등록 후 동일한 acceptance 도구를 다시 실행해 **254/266 → 256/266**, 승인 범위 실패 0개를 확인했다. 남은 10개는 RAMC 참조 출처 6개(DiariZen 4, Community-1 2), Community-1의 MSDWild·RAMC 재채점 4개다. 부정 대조 73/73도 통과했다. [출처 재감사](audit/reaudit-followup-reference/README.md) · [전체 검사 결과](evidence/inputs/acceptance-test-20261203-1048.json)
- Community-1 MSDWild의 같은 490개 출력에 대해 전 발화시간 가중 DER은 23.41619%, 녹음별 동일 가중 DER은 28.41063%로 두 설치가 일치했다. 둘 다 논문 22.8%를 설명하지 못한다. [독립 집계](audit/reaudit-community/whole-split-aggregation.json)
- LS-EEND의 블록 3 내부에서는 convolution residual 뒤에서 두 회의의 분리도 차이가 0.1839에서 0.2139로 증가했다. 두 회의 모두 이 단계의 분리도는 개선됐고, 두 소프트웨어 설치에서 10,000개의 단기 이진 결정이 같았다. [잔차와 문맥 대조](audit/lseend-background-followup/block3-attribution/README.md)
- Dixtral 공식 후처리는 반복 구간을 자른 뒤 붙인 내부 표식을 어휘로 채점했다. 표식만 제거한 회귀 대조에서 AMI는 17,692/89,875 오류로 같았고, NOTSOFAR-1은 60,528에서 60,527/235,726 오류로 바뀌었다. 수정 대조는 공식 점수와 별도다. [원본 전사와 수정 전후 채점](audit/dixtral-meeting-followup/insertion-attribution/REPORT.md)
- 실제 N01 A1의 고정 16초에서 네 diarizer를 채널 7과 15로 비교했다. 프로그램 발화 경계와 비어휘 구간을 제외한 111개 100 ms 구간에서, 저음량 단독 발화 24개 중 무출력 횟수는 7번 채널 Community-1/DiariZen v2/LS-EEND/Nemotron 순으로 7/9/0/10, 15번 채널에서 7/8/0/10이었다. LS-EEND는 두 채널 모두 무음 4구간에서도 화자를 출력했다. 재생 프로그램 기준 진단이며 실제 녹음의 수동 정답 DER은 미측정이다. [층별 분모와 화자 배정](audit/uma16-inference-20261203/channel-control/paired.json)

## 12월 3일 재검증

목요일 01:00 N02 녹음은 5분 간격의 점검 세 번 모두에서 Jieli 재생 장치가 감지되지 않아 0/4쌍으로 끝났다. 11월 25일 N01은 4/4쌍이며, 누적은 4/8쌍이다. 다음 녹음 예약은 12월 4일 금요일 01:00 N03이다. [N02 실행 로그](../../uma16-data-gen/data/N02_2026-12-03/night.log) · [변경된 일정표](../../uma16-data-gen/dataset_gen_plan.pptx)

전체 149조건 중 지정된 8개 모델은 126조건(283개 지표 행)이다. 현재 Strict PASS는 35개다. 11월 28일 등록된 무상 범위는 87조건이고 그중 Strict 판정 대상은 81조건이다. 유료 데이터 27, 유료 채점 3, Ego4D 승인 대기 1만 제외하면 95조건이 남으며 여기에는 미공개 자산도 포함된다. 27개 PASS는 승인된 모델 범위에 속하고, 나머지 8개는 DiCoW의 범위 밖 PASS다. 과거 한 번이라도 PASS였던 고유 ID는 55개다. 로컬에서 전체 지표 또는 후속 공개 가중치 평가의 실행 근거가 있는 조건은 84개, 전체 입력의 CPU 준비가 확인된 DiCoW 4개를 더하면 88개다. 나머지 38개는 접근권 또는 필수 공식 가중치가 막혀 있다. 자료가 실행 가능해도 논문과 동일한 프로토콜이 검증되어야 Strict 판정할 수 있다. [283개 지표별 명령·증거](research_baseline/paper_faithful/CONDITION_EVIDENCE_20261203.csv)

126개 중 PhaseCoder의 7개 ID는 모두 인코더 평가다. Gemma 전체 시스템은 논문 Table 3에서 합성과 RSL2019 각각의 T1 위치, T2 공간 추론, T3 화자별 위치·전사, T4 목표 화자 전사를 별도로 추적한다. 실제 SFT 시스템의 24개 지표 셀과 미세조정 전 대조군의 24개 셀을 논문 원본 TeX와 대조했다. 실제 Gemma A/B 점수와 등록 공차는 모두 비어 있다. [Gemma Table 3 공식 목표값](research_baseline/paper_faithful/GEMMA_TABLE3_20261203.csv) 합성 T4 8쌍과 RSL의 T4 5쌍, T3 128쌍에서 동일 음성과 회전한 배열·질문·정답의 대응을 확인했다. RSL은 녹음의 좌표계를 변환한 진단이며 전사 기준은 ASR 기반이다. 이 검사는 실제 E4B 가중치의 공간 추론 성능을 측정하지 않는다. [회전 대조 입력과 검증](audit/gemma-entry-followup/rotation/README.md)

ID별 현재·과거 판정, 집계별 포함 여부 및 원본 경로는 [조건별 manifest](research_baseline/paper_faithful/CONDITION_SCOPE_20261202.csv)에 있다.

과거 한 번이라도 PASS였던 55개 중 현재 PASS에서 빠진 20개는 Nemotron 13개(잠정 11, 지표 불일치 1, 프로토콜 미확인 1), LS-EEND AMI 3개(불일치), DiariZen 3개(AISHELL-4 불일치 1, RAMC 참조 미확인 2), Community-1 RAMC 참조 미확인 1개다. 55는 여러 시점에 걸친 고유 ID의 합집합이다. 각 시점의 실제 판정은 manifest의 `master_status_transitions_git`, 지표별 근거는 조건표의 `root_cause`에서 확인할 수 있다.

- SPATEX fixed-4의 독립 학습 hold 3과 공개 85.pt에 같은 두 방향과 두 음량을 주어 16장면 전체 2초 파형에서 256개 출력을 얻었다. 이전 음량 실험과 겹치지 않는 12장면에서 조용한 쪽을 요청한 24회 중 두 화자 간 SI-SNR 비교로 요청 화자가 선택된 횟수는 hold 3 **0/24**, 공개 모델 **21/24**였다. 세 번째 화자까지 포함해 1위인 횟수는 hold 3에서 요청 화자 0, 큰 쪽 18, 제3 화자 6이었다. 독립 NumPy 채점과 원 채점의 최대 차이는 7.11×10⁻¹⁵ dB였다. Gate 3은 실패 상태이며 두 방향을 모두 학습하는 2초 파형 후속 대조가 GPU 큐에 있다. [전체 파형 비교와 장면별 점수](audit/spatex-level-followup/full-duration/README.md) · [후속 학습 사전 등록](audit/spatex-full-pair-training/PREREG.md)
- LS-EEND의 전체 AMI dev 회의 18개를 대상으로 같은 층별 진단을 수행하면 모두 화자 수 요건을 충족한다. IB4002와 정상 대조 IB4001의 우연 보정 균형 정확도 차이가 0.20 이상으로 두 층 연속 유지된 첫 위치는 **Conformer block 3**이다. 두 회의의 입력 특징은 0.211 / 0.215, block 3은 0.626 / 0.847, block 4는 0.337 / 0.852, 최종 화자 posterior는 −0.022 / 0.915였다. 전체 참조 회의의 저장된 이진 판정이 모두 재현됐고, 두 회의를 별도 설치로 재추론하고 나머지 회의 중앙값을 독립 재계산해 같은 위치를 얻었다. 이는 우리 모델에서 녹음 간 화자 분리도 차이가 커지는 위치다. 저자 중간 출력 부재로 논문과 최초로 달라지는 층은 식별할 수 없다. [층별 그림](audit/lseend-background-followup/layers/whole-meeting-layers.png) · [독립 재계산](audit/lseend-background-followup/layers/independent/full-split.json)
- LS-EEND의 AMI dev 18개 모두에서 첫 300초의 층별 화자 분리도를 조사했다. 앞 280초의 판정은 저장된 전체 회의 출력과 100% 일치했다. 학습·평가용 30초 구간을 번갈아 배정한 최근접 화자 중심 분류에서 IB4002의 우연 보정 정확도는 입력 특징 0.037, 마지막 화자 embedding 0.356, posterior 0.061이었다. 측정 가능한 나머지 16회의 중앙값은 0.232, 0.956, 0.902였다. 선정한 대조군 IB4001은 양쪽 구간에서 10프레임 이상 단독 발화한 화자가 한 명뿐이라, 사전 정의한 최초 분기점 판정은 INCONCLUSIVE다. 첫 30초만 사용하면 18개 회의 모두 같은 자격 기준을 충족하지 못했다. [고정된 기준](audit/lseend-background-followup/layers/PROTOCOL.md) · [모든 회의·층별 결과](audit/lseend-background-followup/layers/result.json)
- 공통 inference 인터페이스에서 로드한 모델과 독립 학습 checkpoint의 실제 크기를 계측했다. DiCoW v3.3은 891,993,600개 파라미터와 3,568,074,944바이트, Dixtral_QA는 4,676,609,024개와 9,353,339,528바이트였다. [모델별 파라미터 수·파일 크기·재실행 코드](research_baseline/README.md#neural-parameters-and-checkpoint-files)
- DiariZen v2의 AISHELL-4 첫 전체 회의 L_R004S02C01(2,226.67초)를 PyTorch 2.1.1과 2.8에서 동일한 CPU batch 32로 실행했다. 1,383개 구간에서 powerset 출력 최대 절대차는 0.000276이고 argmax 차이는 0이었다. 화자 embedding과 활성 화자의 클러스터 배정은 바이트 단위로 같았다. 마스킹 전 배정 107개에서 차이가 있었으나 최종 RTTM과 DER 12.60194%는 일치했다. 기존 2.8 CUDA 두 설치도 같은 RTTM을 냈다. 나머지 19개 회의의 버전별 대조는 진행 중이다. [중간 출력 비교](audit/diarizen-v2-followup/full-meeting/L_R004S02C01/stages.json) · [기존 CUDA 결과 대조](audit/diarizen-v2-followup/full-meeting/L_R004S02C01/release-vs-archived.json)
- PhaseCoder 1.5M에서 네 가지 회전의 원형 배열에 노출되는 횟수를 단일 배열과 맞추자, 같은 네 회전의 새 발화 Acc@10이 12,000 step의 6.25%에서 48,000 step의 90.23%로 올랐다. 새로운 임의 배열 512개에서는 5.08%, MAE 93.29°였다. 학습량이 알려진 배열의 결과를 크게 바꾼다는 사실을 확인했다. 이 대조로는 미지 배열의 회전과 형태가 각각 미치는 영향까지 구분할 수 없다. [48,000-step 전 구간](evidence/inputs/phasecoder-1p5m-gates-20261202/gate3-exposure-k4.json) · [실행 시간과 GPU 메모리](evidence/inputs/phasecoder-1p5m-gates-20261202/rotation-exposure-resources.json)
- SPATEX fixed-4에서 12회씩 학습했을 때, 동일 혼합음에 두 방향의 정답을 모두 준 모델은 학습 구간의 양방향 화자 전환이 4/4였고 표준 학습은 1/4였다. 학습에 쓰지 않은 화자의 256 ms 구간에서는 각각 0/4와 1/4였다. 복원 검사에서는 방 렌더러 스레드 수만 1에서 2로 바꾸면 마지막 모델 텐서 749개 중 744개가 달라졌다. 수정한 경로는 설정 차이를 첫 forward 전에 감지했고 원래 설정으로 재개했을 때 연속 학습과 같았다. [장면별 전환 지표](audit/spatex-paired-12step-cpu/README.md) · [실제 중단·재개 전후 비교](audit/spatex-resume-followup/README.md)
- DiCoW Libri3Mix both에서 A/B가 각자 3,000개 RTTM과 6,034개 화자 입력을 생성했다. 독립 채점기는 전체 ASR 출력이 생성되는 조건부터 화자별 전사와 시간, 오류 수를 검증한다. [실행별 독립 재감사](audit/dicow-direct-reaudit-20261203/README.md)
- 실제 UMA-16 N01 A1의 같은 16초 구간에서 하드웨어 채널 7과 별도 DiariZen RTTM을 주어 DiCoW v3.3과 Dixtral_QA 모두 두 화자 ID별 전사를 얻었다. 공통 CLI의 CPU cold RTF는 3.85와 2.78이며, 녹음 전사 정확도는 여기서 채점하지 않았다. 여덟 모델군 각각에서 실제 녹음의 출력을 확인했다. SPATEX는 공개 variable-array, PhaseCoder는 공개 6M encoder에 해당한다. [DiCoW 측정](audit/uma16-inference-20261203/dicow.json) · [Dixtral 측정](audit/uma16-inference-20261203/dixtral-cli.json) · [입력 계약](research_baseline/README.md)
- Dixtral의 NOTSOFAR-1 plaza 녹음 MTG_32069에서 사전 선택한 14초 구간을 세 화자로 디코딩했다. Oracle 구간을 발화 전체에서 단어 시간들의 합집합으로 바꾸자 유효 700프레임 중 40개 시점에서 마스크가 달라졌다. 세 화자 중 한 명의 출력 토큰은 바뀌었지만 cpWER는 양쪽 모두 8/28단어 오류였다. 전체 회의의 3,613개 삽입 오류에 대한 원인은 여전히 미확인이다. [실제 입력과 채점 결과](audit/dixtral-meeting-followup/mask-decode/scores.json)
- Dixtral의 미해결 회의 데이터를 다시 채점했다. AMI의 110개 chunk는 cpWER 19.6851%였고, 16개 회의 단위로 합친 사후 대조는 19.6117%였다(논문 19.4%). NOTSOFAR-1은 160개 녹음에서 25.6773%였다(논문 24.3%). 1,181개 oracle 마스크 전부에서 구간 순서를 뒤집어도 마스크가 같았다. 요약은 공개 예측 758개의 양쪽 마이크를 포함하면 ROUGE-L 38.2755였다. 정답으로 화자별 최상 마이크를 고를 때의 41.3970은 진단용 상한이다. 공식 마이크 선택 규칙과 QA 채점 프롬프트는 미확인이다. [회의별 전사·마스크·요약 대조](audit/dixtral-meeting-followup/FINDINGS.md)
- PhaseCoder 1.5M 실제 너비(1,533,253개 파라미터, 4,000샘플 입력)에서 CPU 프로세스를 중단하고 재개했다. 두 설치 각각에서 clean 5회와 noisy 3회 업데이트, 체크포인트 7개 모두의 모델 배열 45개와 AdamW 배열 98개가 연속 실행과 일치했다. 두 설치의 실행 간에도 결과와 소비한 데이터 순서가 같았다. [설치별 독립 실행](audit/phasecoder-fullwidth-resume/README.md)
- PhaseCoder의 실제 학습용 방 네 개를 같은 seed로 다시 생성했을 때 렌더러 스레드 수 1과 2 사이에서 저장된 float16 임펄스 응답 932개 원소가 달랐다. 독립 학습용 생성기의 스레드 수를 고정하고 과거 해시와 다른 재생성 파일의 발행을 막았다. 수정 후에는 같은 네 개 방의 shard가 바이트 단위로 일치했다. 보관 중인 기존 shard 43개도 기존 해시와 대조했다. 이 문제와 1.5M의 배열 일반화 실패 사이의 인과관계는 미확인이다. [수정 전후 렌더링·복원 검사](audit/phasecoder-fullwidth-resume/README.md)
- SPATEX fixed-4 hold 3에 대한 추가 진단에서 같은 혼합음의 한 간섭 화자 음량만 바꿨다. 별도 화자 네 장면의 사전 지정 256 ms 구간에서 목표 각도와 두 화자의 상대 음량이 충돌한 8회 모두 더 큰 소리의 화자를 선택했다. 같은 입력에서 85.pt는 4/8회 목표 화자를 선택했다. 이 조건에서 음량의 영향을 확인했으며, 전체 benchmark 오차에 대한 기여도는 미확인이다. [사전 등록과 장면별 결과](audit/spatex-level-followup/README.md)

- 승인 범위 Strict READY 4/8. 기존 Stage 3 이상 구현은 모델 단위 6/8이다. 4개 READY에 Nemotron과 LS-EEND를 포함한다. 이 두 모델의 Stage 4에는 수치 불일치가 남아 있다. 8개 모델의 논문 전 조건 재현을 입증한 모델은 없다.
- PhaseCoder 1.5M Gate 3e는 네 설정에서 각 12,000회 업데이트했다. 학습과 같은 배열에서 새 음성을 평가한 Acc@10은 원형 tile 83.59%, 원형 repeat 86.33%, 임의 배열 1종 repeat 97.27%, 2종 repeat 24.61%였다. 같은 모델들의 새로운 임의 배열 정확도는 각각 7.23%, 4.49%, 5.66%, 6.84%였다. 고정된 임의 배열에서도 연속 좌표를 학습한다는 점이 확인됐다. 두 임의 배열 조건은 생성 배열 자체도 달라져 다양성만의 효과로 해석할 수 없다. [고정 실험 결과](evidence/inputs/phasecoder-1p5m-gates-20261202/gate3e.json)
- LS-EEND dev 18개, eval 16개 녹음에서 공식 scorer와 독립 재집계의 miss, false alarm, confusion이 일치했다. 5출력 모델의 100 ms posterior를 공식 metrics.py의 10 ms 참조로 채점한 값은 dev DER 21.4512%, eval 20.9926%다. 별도로 두 환경의 100 ms Lightning preliminary_DER는 dev 20.9417%, eval 20.5177%로 일치했다. 기존 Strict 판정은 metrics.py를 사용한다. IB4002는 dev 참조 발화 시간 4.943%, 전체 오류 16.204%를 차지했다(누락 478.76초, 오경보 61.79초, 혼동 556.39초). 나머지 17개 DER 18.9102%는 진단용이다. 논문의 녹음별 오류가 없어 dev 차이 0.4812%p 중 IB4002 기여분은 식별할 수 없다. 저자 저장소는 dev 20.97%와 eval 20.76% 옆에 동일한 ami.ckpt를 연결하고 8 kHz를 명시한다. 논문 실행 시점의 가중치 해시와 리샘플링 명령은 확인되지 않았다. [저자 성능 표](https://github.com/Audio-WestlakeU/FS-EEND#performance) 공개 ami.ckpt의 SHA-256은 5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e다. [공식 scorer 실행 결과](.artifacts/outputs/lseend-paperfaithful-20261202/A/run-dev-S5/score.json)
- Community-1 MSDWild 490개 원본 입력 해시 확인, A/B 모든 녹음 동일, 23.41619%. 최대 오류 기여 녹음 02508을 제외하는 진단에서도 23.11823%다. reference 끝점 UEM으로 줄이면 오경보 30.611초가 줄어 23.33100%로 여전히 공차 밖이다. 논문 모델의 녹음별 점수는 확보되지 않았다. [UEM 대조](evidence/inputs/community-msdwild-fork-uem-full.json)
- SPATEX variable-array는 31셀을 장면별 출력에서 재계산했다. 등록 공차가 있는 19셀 통과, 사후 규칙으로 30/31셀 통과. 실패 셀은 9–10 unmatched dITD로 논문 6.89 µs, 재현 7.35417 µs, 사후 공차 0.16601 µs다. CPU로 175장면, 4,856개 마이크 쌍의 지연값을 대조했다. 해당 조건의 저자 장면별 출력은 공개되지 않아 잔차의 원인은 확정할 수 없다. [셀별 기록](research_baseline/paper_faithful/spatex_official_20261202.csv)
- Nemotron은 저장된 A/B RTTM 48개 조건 실행을 재채점했다. AMI SDM 0.32초는 13.3918% / 13.0887%로 양쪽 모두 12.95% 기준 미달이다. PhaseCoder 6M RAW LOCATA Tasks 1+2의 92.59%는 방향 예측을 낸 프레임에 조건부인 값이다. 같은 결과를 대상 발화 프레임 전체로 나누면 11.19%다. 논문 채점 모집단은 아직 미확정이다. [독립 재감사](audit/nemo-phase-followup/README.md)
- Gemma는 유효한 인증으로 공식 저장소 접근 목록에서 제외됐다는 403을 확인했다. HF 모델 페이지에서 라이선스 동의 및 접근 권한이 필요하다. 6M RAW, 1.5M 독립 학습, Gemma는 별도 구성요소로 유지한다.
- PhaseCoder 1.5M은 배열 반경과 발화 순서를 고정하고 원형 배열의 수평 회전만 바꿨다. 각 12,000 업데이트에서 학습 배열의 새 발화 Acc@10은 회전 1/2/4/8/16종 순서로 86.33/62.89/6.25/5.47/5.86%였다. 2종에서 사전 정의한 20%p 하락 기준을 넘었다. 배열당 노출량도 감소하므로 최적화 실패의 세부 원인은 열려 있다. 1종→2종 curriculum은 알려진 배열 61.72%, 새로운 배열 6.45%였다. 별도 CPU 검증에서 음향을 고정하고 전체 장면을 90° 돌리자 공개 6M은 방향을 낸 공통 구간 139/140개, 기존 1.5M v1은 1/111개에서 기대 회전을 10° 이내로 추적했다. [회전 학습 곡선](evidence/inputs/phasecoder-1p5m-gates-20261202/gate3-rotation.json) · [독립 검증](audit/phasecoder-geometry-followup/README.md)
- SPATEX fixed-4 hold 2는 학습 혼합물에서 +9.11 dB였지만 화자가 겹치지 않는 16개 dev 혼합물에서는 −4.70 dB였다. 목표와 첫 번째 방해 화자의 방향을 모두 올바르게 따라간 혼합물은 학습 3/16, dev 4/16이었다. 동일 입력의 공개 85.pt는 각각 15/16, 14/16, dev +11.09 dB였다. 실제 표적 파형의 교체와 방향 분기의 기울기 전달을 확인했다. CPU 8 optimizer-step, 16 microbatch에서 메모리 절약 경로와 공식 경로의 모델 텐서 749개와 Adam 텐서 2,211개가 동일했다. [방향별 파형·기울기](evidence/inputs/spatex-fixed4-direction-controls.json) · [8-step 동등성](evidence/inputs/spatex-fixed4-8step-cpu.json)
- DiariZen v2의 AISHELL-4 동일 48초 PCM에 PyTorch 2.1.1과 2.8을 적용했다. CPU batch 4에서 posterior 최대 차이 6.68×10⁻⁵, argmax 차이 0, embedding 84개와 최종 RTTM은 바이트 단위 동일했다. 같은 창을 공식 batch 32로도 두 설치에서 실행했다. 21개 chunk의 화자 활동, 84개 embedding 및 최종 13개 turn이 서로 일치했고 batch 4와도 최종 turn이 일치했다. 전체 회의의 등가성은 미확정이다. [2.1.1 batch 32](audit/diarizen-v2-followup/release-batch32.json) · [2.8 batch 32](audit/diarizen-v2-followup/comparison-batch32.json) Dixtral은 LibriSpeechMix 세 조건의 7,860개 recording에 대한 oracle 시간·화자·마스크와 cpWER를 재검사했다. AMI와 NOTSOFAR-1의 미해결 QA 및 요약 조건은 별도다. [DiariZen 중간 출력 비교](audit/diarizen-v2-followup/diag.ktRWQqhJ/receipt.json) · [Dixtral 채점 근거](audit/ready-oracle-followup/FINDINGS.md)
- DiCoW의 4개 미완료 조건은 NSF Small-SDM 및 Libri3Mix both의 oracle/DiariZen 조합이다. 입력 로스터 160/3,000개와 두 설치의 공식 로더를 확인하고, 과거 완료 그룹이 있어야 실행되던 의존성을 제거한 공식 명령을 구성했다. AMI SDM DiariZen의 18.581363은 사전 등록 논문값 18.6과 0.018637%p, checkpoint card의 18.7과 0.118637%p 차이다. [조건 ID·공식 명령·검증](audit/dicow-direct-20261203/README.md)
- 실제 N01 A1 첫 content 16초에서 Community-1·DiariZen·LS-EEND·Nemotron RTTM과 PhaseCoder 6M RAW/causal 방향을 생성했다. SPATEX 85.pt는 같은 시작점 2초에서 8채널 파형을 출력했다. 참가자 1명의 lexical 발화가 250 ms 전체를 차지하고 다른 참가자의 주석과 접촉하지 않는 36프레임의 별도 진단에서, slot probe 방위 대비 Acc@10은 RAW 19/36, causal 35/36이었다. 선택한 단일 구간의 사후 결과이며 전체 녹음의 일반화 성능은 미확인이다. [실시간 비율과 최대 RSS](audit/uma16-inference-20261203/metrics.json) · [방향별 분모와 오차](audit/uma16-inference-20261203/direction.json)
- CPU 프로세스를 실제로 종료하고 PhaseCoder 축소 fixture를 재개한 두 설치에서 최종 파라미터와 AdamW가 동일했다. 재실행한 microbatch는 미커밋 구간에 한정됐다. A/B는 동일 호스트의 별도 설치이며 GPU 커널 및 독립 하드웨어의 전체 학습 검증은 남았다. [PhaseCoder 복원 검증](evidence/inputs/phasecoder-1p5m-resume-cpu.json)
- SPATEX fixed-4 hold 3은 25.22분, peak allocated 4,877 MiB, 누적 2,840 optimizer-step에서 끝났다. 원래 cue 16/16, 변경 cue 2/16, 학습 SI-SNRi +14.20 dB로 Gate 3 실패(12/16 필요)다. 별도의 750-step checkpoint로 B 환경의 500장면 Table 3을 실행했다. A/B의 장면별 CSV가 byte-identical이며 SI-SNRi −2.218839 dB, dIPD 0.918211, dITD 42.625004 µs다. CPU에 이어 GPU AMP에서도 8 optimizer-step과 16개 microbatch의 모델·Adam 텐서가 전부 일치했다. [Gate 3 원본](evidence/inputs/spatex-fixed4-hold3-20261203.json) · [500장면 A/B](evidence/inputs/spatex-fixed4-benchmark-ab-20261203.json) · [GPU AMP 동등성](evidence/inputs/spatex-fixed4-8step-gpu.json)
- Nemotron에서 과거 OOM이 발생한 AMI 12회의 SDM/IHM, AliMeeting 17회의 Far/Near를 CPU에서 검사했다. 원래 카드와 같은 길이로 padding한 단일 행 분할 58개(29회의, 33.78 채널시간)의 전체 입력 feature가 원본·패치 간 바이트 단위로 일치했다. 네 코호트의 12.8초 구간은 FP32 streaming posterior까지 일치했다. GPU에서 전체 회의를 원래 batch로 묶었을 때의 encoder·cache·RTTM 동등성은 여전히 미검증이다. [코호트별 대조와 negative control](audit/nemo-phase-followup/first-cohort-cpu/REPORT.md)
- PhaseCoder 회전 2종에 대한 추가 실험은 배열당 기대 노출량을 1종 기준에 맞췄다. 12,000 step까지 손실과 검증 수치가 이전 실험과 동일하게 재실행됐고, 24,000 step에서 알려진 두 회전의 새 발화 Acc@10이 62.89%에서 88.67%로 올랐다. 같은 모델의 새로운 임의 배열 Acc@10은 4.49%였다. 두 회전을 학습할 수 있으며, 미지 배열로의 전이는 여전히 실패한다. [노출량 통제 학습 곡선](evidence/inputs/phasecoder-1p5m-gates-20261202/gate3-exposure-k2.json)
- LS-EEND는 IB4001과 IB4002의 첫 300초를 비교했다. 정상 IB4001 화자별 solo embedding의 평균 쌍별 cosine 0.1962가 IB4002의 무발화 구간 배경음을 고정 비율로 더했을 때 0.2492로 변했다. 같은 에너지의 백색잡음은 0.2801, 원래 IB4002는 0.8638이었다. 원본과 0을 더한 대조의 logits는 동일했다. 배경음을 더하는 것만으로 centroid가 합쳐진다는 사전 가설을 지지하지 않은 결과다. 공식 DER은 원래 입력으로 유지했다. [사전 정의](audit/lseend-background-followup/PROTOCOL.md) · [파형 대조 결과](audit/lseend-background-followup/result.json)
- 회귀 검사 254/266, 승인 범위 실패 0, 범위 밖 실패 12, negative test 73/73이다. [Acceptance](evidence/inputs/acceptance-test-20261203-0004.json) · [Negative tests](evidence/inputs/acceptance-negative-tests-20261202-2358.json)


지시: "FINAL AUTONOMOUS BASELINE REPRODUCTION DIRECTIVE" (2026-12-02 새벽) → "FINAL 10-HOUR AUTONOMOUS REPRODUCTION"
(2026-12-02 10:00–20:00, 시작 commit dcfa171c6). 기준점: commit 7a7a83c36, 태그 `baseline-4ready-35pass-20261201`
(STRICT READY 4/8, Strict PASS 35/149). 이후 "MASTER DIRECTIVE"(18:49–). 가장 최근 지시의 결과가 맨 위에 있고, 아래로 10시간 지시, 이전 지시(06시 기준) 순입니다.

세 상태를 모델마다 따로 판정합니다. 하나의 성공률로 합치지 않습니다.

- **A. STRICT OFFICIAL REPRODUCTION**: 기존 기준 그대로입니다(공식 코드·가중치·데이터·평가기, A/B 두 설치, 공차 0.10, 독립 재감사,
  freeze, acceptance). 이번 작업에서 판정 코드 5개, `master_evaluation.csv`, 승인 범위, freeze 파일은 **바꾸지 않았습니다**.
- **B. PAPER-FAITHFUL REPRODUCTION**: 공식 구조·checkpoint·평가 데이터를 우선 쓰고, 공식 자료가 빠진 부분은 가장 강한 기술 근거로
  복원한 뒤(실행 전 PROTOCOL.md 등록), 가능한 전체 분할을 실제로 추론·채점하고, 논문 차이와 공식 구현과 달라진 부분을 모두
  공개하며, 독립 재실행 또는 독립 검증을 갖춘 경우입니다. 논문과 수치가 다르다는 이유만으로 거부하지 않습니다.
- **C. IMPLEMENTATION COMPLETE**: 동작하는 모델, 학습된 checkpoint(또는 명확히 구분한 재학습 모델), 재현 가능한 환경, 실제 데이터셋
  평가, 비교 가능한 지표, 추론·채점 명령, 검증과 실패 분석, 재실행 문서를 모두 갖춘 경우입니다. 공개 구성요소 일부만 갖춘 경우는
  **COMPONENT COMPLETE**로 따로 적습니다.

## MASTER DIRECTIVE 결과 (2026-12-02 18:49–21:47 KST, 기준 태그 `baseline-10h-final-20261202`)

지시: "MASTER DIRECTIVE — Complete Reproduction of All Eight Baselines". 21:47에 남은 디스크가 우리 하한 8 GB에 닿아 새 작업을 멈췄습니다. 디스크를 줄인 것은 전부 RECOVER-16 N02 probe-2(시간당 3.69 GB, 21:46 기준 약 75 GB)입니다. 이 녹음은 사용자 승인 없이 멈추거나 지울 수 없어 그대로 두었습니다. 그래서 이번 지시에서 한 일은 Gate 1–4 진단, CPU 분석, 실행 준비까지입니다. 큰 학습(Gate 5)은 시작하지 않았습니다.

### 상태 (지시 14절의 5단계)

| 모델 / 구성요소 | 5단계 상태 | 학습 검증 | 이번 지시에서 새로 확인한 것 |
|---|---|---|---|
| Community-1, DiariZen, Dixtral, DiCoW | **5 STRICT** (승인 범위) | 해당 없음 (공식 checkpoint) | 변경·재실행 없음 (Strict PASS 35/149 보존) |
| Nemotron-3-Diarization | 4 PAPER-FAITHFUL | 해당 없음 | 패치와 원본 차이 표, 불일치 원인, dither 대조 실험 |
| LS-EEND (AMI) | 4 PAPER-FAITHFUL | 해당 없음 | IB4002 오류 위치 (encoder 단계), 공식 구현 오류 없음 |
| SPATEX variable-array | 4 PAPER-FAITHFUL | 해당 없음 | 재실행 없음 (기본 설정 AMP batch 8과 fp32 batch 1을 따로 보고) |
| SPATEX fixed-4, 저자 97.pt | BLOCKED (미공개) | — | — |
| SPATEX fixed-4, 우리 재학습 | 1 ARCHITECTURE IMPLEMENTED | Gate 2b 통과, **Gate 3 미통과** | 학습 경로 = 공식 경로 (optimizer step 2회 비트 동일). 작은 학습셋에서 방향으로 화자를 고르는 능력이 아직 안 생김 |
| PhaseCoder 6M | 4 PAPER-FAITHFUL (RAW) | 해당 없음 | 재실행 없음 |
| PhaseCoder 1.5M, 저자 checkpoint | BLOCKED (미공개) | — | — |
| PhaseCoder 1.5M, 우리 재학습 | 1 ARCHITECTURE IMPLEMENTED | Gate 1·2 통과. Gate 3은 **고정 배열 하나만** 학습됨 | 원인 범위를 좁힘: 여러 배열 형태를 처음부터 배우지 못함 (아래) |
| PhaseCoder LLM, 공식 Gemma | 1 ARCHITECTURE IMPLEMENTED (무작위 작은 Gemma3n, 가중치 없음) | 실제 학습 불가 (licence 403) | 논문 연결 방식 확정, licence 받는 날 쓸 명령 준비 |
| PhaseCoder LLM, Granite 대체 | 학습한 참고 실험, **IMPLEMENTATION COMPLETE 아님** | T1만 공간 정보 사용 | 대조 실험: T2·T4는 공간 정보를 쓰지 않음 |

- 8개 모델 중 IMPLEMENTATION COMPLETE 이상인 것은 7개입니다. PhaseCoder는 6M 구성요소만 해당합니다. PhaseCoder 1.5M, Gemma 전체 시스템, SPATEX fixed-4는 아직 학습이 검증되지 않았습니다.
- 사전 등록 시각이 실제 기록 시각과 다르게 적힌 블록 3개가 있습니다(SPATEX 19:03 → 실제 18:53, PLLM 18:58 → 18:53, LS-EEND 19:12 → 18:57). 모두 실행 전에 기록됐고, 바로 뒤에 정정 줄을 붙였습니다.

### PhaseCoder 1.5M — 학습 실패 원인 분석 (Gate 1–3)

- **Gate 1 (구조): 통과.**
  - 파라미터는 1,533,253개(6M은 6,138,437개)이고, 두 모델은 head 수(2 vs 4)와 block 수(2 vs 5)만 다릅니다.
  - C = 3..8 모두에서 shape가 맞고 값이 유한합니다.
  - 45개 파라미터 텐서 전부에 gradient가 전달되고, AdamW step 1회 뒤 모두 바뀝니다.
- **마이크 embedding 배치(`jnp.repeat` vs `jnp.tile`):**
  - 공개 코드 `phasecoder_model.py:230-237`은 patch p를 채널 p mod C에 대응시키는데, `:225-226`의 `jnp.repeat`는 그 patch에 마이크 ⌊p/33⌋의 embedding을 붙입니다.
  - 그래서 C = 3..8에서 자기 채널의 마이크 embedding을 받는 patch가 33/27/20/17/14/15 %뿐입니다. 기하학적으로 어긋난 배치입니다.
  - 그래도 저자가 학습에 쓴 배치는 이것입니다. 공개 6M은 우리 합성 검증셋에서 `repeat`로 27.1° / 64.6 %, `tile`로 55.1° / 15.1 %입니다.
  - **실패 원인은 아닙니다.** 배열 형태가 무작위일 때 `tile`도 `repeat`과 똑같이 실패합니다.
- **Gate 2 (데이터): 통과.**
  - 특징은 공식 함수와 같습니다(크기 상대오차 2e-7, 위상 4e-4 rad).
  - 레벨 중앙값은 −30 dBFS이고, '음원 없음' 레이블은 버린 예시(5.2 %)에만 붙습니다.
  - 학습·검증 사이에 방, 화자, ESC clip 겹침이 없습니다.
  - 공개 6M은 무작위 배열 81.6 %, 원형 배열 97.3 %로 같은 데이터에서 위치를 잡습니다.
- **Gate 3 (작은 학습셋):**
  - 첫 설계에는 누출이 있었습니다. 같은 조각을 반복해 썼기 때문에 채널을 모두 같게 만든 대조군도 100 %를 맞혔습니다. 그래서 설계를 폐기하고, 누출 없는 설계(무반향, 예시마다 다른 조각, 학습에 안 쓴 조각으로 평가)로 바꿨습니다.
  - **배열 형태 하나로 고정:** 3–6k step 정체 뒤 학습됩니다. 8k step에서 학습에 안 쓴 조각의 Acc@10은 seed별로 47 / 91 / 90 %(등록 loss), 방위각 손실만 쓰면 95 / 40 / 93 %입니다. 학습률 1e-3에서는 한 클래스로 붕괴했습니다.
  - **예시마다 무작위 배열(Gate 3d):** 모든 조건이 무작위 수준(Acc@10 3–8 %)에 머뭅니다. 시험한 조건은 `repeat`·`tile` × 등록 loss·방위각 손실만, 6M 구조를 처음부터 학습, 고정 무작위 배열 8개, embedding 5배, `tile` 30,000 step입니다. 좌표를 바꿔 넣는 대조군에서도 배열 정보를 쓰는 흔적이 없습니다.
- **원인 판단:** 파이프라인 버그가 아니라 서로 다른 배열 형태 사이에서 일반화하는 것을 처음부터 배우지 못하는 문제입니다.
  - 논문도 Small 모델이 "마이크 불변 입력을 제대로 다루지 못했다"고 적었습니다.
  - 아직 섞여 있는 두 요인이 있습니다. 음원 위치가 격자 위인지 연속인지, 배열이 규칙적인 원형인지 무작위인지입니다.
  - 다음 실험은 이 둘을 분리하는 Gate 3e(GPU 약 12분)이고, 그다음 배열 다양성을 점차 늘리는 curriculum 진단입니다. Gate 4는 실행 전에 등록해 두었고, 디스크 때문에 실행하지 못했습니다.
- **다시 시작할 명령:** `.artifacts/outputs/phasecoder-1p5m-retrain-20261202/gates/NEXT-COMMANDS.txt`에 순서대로 있습니다(사본: `evidence/inputs/phasecoder-1p5m-gates-20261202/`).
- **GPU:** 단독 lease로 여러 번 썼고, 결과 파일은 388 KB입니다.

### PhaseCoder Gemma 전체 시스템

- **논문 확정 사항** (v2 tex L300–311, L649–671, L673–1059, 그림 범례, 발표 자막):
  - 모델은 `gemma-3n-e4b-it`이고 revision은 명시되지 않았습니다.
  - 학습하는 부분: 디코더 LoRA, 처음부터 학습하는 공간 projector.
  - 고정하는 부분: Gemma 본체, USM 오디오 encoder와 projection, 텍스트 embedding, PhaseCoder.
  - token 순서: [BSA][공간 188][ESA][BoA][오디오 188][EoA]. BSA/ESA는 쓰이지 않는 어휘 항목을 씁니다.
  - loss는 답 token에만 걸리고, 5단계 curriculum은 데이터 구성과 학습률만 바꿉니다.
  - 명시되지 않은 것: revision, attention mask, chat template 위치, BSA/ESA id, LoRA 대상 목록, padding.
- **공식 자산:** 저장소 HEAD 7db2e47c 그대로이고, Hugging Face에 0건, arXiv는 v1/v2뿐입니다. 비공식 제3자 재현 저장소(Daniellb12/PhaseCoder)가 하나 있지만 공식이 아닙니다.
- **접근:** 18:49 재확인에서도 Gemma 4종 모두 HTTP 403이었습니다. token은 유효합니다. 우회하지 않았습니다.
- **구조 구현:** 무작위로 초기화한 작은 Gemma3n(라이브러리 config 클래스로 직접 생성, gated config 다운로드 없음)에 실제 PhaseCoder-6M token과 실제 오디오를 넣어 확인했습니다(`scripts/pllm_gemma3n.py`).
  - shape, mask, LoRA와 projector에만 gradient가 가는지, 답 token만의 loss, 공간 token이 logit을 바꾸는지를 모두 확인했습니다.
  - transformers 4.55의 오디오 입력 crash는 프로세스 안에서 패치했습니다(수치 변화 없음).
  - 왼쪽 padding을 쓰면 NaN이 나서 batch 1로 둡니다(논문과 같음).
  - KV를 공유하는 층의 k/v LoRA는 학습되지 않는다는 것을 발견했습니다(E4B 245개 모듈 중 30개).
- **licence 받는 날 쓸 명령:** `scripts/gemma_when_licensed.sh check | download <sha> | smoke | train | eval`.
- **자원 예상:**
  - E4B bf16은 GPU 메모리 약 15.8 GiB, per-layer embedding을 CPU로 옮기면 약 11.4 GiB로 EXCLUSIVE lease에서만 됩니다.
  - 다운로드에 15.7 GB가 필요합니다.
  - 학습은 축소 규모 약 5.1 GPU-h, 논문 규모 약 28 GPU-h, 평가 약 2.8 GPU-h입니다.
- **Granite 대체 모델 대조 실험** (등록 후 실행, 합성 데이터 과제당 128개, 채점기 A·B 7e-14 이내 일치):

  | 조건 | T1 방위각 | T2 정확도 | T4 정확도 | 두 화자 분리 r |
  |---|---|---|---|---|
  | 원래 SFT | 19.7° | 55.5 % | 51.6 % | 0.65 |
  | 공간 token 0 | 88.3° | 50.8 % | 39.8 % | −0.07 |
  | 장면 사이 섞기 | 85.0° | 57.8 % | 50.0 % | 0.03 |
  | 배열 +90° 회전 (회전한 정답 기준) | 21.0° | 50.8 % | — | 0.69 |

  - 위치(T1)는 공간 정보를 씁니다. 회전하면 답도 따라 움직입니다.
  - T2·T4는 공간 정보를 쓰지 않습니다. 그래서 지시 14절 기준으로 완료가 아닙니다.
  - 정답 누출 점검은 통과했습니다. T1·T3 prompt에 숫자가 없고, mono 입력은 채널 평균입니다.
  - RSL2019 WER은 "pseudo-reference WER(참고 지표, 논문과 비교 불가)"로 다시 표시했습니다.
  - GPU 24분.

### SPATEX fixed-4 — 학습 경로 검증 (Gate 2b, 3)

- **구조:** fixed-4와 variable-array는 같은 network입니다(`model_params` 동일). fixed-4가 다른 점은 4 cm 간격 4마이크 선형 배열, 센서 위치 오차 없음, 8슬롯 padding, epoch 99와 그 밖의 실행 설정뿐입니다.
- **학습 요소 대조:** loss, 목표 신호 정렬, RIR·SIR, DOA gate, Adam과 plateau schedule, GradScaler, resume을 코드와 대조했습니다(file:line은 `evidence/inputs/spatex-fixed4-gates-20261202.json`).
- **정정:** `train.py:740`이 epoch 0부터 `epochs`까지 포함하므로 논문 학습량은 100 epoch = 1,000,000 장면 = 125,000 step입니다. 우리 750 step은 0.60 %입니다.
- **Gate 2b: 통과.** optimizer step 2회 동안 overlay 경로와 수정하지 않은 공식 경로가 비트 단위로 같습니다. 파라미터 749개, Adam 상태 2,211개, loss, GradScaler 모두 CPU fp32와 GPU AMP에서 확인했습니다.
- **Gate 3 (학습 장면 16개, 1,896 step, GPU 25분씩 3번): 미통과.**
  - loss 0.4915 → 0.1503, 학습 장면 SI-SNRi −7.3 → +9.11 dB로 좋아졌습니다.
  - 하지만 목표 방향을 간섭원 쪽으로 바꿨을 때 간섭원을 꺼내는 경우는 3/16에 그쳤습니다(기준 12/16).
  - 방향을 바꾸면 목표 화자를 억누르는 효과는 14.1 → 26.3 dB로 커졌지만, 출력을 간섭원으로 넘기지는 못합니다.
  - 공개 85.pt는 같은 시험에서 15/16이므로 시험 자체는 유효합니다.
  - 네 번째 연장은 디스크 하한 때문에 GPU를 잡기 전에 철회했습니다. 학습 상태는 `gate3_state.pt`(55.7 MB)로 남겨 두었습니다.
- **Gate 5 (준비만 함):**
  - 약 226 GPU-h(9.4일), checkpoint 5.6 GB가 필요합니다.
  - epoch 하나가 약 2.26시간이라 GPU 30분 규칙과 맞지 않습니다. GPU를 이 학습에만 맡기거나, epoch 중간에 checkpoint를 저장하는 장치(설계와 동등성 점검 E1–E4는 기록함)가 필요합니다. 둘 다 사용자 결정입니다.
- **variable-array:** 다시 돌리지 않았고 허용오차도 바꾸지 않았습니다.

### Nemotron — 패치와 원본 차이, 불일치 원인

- **패치와 원본 차이 표:** `evidence/inputs/nemotron-patch-diff-table-20261202.json`, `.md`.
  - 수식은 두 곳만 다시 썼습니다(STFT를 같은 torch 연산으로 재구성, |X|²를 batch 행 단위로 계산). 비교한 모든 곳에서 값이 같습니다.
  - 바뀐 것은 메모리 할당뿐입니다. NOTSOFAR-1 최대 9.06 → 6.09 GiB이고, AMI card batch는 패치 13.9 GiB, 원본 약 21.4 GiB입니다.
  - 그 밖의 STFT 입출력, padding, batch 구성, precision, posterior, RTTM, DER/SCA는 같습니다.
- **원본과 직접 비교해 비트 동일한 범위:** NOTSOFAR-1 SC 160개 전체(두 환경 모두), AMI [12,16)와 AliMeeting [17,20) 마지막 sub-batch, 패치의 분할 loop, cu12 AMI·AliMeeting(특징 수준).
- **검증하지 못한 범위:** AMI [0,12)와 AliMeeting [0,17) 첫 sub-batch. 원본으로 돌리려면 22 GB 이상 GPU가 필요합니다.
- **불일치 원인:**
  - 화자 수 정의는 카드 채점기(`der.py:221-241`)와 같고, 우리 SCA는 공식 스크립트가 직접 기록한 값과 12조건 모두에서 같습니다.
  - streaming 설정과 입력 채널은 카드 그대로입니다.
  - AliMeeting Near와 NOTSOFAR-1 MHM headset 혼합은 공식 데이터 준비 스크립트에 없어서 우리가 직접 만든 입력입니다. AliMeeting Near의 화자 수 오류는 이 입력 때문이고, threshold에서 97 bf16 단위나 떨어져 있어 부동소수점 효과가 아닙니다.
  - AliMeeting Far 0.64 s B는 부동소수점 효과입니다.
  - 두 환경 A·B는 threshold 근처 반올림이 아니라 streaming 상태를 거치며 갈라집니다.
- **dither 대조 실험(등록 후 1회, 17.6 GPU-min):** AMI SDM 0.32 s에 들리지 않는 1-LSB dither를 넣으니 DER이 13.07 / 13.33 / 15.10이었습니다. 등록 규칙에 따라 INCONCLUSIVE입니다. 카드 값 12.95는 이 범위보다 0.118 낮습니다. 이 조건은 아주 작은 입력 변화로도 DER이 2점까지 움직입니다. 상태는 바꾸지 않았습니다.

### LS-EEND — 오류 위치 분석 (CPU)

- **IB4002 (DER 70.3 %, dev 오류의 16.2 %):**
  - 첫 30초부터 출력 하나가 화자 4명을 모두 맡습니다. block 경계보다 앞이라 경계 효과가 아닙니다.
  - 원인은 encoder 단계에 이미 있습니다. 화자 평균 embedding의 cosine이 0.88–0.99로, 같은 네 사람이 나오는 IB4001(0.05–0.29)과 대조됩니다.
  - IB4002는 34개 회의 중 headset 혼합 잡음이 가장 심합니다(음성 대 침묵 7.5 dB).
  - AMI가 문서로 공개한 IB4002 채널 매핑 오류는 화자 이름만 바꾸므로 DER에는 영향이 없습니다.
- **block 경계와 streaming 상태:** 영향이 없습니다(경계 안 위치별 DER 20.0–22.5).
- **시간 정렬:** 오디오와 reference 정렬이 맞습니다. 채점 hypothesis가 40–50 ms 늦은 것은 공식 채점기(`metrics.py:69`) 동작이라 그대로 둡니다.
- **look-ahead:** 9 frame으로 논문 식과 같습니다.
- **오류가 몰리는 곳:** 긴 침묵 직후, 늦게 등장하는 화자, 0.5초 미만 발화, Idiap 회의입니다.
- **결론:** 공식 구현 오류가 없어 결과(eval 20.993 / dev 21.451)를 유지합니다.

### 결정이 필요한 것

1. **RECOVER-16 N02 probe-2 (긴급):** 01:05부터 녹음이 멈추지 않고 있습니다(rig.py pid 512249, recover16.service).
   - 디스크는 23:55경 가득 찹니다.
   - service가 계속 실행 중이라 recover16.timer에 다음 실행 예약이 없습니다. 그래서 N03(12-03 01:00)이 아예 시작되지 않을 수 있습니다.
   - 녹음 중지 또는 probe-2 이동·삭제를 승인해 주시면, PhaseCoder 1.5M Gate 3e부터 바로 이어서 진행합니다.
2. **Gemma licence 수락**, 그리고 token에 gated repo 읽기 권한이 있는지 확인. 디스크 15.7 GB도 필요합니다.
3. **SPATEX fixed-4 전체 학습:** GPU를 약 9.4일 이 학습에만 맡길지, epoch 중간 checkpoint 장치를 만들지 정해 주세요.
4. **지워도 되는 후보(다시 만들 수 있음, 지우지 않음):** PhaseCoder 1.5M v1 RIR ring 826 MB, SPATEX fixed-4 epoch 0 checkpoint. 둘을 합쳐도 녹음 약 15분 분량이라 근본 해결은 아닙니다.

---

## 10시간 지시 결과 (2026-12-02 10:00–20:00 KST, 시작 commit dcfa171c6)

지시: "FINAL 10-HOUR AUTONOMOUS REPRODUCTION". 이전 작업에서 끝나지 않은 구성요소를 실제로 학습·평가하는 데 집중했습니다. 이전 결과를 다시 확인하는 작업은 하지 않았습니다.

결과마다 이번 작업에서 **새로 실행한 것**인지 **기존 결과를 재사용한 것**인지 구분합니다. 표 두 개에는 이 구분이 `result_origin` 열로 들어 있고, git으로 판정합니다(시작 commit 이후 바뀐 파일이면 새 결과).

### 구성요소별 요약

| 모델 / 구성요소 | 이전 상태 | 이번 C / B / A | 이번 작업에서 실제 실행 | 논문 대비 | GPU-h |
|---|---|---|---|---|---:|
| Community-1, DiariZen, Dixtral, DiCoW | READY | 그대로 (C 예 / B 예 / **A READY**) | 없음 (보호 대상, 재사용) | 기존 PASS 35개 그대로 | 0 |
| Nemotron-3-Diarization | C 예 / B 예 / A 아님 | 그대로 | 동등성 추론 24회 (성능 값은 재사용) | DER 19/24가 두 stack 모두 0.10 이내; DER+SCA 동시 통과 A 14/24, B 15/24, 둘 다 12/24 | 0.36 |
| LS-EEND (AMI) | C 예 / B 예 / A MISMATCH | 그대로 | CPU 진단 2개 (결과 재사용) | eval +0.233 / dev +0.481 DER | 0 |
| SPATEX variable-array | C 예 / B 예 / A 아님 | 그대로 | dITD 진단만 (3,500 장면 결과 재사용) | 31셀 중 30셀이 paper-faithful 허용오차 안, 7/8 조건 PASS (2개는 판단 의존) | 0.17 |
| SPATEX fixed-4, 저자 checkpoint | BLOCKED | BLOCKED (97.pt 미공개) | — | — | 0 |
| SPATEX fixed-4, 독립 축소 재학습 | HARDWARE-BLOCKED | C 구현·학습·평가 완료, 논문 셀 재현 안 됨 | **새로 학습 750 step + 평가** | SI-SNRi −2.22 (논문 13.22) | 2.7 |
| PhaseCoder 6M | COMPONENT COMPLETE / B RAW 예 / A BLOCKED | 그대로 | 없음 (LLM의 고정 encoder로 사용) | RAW RSL dev +0.28°, test −1.37° | 0 |
| PhaseCoder 1.5M, 저자 checkpoint | INCOMPLETE | BLOCKED (미공개) | — | — | 0 |
| PhaseCoder 1.5M, 독립 재학습 | INCOMPLETE (학습 안 함) | INCOMPLETE (모델이 위치를 배우지 못함) | **새로 학습 103k step + 사전 등록 평가** | RSL dev 96.84° / 3.10 % (논문 22.12° / 28.03 %) | 3.77 |
| PhaseCoder LLM, 공식 (Gemma) | INCOMPLETE | BLOCKED (Gemma licence 미수락, HTTP 403; 우회 안 함) | — | — | 0 |
| PhaseCoder LLM, 대체 LLM (Granite Speech 2B) | 없음 | C 축소 규모 완료, 논문 수치 재현 안 됨 | **새로 학습 2,036 step + 평가 4개** | 합성 T1 방위각 19.5° (논문 4.75°), T2 55.3 % (76.8 %); 공간 token 없는 Base는 위치 출력 0.4–3.6 % | 5.02 |

- **A (STRICT):** READY 4/8, Strict PASS 35/149 그대로입니다. 판정 코드, `master_evaluation.csv`, 승인 범위, freeze 파일, binding은 바꾸지 않았습니다. Nemotron은 Strict 라운드를 열지 않았습니다(아래 Nemotron 절). 새로 STRICT READY가 된 모델은 없습니다.
- **B (PAPER-FAITHFUL):** 이전과 같습니다. 7개 모델과 PhaseCoder 6M RAW입니다. SPATEX는 별도 paper-faithful 허용오차 프로토콜로 조건별 판정을 더했습니다. 이 프로토콜은 결과를 안 뒤에 정한 사후 기준이고, 그 사실을 공개합니다.
- **C (IMPLEMENTATION):** 새로 학습한 세 구성요소(SPATEX fixed-4 재학습, PhaseCoder 1.5M 재학습, 대체 LLM)는 모두 저자 가중치가 아닌 **우리 가중치**입니다. 논문 모델과 섞지 않습니다.
  - 세 구성요소 모두 논문 수치를 재현하지 못했습니다. SPATEX fixed-4(학습량 0.6 %)는 SI-SNRi가 −2.2 dB로 혼합 신호보다 나쁘고, PhaseCoder 1.5M은 위치를 배우지 못해 무작위 수준입니다. 대체 LLM은 답 형식과 위치 일부를 배웠지만 논문 Gemma SFT보다 크게 나쁩니다.
  - PhaseCoder 전체 시스템(공식 Gemma LLM)은 여전히 BLOCKED입니다.
- 학습하지 않은 출력은 성능으로 보고하지 않았습니다. random weight도, 크기만 맞춘 모델도 결과로 쓰지 않았습니다.
- 표 두 개를 다시 만들었습니다.
  - `research_baseline/paper_faithful/FINAL_MODEL_TABLE_20261202.csv`: 14행, 구성요소별로 지시 11절의 항목을 모두 담았습니다.
  - `research_baseline/paper_faithful/PAPER_VS_REPRODUCTION_20261202.csv`: 논문 셀별 870행입니다(기존 결과 재사용 715행, 이번에 새로 만든 행 155행: PhaseCoder 1.5M 12, 대체 LLM 132, SPATEX fixed-4 11).
  - 생성 명령: `python3 recipes/final_model_table_20261202.py`, `python3 recipes/final_paper_vs_reproduction_20261202.py`. 차이 열은 결과표에서 계산하며 손으로 적지 않습니다.

### PhaseCoder 1.5M — 독립 재학습 (새로 학습·평가, 실패)

- **이전 상태:** INCOMPLETE(학습 안 함). **이번 상태:** INCOMPLETE. 구현, 학습, 사전 등록 평가는 모두 끝났지만 모델이 위치를 배우지 못해 논문 행을 재현하지 못했습니다.
- **공식 자료:** 마지막 검색에서도 저자 1.5M checkpoint는 어디에도 없었습니다. 그래서 논문을 따라 독립 재학습했습니다(10:25 등록, 학습 전).
- **구현:**
  - 모델: pristine 공식 코드 7db2e47c를 Small 크기로 만들었습니다(1,533,253 파라미터, assert로 확인).
  - 데이터: pyroomacoustics image-source 방, 7–18 cm 공 안에 마이크 3–8개, LibriSpeech train-clean-100 음성, 2단계 잡음은 ESC-50.
  - 손실: CE_az + CE_el + 0.5 CE_dist. 학습은 2단계입니다.
- **학습 규모:** 103,433 step × 512 = 5,300만 조각. 방 25,984개(RIR 51,968개)를 썼습니다. 논문의 약 70만 step 대비 약 15 %이고 RIR 150만 개보다 훨씬 적습니다. GPU 3.77시간(S lease), 최대 1.60 GiB.
- **결과:** 합성 검증셋에서 방위각이 처음부터 끝까지 무작위 수준이었습니다(clean MAE 약 90°, Acc@10 약 5 %, 방위각 CE ≈ ln 37). 레이블 분포, '음원 없음' 클래스, 거리(MAE 2.54 → 1.45 m)만 배웠습니다.
- **진단:** 공개 6M 모델은 같은 합성 검증셋에서 26.7° / 64.6 %로 위치를 잡습니다(마이크 4–8개에서 9.8–20.0°, 3개에서는 실패해 논문 Appendix G와 같은 경향). 고전적인 SRP-PHAT도 우리 레이블을 맞힙니다(중앙값 오차 3.3°).
  - 따라서 채널·좌표 순서, 회전·반사 augmentation, 좌표계, RIR 선택, 격자는 모두 일관되고, 파이프라인 버그가 아니라 **최적화 실패**입니다.
  - 가능한 원인: 학습량 15 %, 2-block/2-head 모델, 마이크 embedding 배치(`jnp.repeat`). 논문도 Small 모델이 "마이크 불변 입력을 제대로 다루는 법을 배우지 못했다"고 적었습니다.
  - 결과를 본 뒤 하이퍼파라미터를 바꾸는 v2 재학습은 하지 않았습니다.
- **사전 등록 평가**(규칙으로 고른 checkpoint s2-004433, CPU, A = B 비트 동일, 독립 재채점 9e-16 이내):

| 조건 | 세트 | 우리 (MAE° / Acc@10 %) | 논문 | 방향을 낸 음성 프레임 비율 |
|---|---|---|---|---|
| RAW | RSL dev | 96.84 / 3.10 | 22.12 / 28.03 | 0.17 % |
| RAW | RSL test | 100.00 / 0.00 | 27.77 / 45.73 | 0.01 % |
| RAW | LOCATA T1+2 | 정의 불가 (방향 출력 0개) | 12.87 / 40.00 | 0 % |
| GAIN | RSL dev | 100.76 / 5.31 | 22.12 / 28.03 | 0.20 % |
| GAIN | RSL test | 97.56 / 6.23 | 27.77 / 45.73 | 0.60 % |
| GAIN | LOCATA T1+2 | 59.24 / 2.78 | 12.87 / 40.00 | 8.4 % |

  - 실제 음성 프레임의 99 % 이상을 '음원 없음'으로 판정합니다. 그래서 비음성 프레임의 오검출도 0 %입니다.
  - 37개 방향 중 최댓값을 강제로 골라도 85–92°로 무작위 수준입니다.
  - CPU RTF 0.005(RSL) / 0.014(LOCATA), 최대 RSS 1.9 GB.
  - 모든 결과 행에 "registered model; synthetic validation azimuth at chance – training did not learn localization"을 붙였습니다. **이 수치를 PhaseCoder-1.5M 성능으로 읽으면 안 됩니다.**
- **남은 것:** 위치를 배우는 1.5M 모델. 논문 전체 일정(약 70만 step, 이 처리 속도로 약 28 GPU-h)이나 저자 checkpoint가 필요합니다.
- **재실행:**
  - 학습: `bash recipes/phasecoder_1p5m_train_20261202.sh`(RIR 생성기 `recipes/phasecoder_1p5m_retrain_20261202.py rirgen --workers 3` 병행).
  - 평가: `bash recipes/phasecoder_1p5m_eval_20261202.sh`.
  - 진단: `recipes/phasecoder_1p5m_diagnose_20261202.py synth|trainbatch`.

### PhaseCoder 공간 오디오 LLM — 공식 Gemma 시스템(BLOCKED)과 대체 LLM(새로 학습·평가)

- **공식 시스템: BLOCKED.**
  - 10:02에 다시 확인했지만 `google/gemma-3n-E4B-it`, `gemma-3n-E2B-it`, `gemma-3-4b-it` 모두 사용자 token으로 HTTP 403이었습니다. 같은 token으로 pyannote gated repo는 200으로 읽히므로 licence를 수락하지 않은 상태입니다.
  - mirror나 다른 계정으로 우회하지 않았습니다.
  - projector, LoRA, BSA/ESA token id, 공간 QA 평가셋도 미공개입니다.
- **대체 LLM(독립 구현, 저자 시스템 아님):** `ibm-granite/granite-speech-3.3-2b` @4ac2f02f를 썼습니다.
  - 고른 이유: Apache-2.0이고 gated가 아니며, LLM hidden 크기가 논문의 D와 같은 2048이고, 6.02 GB weight로 L lease(11 GiB) 안에서 LoRA 학습이 됩니다.
  - 내장 speech LoRA는 고정 weight에 병합했습니다. 표준 PEFT 로딩과 전사 결과·top 예측이 같음을 확인했습니다.
  - 제외한 후보: Qwen2-Audio-7B, Voxtral-Mini-3B, Phi-4-multimodal(weight 9–16 GB로 lease·디스크 초과), Qwen2.5-Omni-3B(연구용 licence).
- **논문에서 그대로 가져온 것(Sec. 3.3, Appendix C·D):**
  - 공식 PhaseCoder-6M을 고정해 썼습니다(공개 checkpoint, state digest가 Track B와 같음). 160 ms hop으로 공간 token 188개를 만듭니다.
  - projector는 처음부터 학습했습니다(256→2048→2048).
  - BSA/ESA는 쓰이지 않는 예약 token 두 개에 대응시켰습니다.
  - LoRA r=8, α=16, dropout 0.1을 LLM 40층 전체의 q,k,v,o,gate,up,down에 붙였습니다(1,400만 파라미터, projector 470만).
  - Appendix D의 system prompt와 질문 변형은 LaTeX 원문에서 그대로 가져왔습니다.
  - 5단계 과제 혼합 비율, batch 1×8, 단계마다 lr 4e-5에서 0으로 선형 감소하는 설정을 따랐습니다.
- **데이터(논문에 없는 부분은 우리 선택, 12:14 학습 전 등록):** LibriSpeech-PC 전사, pyroomacoustics 방, 마이크 8개, 두 화자를 이어 붙인 장면(≤ 30 s)입니다.
  - 학습: train-clean-100, 5,400 장면, QA 11,400개.
  - 검증: dev-clean, 과제마다 32개.
  - 테스트: test-clean, 과제마다 512개. 학습 전에 seed를 고정해 만들었고, 화자가 학습·검증과 겹치지 않음을 코드로 확인했습니다.
  - RSL2019 QA: 과제마다 512개, 학습 전에 만들었습니다. Gemini를 쓸 수 없어 전사 정답은 DiCoW v3.3(CPU, Granite와 독립)으로 만들고 문장별 합의로 정했습니다(녹음 360개 중 355개 일치). 이 정답의 잡음은 baseline과 SFT에 똑같이 작용하며, 한계로 적습니다.
- **학습 규모(축소):** 논문 단계 길이의 0.185배입니다. 370/278/278/555/555 = 2,036 optimizer step, 예시 16,288회입니다(논문은 11,000 step, 88,000회). 크기는 학습 전에 "예상 GPU 시간 ≤ 3시간" 규칙으로 정했습니다.
  - 모델은 5단계 끝 checkpoint로 미리 정했고, 검증 loss는 보고만 합니다.
  - 1단계 검증 loss는 7.01에서 1.37로 내려갔습니다.
- **발견:** 같은 공식 encoder라도 CPU와 GPU의 embedding이 음성 구간에서 다릅니다(평균 |차이| 0.03–0.04, 방위각 argmax 일치 93–95 %). GPU를 full precision으로 돌려도 바뀌지 않고, GPU 재실행은 정확히 반복됩니다. 그래서 LLM이 보는 모든 분할은 GPU embedding을 씁니다. paper-faithful encoder 트랙은 CPU 경로 그대로입니다.
- **평가(등록, 섞지 않음):**
  - "baseline"은 공개 모델(speech LoRA 병합)에 같은 prompt를 주되 공간 token은 넣지 않은 것입니다. 논문의 "Gemma (Baseline)" 행에 해당합니다. "SFT"는 등록 checkpoint에 공간 token을 넣은 것입니다.
  - 지표: 과제 1·3 위치 MAE(방위각·고도·거리), coverage, 화자 수 정확도, 0명 장면의 none 비율, 과제 2 정확도, 과제 3·4 WER, RTF, 최대 VRAM.
  - 채점기 A(jiwer)와 독립 채점기 B를 함께 씁니다.
- **학습:** 2,036 step을 모두 마쳤습니다(16:31). 검증 loss(전체)는 7.011에서 단계 1–5 뒤 1.372 / 1.091 / 0.373 / 0.242 / 0.247로 내려갔습니다. 평가한 모델은 등록 규칙대로 5단계 끝 checkpoint입니다.
- **평가:** 4개 모두 실행했습니다(SFT·baseline × 합성·RSL2019, 16:31–18:25). 디스크 하한 전에 끝났습니다. 채점기 A와 독립 채점기 B가 모든 값에서 같습니다(최대 차이 2.8e-14).

  "SFT"는 학습한 대체 시스템이고 논문의 Gemma SFT 행과 비교합니다. "Base"는 학습 전 대체 모델이고 논문의 Gemma Baseline 행과 비교합니다. Base 행은 SFT 성능이 아닙니다. 괄호 안이 논문 값입니다.

  | 세트 | 행 | T1 MAE 방위각 / 고도 / 거리 | T2 정확도 | T3 WER 평균 / 중앙값 | T3 MAE 방위각 / 고도 / 거리 | T4 정확도(우리 정의) | T4 WER 평균 / 중앙값 |
  |---|---|---|---|---|---|---|---|
  | 합성 | SFT | 19.5° / 8.6° / 1.08 m (4.75 / 3.15 / 0.75) | 55.3 % (76.8) | 14.3 / 3.6 (10.6 / 0.0) | 13.8° / 7.2° / 1.07 m (5.25 / 3.32 / 0.73) | 50.4 % (44.9) | 73.7 / 97.1 (8.8 / 0.0) |
  | 합성 | Base | 111.5° / 30.9° / 2.08 m (74.3 / 83.9 / 1.45) | 1.8 % (48.4) | 15.0 / 2.9 (6.4 / 0.0) | 92.7° / 85.6° / 2.19 m | 47.7 % (39.7) | 102.5 / 100 (23.7 / 8.3) |
  | RSL2019 | SFT | 52.9° / 8.2° / 1.11 m (11.9 / 8.7 / 1.28) | 48.1 % (73.8) | 57.0 / 54.5 (51.8 / 42.9) | 45.9° / 6.9° / 1.16 m (20.1 / 10.1 / 1.51) | 35.4 % (52.7) | 98.0 / 100 (48.4 / 42.9) |
  | RSL2019 | Base | 93.9° / 57.7° / 0.51 m (91.7 / 66.2 / 1.05) | 1.4 % (53.9) | 56.6 / 53.3 (30.6 / 16.7) | 100.6° / 82.4° / 1.33 m (90.1 / 13.5 / 1.32) | 40.6 % (38.1) | 149.8 / 142.9 (42.9 / 35.4) |

  - **해석:** 학습한 대체 시스템은 답 형식과 위치 일부를 배웠지만 논문 수치는 재현하지 못했습니다.
    - 공간 token이 없는 Base는 공간 지시를 무시합니다. 위치를 낸 비율이 0.4–3.6 %이고, T2에 예/아니오로 답한 것은 512개 중 11–13개뿐입니다.
    - SFT 합성 T1의 방위각을 최적 배정으로 다시 맞추면 16.6°, Acc@10 60.5 %입니다. 답 형식 자체의 하한은 2.49° / 2.56° / 0.135 m입니다.
  - **논문 0.10 이내인 셀:** Base RSL T3 거리(1.333 vs 1.32 m) 하나뿐입니다. Base가 위치를 낸 비율이 3.6 %라 우연으로 봅니다.
  - **화자 수와 '음원 없음' 처리(SFT):**
    - 합성 T1: coverage 98.1 %, 화자 수 정답 95.5 %, 0명 장면 12개 모두 "none", 놓친 칸 19개·오경보 4개. T4 "none" 대상은 95.8 % 정답.
    - RSL T1: coverage 66.6 %, 화자 수 정답 40.6 %. 두 녹음 중 하나만 답하는 경우가 많습니다(놓친 칸 330개). 최적 배정으로 보면 방위각 26.1°, 등록된 시간순 읽기로는 52.9°입니다. 0명 장면 10/10 "none".
  - **T4:** 합성 SFT에서 화자 대상 393개 중 96개를 "none"으로 답했고, 나머지도 대부분 다른 화자를 골랐습니다. T4 정확도는 논문에 정의가 없어 우리가 정했습니다.
  - **RSL WER:** 대체 정답(DiCoW 합의 전사, Gemini·TIMIT 문장 없음)으로 채점해 잡음이 있습니다. 두 행에 똑같이 작용합니다.
  - **비용:**
    - 공간 token 단계 RTF 0.005(30 s 장면당 0.14 s).
    - LLM 단계 batch 16: SFT RTF 0.030(합성) / 0.086(RSL), Base 0.110 / 0.292. 단일 stream 0.09–0.23.
    - 최대 VRAM: 학습 6.62 GiB, 평가 10.46 GiB(할당) / 10.87 GiB(예약). 모두 11 GiB 한도 안입니다.
  - **GPU:** lease 5.02시간(학습 2.35, 평가 1.90, smoke와 공간 token 추출 0.59 L, 0.17 S). 디스크 6.88 GB(한도 7 GB).
- **상태:** 공식 시스템("PhaseCoder full LLM system")은 **BLOCKED**입니다. 대체 시스템은 **축소 규모 IMPLEMENTATION COMPLETE**이고, 논문 수치는 재현되지 않았습니다.
- **기록:** `evidence/inputs/phasecoder-llm-20261202.json`, `research_baseline/paper_faithful/phasecoder_llm_20261202.csv`(132행. 재현하지 않은 논문 행 PhaseCoder, Gemma 2-stage, Gemini, Random도 빈 값으로 포함), PROTOCOL.md "Outcome 18:26", 스크립트 사본 `recipes/phasecoder_llm_20261202/`.
- **재실행:** `.artifacts/outputs/phasecoder-llm-20261202/`에서 실행합니다.
  - 학습·재개: `setsid nohup bash scripts/run_train.sh >> logs/train-driver.log 2>&1 < /dev/null &`
  - 평가: `bash scripts/run_eval.sh sft:test baseline:test sft:rsl baseline:rsl`
  - 채점: `cd scripts && for s in test rsl; do ../../../env/dixtral/bin/python -I -B pllm_score.py $s baseline sft && python3 -I -B pllm_score_independent.py $s baseline sft; done && python3 -I -B pllm_record.py`

### SPATEX fixed-4 — 저자 checkpoint(BLOCKED)와 독립 축소 재학습(새로 학습·평가)

- **저자 fixed-4 모델(97.pt):** 여전히 공개되지 않았습니다. Table 3 fixed-4 행과 Figure 2 fixed-array 곡선 11셀은 **BLOCKED(자산)**입니다. variable-array 모델이나 우리 재학습 모델을 이 셀의 결과로 쓰지 않습니다.
- **이전 상태:** 재학습 HARDWARE-BLOCKED(16 GB에서 메모리 부족). **이번 상태:** 축소 재학습은 구현·학습·평가까지 마쳤지만 논문 셀은 재현하지 못했습니다.
- **메모리 부족 해결:**
  - 원인: 블록 6개가 각각 약 2.7 GiB의 activation을 붙잡아 공식 학습 step 하나에 약 17.3 GiB가 필요했습니다.
  - 해결: 공식 코드 밖에 블록 단위 activation checkpointing overlay를 붙였습니다. 공식 모델과 출력, loss, gradient가 같음을 확인했고, step당 4.72 GiB로 줄었습니다. 공식 트리는 학습 뒤에도 깨끗합니다.
- **학습 규모:** 2 epoch, 6,000 장면, 750 optimizer step입니다. 논문은 100 epoch = 1,000,000 장면, 125,000 step이므로 0.60 %입니다(처음에 990,000 / 123,750 / 0.61 %로 잘못 적었다가 `train.py:740`이 마지막 epoch까지 포함한다는 것을 확인하고 바로잡음). 검증 SI-SNRi는 −2.671 → −2.381 dB였고, 등록 규칙에 따라 epoch 1을 골랐습니다.
  - epoch 0이 다른 작업과 GPU를 나눠 쓰는 바람에 lease를 75분 잡아 60분 규칙을 넘었습니다. PROTOCOL에 공개했습니다.
- **평가:** variable-array와 같은 명령·지표로 공개 1_4ch_fixed 500 장면을 평가했습니다. 설치 A에서만 돌렸습니다.

| 셀 | 우리 | 논문 | 차이 |
|---|---:|---:|---:|
| Table 3 SI-SNRi | −2.219 | 13.22 | −15.44 |
| Table 3 dIPD | 0.918 | 0.627 | +0.291 |
| Table 3 dITD | 42.63 | 4.75 | +37.88 |
| Figure 2 SI-SNRi (방향 단서 오차 0/5/10/15°) | −2.218 / −2.212 / −2.229 / −2.222 | 13.238 / 11.423 / 6.468 / 1.279 | −15.46 … −3.50 |
| Figure 2 DOA drift (0/5/10/15°) | 15.07 / 15.15 / 15.58 / 16.16 | 2.070 / 2.507 / 4.241 / 7.142 | +13.00 … +9.01 |

  - 저자의 fixed-4 장면별 결과와 비교하면 평균 |차이|는 SI-SNRi 15.64 dB, dITD 40.0 µs입니다.
  - **독립 재채점(18:31, CPU만):** 공식 CPU 추론 경로(`pact.inference`, torch 2.4.1 fp32, 공식 트리 수정 없음)와 우리 float64 numpy 채점으로 25장면을 다시 계산했습니다. GPU 평가와의 차이는 SI-SNRi 평균 0.00055 dB, 최대 0.0017 dB이고, SNRi는 최대 0.0002 dB입니다. 파형은 저장하지 않았고 기록은 13.6 KB JSON 하나입니다(`evidence/inputs/spatex-fixed4-independent-20261202.json`).
  - 학습량 0.6 %로는 SI-SNRi가 음수입니다. **이 수치를 논문의 fixed-array 모델로 읽으면 안 됩니다.**
- **GPU:** 약 2.7시간(lease 164분: 학습 75.4 + 55.4, 평가 2.3 EXCLUSIVE + 18.9 L, 프로파일링·처리량 측정 11.7). dITD 점검 10분은 variable-array 쪽에 넣었습니다. 최대 메모리는 학습 step 4.72 GiB, 검증 중 8.55 GiB(할당).
- **남은 것:** 논문 규모로 학습하려면 이 GPU에서 약 225 GPU-h(약 9.4일)가 더 필요합니다. 아니면 저자 97.pt가 있어야 합니다.
- **재실행:**
  - 학습: `SPATEX_RETRAIN_EPOCHS=2 bash recipes/spatex_fixed4_retrain_20261202.sh` (checkpoint가 있는 epoch는 건너뜀).
  - 평가: `bash recipes/spatex_fixed4_eval_20261202.sh`.
  - 정리: `.artifacts/env/spatex-gpu/bin/python -I recipes/spatex_fixed4_collect_20261202.py`.

### SPATEX variable-array — 셀 점검, paper-faithful 허용오차, dITD (기존 결과 재집계 + dITD 진단)

- **이전 상태:** C 예 / B 예 / A READY 아님. **이번 상태:** 같음. 3,500 장면 A/B 결과는 다시 돌리지 않았습니다.
- **31셀 점검:** 등록 허용오차가 있는 19셀은 A·B 모두 Strict 허용오차 안입니다(최대 |차이| 0.020 dB). 나머지 12셀은 PESQ ≤ 0.0035, dIPD ≤ 0.0038, dILD ≤ 0.0005, Pres@5 ≤ 0.4 %p, dITD 0.27–0.46입니다.
- **Strict:** `master_evaluation.csv`의 SPATEX 42행은 그대로 BLOCKED_ASSET입니다. 12셀은 등록된 Strict 허용오차가 없어 기준을 바꾸지 않는 한 그 셀이 속한 조건은 통과할 수 없습니다.
- **paper-faithful 허용오차 프로토콜(10:28 등록, 결과를 안 뒤에 정한 사후 기준임을 공개):**
  - (a) 등록 허용오차 19셀은 그대로 씁니다.
  - (b) PESQ 0.10, dIPD 0.010 rad, dILD 0.010 dB, Pres@5 1.0 %p. 논문 표시 자릿수의 10단위로, 등록된 SI-SNRi·STOI 허용오차와 같은 비율입니다.
  - (c) dITD는 같은 모델을 정당하게 두 번 실행했을 때 장면별 차이의 3 sd/√N입니다. 4ch fixed는 GPU fp32 batch 1로 500장면 전부를 써서 0.544, 2-8 matched는 25장면 표본으로 추정해 1.146, 9-10 unmatched는 0.166입니다.
  - 결과: 31셀 중 30셀이 안에 들어옵니다. 8조건 중 7조건이 PAPER-FAITHFUL PASS입니다. 그중 4ch fixed와 2-8 matched는 dITD 허용오차에 판단이 들어가 **JUDGMENT-DEPENDENT**로 표시합니다. 9-10 unmatched는 dITD(|차이| 0.464 > 0.166) 때문에 NOT PASS입니다.
  - 사후 결정 등록부 `research_baseline/paper_faithful/post_hoc_decisions_20261202.json`에 추가했습니다.
- **dITD 원인 분석:** 지표 구현(numpy/scipy/torch, cuFFT vs CPU에서 lag 변화 0), 정확한 동점(0건, argmax 규칙이 작동할 일이 없음), 보간(없음), 표본화율, 집계는 원인이 아닙니다.
  - 차이는 거의 같은 두 GCC-PHAT 봉우리 사이에서 lag가 한 칸씩 뒤집히는 실행 수치 문제입니다.
  - 1_4ch_fixed를 GPU fp32 batch 1로 돌리면 500/500장면이 저자 값과 같습니다. release 기본값인 AMP batch 8은 13장면이 다릅니다.
  - 논문과 맞는 설정을 골라 쓰면 그것 자체가 결과를 보고 고르는 것이므로 아무것도 바꾸지 않았습니다.
- **감사 지적:** SPX-M3 해결, SPX-M4는 paper-faithful 트랙에서 해결, SPX-M1 일부 해결, SPX-M2는 Strict에서 그대로입니다(사용자 결정).
- **GPU:** 10분(dITD 진단, S lease, 최대 1.19 GiB).
- **기록:** `evidence/inputs/spatex-paperfaithful-tolerance-20261202.json`, `evidence/inputs/spatex-ditd-20261202.json`.
- **재실행:** `python3 -I recipes/spatex_paperfaithful_20261202.py`; `bash recipes/spatex_ditd_gpu_20261202.sh`; `python3 recipes/spatex_ditd_20261202_evidence.py`.

### Nemotron-3-Diarization — 16 GB 패치와 공식 기본 경로의 동등성 (새로 실행)

- **이전 상태:** C 예 / B 예 / A READY 아님. **이번 상태:** 같음.
- **새로 한 일:** 16 GB 메모리 패치(`tools/nemotron_lean_frontend.py`)와 **수정하지 않은 카드 기본 경로**를 12쌍에서 직접 비교했습니다.
  12쌍 모두 같았습니다: 특징(valid+padded) 비트 단위, posterior와 RTTM 동일, NeMo DER/SCA/MAE 비트 단위.
  spy로 패치가 실제로 실행됐음을 확인했습니다(torch.stft 0회 호출, lean featurizer가 인스턴스에 바인딩).
  - 비교 범위: NOTSOFAR-1 SC 전체(30.4 s, 1.04 s; cu13·cu12 모두 카드 명령 그대로), AMI SDM과 AliMeeting Far의 마지막 카드 sub-batch, AMI SDM 전체(3000 경로).
  - 이전 "31/31"은 저장된 max_batch_dur=3000 실행과의 비교였고, 기본 경로와의 직접 비교는 이전에는 NOTSOFAR-1 SC "10/10"뿐이었습니다. 이번에 그 구분을 기록했습니다.
  - 남은 한계: AMI([0,12))와 AliMeeting([0,17))의 첫 카드 sub-batch는 수정 없이 약 21 GiB가 필요해, cu13에서는 기본 경로 기준값이 없습니다(3000 경로를 통한 이행 관계로만 연결).
- **코드 차이 분류:** 장치 배치, 텐서 수명, empty_cache, 도달 불가 분기 보호가 대부분입니다. 값이 바뀔 수 있는 두 곳(torch.stft → 같은 ATen 연산, |X|²를 행 단위로 계산)도 비교한 곳에서는 모두 비트 단위로 같았습니다.
- **DER+SCA 동시 통과 수(새 실행 없이 기존 결과로 계산):** A 14/24, B 15/24, 둘 다 12/24.
  - CUDA/PyTorch stack에 따라 달라지는 실패: AMI SDM 1.04/0.64/0.32 s DER, NOTSOFAR-1 SC.
  - 입력 정의가 원인인 실패: AliMeeting Near 화자 수(세 환경 모두 19/20 vs 카드 18/20), NOTSOFAR-1 MHM 화자 수(우리 headset 합성은 짝을 이룬 세션을 같게 만들어 짝수 합계만 가능한데 카드 값 127/127/119는 홀수).
- **Strict 결정:** Strict 라운드를 열지 않았습니다.
  - 패치는 공식 함수 4개와 torch.stft 호출을 바꾸므로 "카드 명령"이 아니고, 기존 기록 유형으로 담을 수 없습니다. 인정하려면 새 기준 등록과 판정 코드(`tools/results.py`) 변경이 필요합니다.
  - 판정 코드를 바꾸면 READY 4개 모델의 재감사 binding이 모두 무효가 됩니다.
  - 그렇게 해도 승인 범위 8조건 중 최대 4개만 통과하므로 Nemotron은 READY가 될 수 없습니다(AMI SDM 1.04/0.64/0.32 s DER는 어느 경로로도 실패).
- **실제 실행:** 학습 없음. 추론 24회(공식 checkpoint, 동등성 확인용). 성능 값은 하나도 바꾸지 않았습니다.
- **GPU:** 21.8분(0.36 GPU-h, EXCLUSIVE lease 10:14–10:49). 최대 VRAM: 수정 없는 NOTSOFAR-1 카드 경로 9.06 GiB, 패치 ≤ 6.09 GiB.
- **기록:** `evidence/inputs/nemotron-equivalence-20261202.json`, PROTOCOL.md "Outcome 2026-12-02 10:56 KST".
- **재실행:** `bash recipes/nemotron_equivalence_20261202_gpu.sh`; `python3 tools/nemotron_equivalence_diff_20261202.py`; `python3 tools/nemotron_equivalence_record_20261202.py`.

### LS-EEND — 남은 차이 분석 (CPU 진단만 새로 실행)

- **이전 상태:** C 예 / B 예 / A MISMATCH. **이번 상태:** 같음. paper-faithful 결과(eval 20.993 / dev 21.451, 논문 20.76 / 20.97)는 다시 돌리지 않았습니다.
- **새로 한 일:** 가설 13개를 확인했습니다. 등록한 진단 2개만 실제로 추론했습니다.
  - D2(float32 pipe reader): eval 20.992 / dev 21.452. reader 효과 −0.0006 / +0.0009.
  - D1(SoX 14.4.1): eval 21.065 / dev 21.429. eval은 논문에서 더 멀어지고 어느 차이도 줄지 않았습니다.
  - 같다고 확인한 것: SoX 14.4.2 원본 빌드와 Ubuntu 빌드(PCM 34/34 동일), Kaldi s5c 경로(34/34), 원본 16 kHz 파일, reco2dur와 경계, 10 ms 격자, librosa 0.9.2 vs 0.10.2(특징 비트 동일), BUT reference 이력(2020-12-23 이후 변경 없음), pyannote 지표 버전, checkpoint 하이퍼파라미터.
- **차이가 있는 곳:** 화자 할당입니다. oracle SAD 차이(+0.65 / +1.10)가 raw 차이보다 커서 음성 검출이 아니라 혼동·겹침 쪽입니다. IB4002 한 회의가 dev 오류의 16 %입니다(DER 70.3 %, 한 head가 모든 화자를 맡음).
- **결론:** 공식 근거가 있는 오류는 찾지 못했습니다. 고칠 것이 없어 등록한 수정도, 재실행도 없습니다. 남은 차이는 공개되지 않은 항목(저자의 8 kHz 파일: SoX 계열과 dither, Table VII checkpoint 동일성, max_speakers 불일치, GPU 연산)으로 남깁니다.
- 100 ms preliminary_DER은 쓰지 않았고, S=4/5/8을 다시 돌리지 않았습니다.
- **GPU:** 0(CPU만). 디스크 148 MB.
- **기록:** `evidence/inputs/lseend-gap-20261202.json`, PROTOCOL.md "Outcome 2026-12-02 11:05 KST".
- **재실행:** `bash recipes/lseend_gap_20261202.sh`; `bash recipes/lseend_gap_20261202_d2.sh`; `.artifacts/env/lseend/bin/python -I recipes/lseend_gap_20261202_record.py`.

### STRICT READY 4개 (Community-1, DiariZen, Dixtral, DiCoW) — 변경 없음

코드, checkpoint, 범위, master, frozen manifest, binding, 기준, 결과를 바꾸지 않았습니다. 재추론과 재감사도 하지 않았습니다. 표의 수치는 모두 기존 결과입니다.

### 자원, 사건, 규칙 위반

- **GPU:** 이번 작업에서 사용한 lease 시간은 아래와 같습니다. GPU는 RTX 5080 16 GB 한 장이고, 세 lease(EXCLUSIVE / L ≤ 11 GiB / S ≤ 2.5 GiB)로 나눠 썼습니다.

  | 작업 | lease | GPU-h | 최대 VRAM |
  |---|---|---:|---|
  | Nemotron 동등성 | EXCLUSIVE | 0.36 | 9.06 GiB |
  | SPATEX dITD 진단 | S | 0.17 | 1.19 GiB |
  | SPATEX fixed-4 재학습·평가 | L(+EXCLUSIVE 2.3분) | 2.7 | 8.55 GiB(할당) |
  | PhaseCoder 1.5M 재학습·진단 | S | 3.77 | 1.60 GiB |
  | PhaseCoder 대체 LLM 학습·평가 | L(+S 0.17) | 5.02 | 10.46 GiB(평가), 6.62 GiB(학습) |
  | **합계** (lease 시간의 합; L과 S는 동시에 쓰였으므로 벽시계 시간보다 큼) | | **12.0** | |

- **RAM 경보(10:18):** MemAvailable이 6.7 GiB로 떨어졌습니다. 원인은 PhaseCoder 1.5M의 RIR 생성기 6 worker와 LS-EEND 추론 4개 동시 실행이었습니다. 우리 RIR 생성 프로세스를 멈춰 24.7 GiB로 회복했고, 이후 RIR 생성기는 ≤ 8 GB·3 worker·image order 100, LS-EEND는 동시 2개 이하로 제한했습니다. 잃은 데이터는 없습니다(생성 중이던 RIR만 버림).
- **60분 규칙 초과:** SPATEX fixed-4 epoch 0가 GPU를 다른 작업과 나눠 쓰는 바람에 L lease를 75분 잡았습니다. 공식 trainer가 epoch 끝에서만 checkpoint를 쓰기 때문입니다. 공개했고, 이후 epoch 수를 2로 줄였습니다(검증 값을 보기 전, lease 시간만으로 결정).
- **실수 한 건:** 상태 파일을 커밋하면서 `git commit -a`로 사용자의 RECOVER-16 작업 파일 3개(`uma16-data-gen/README.md`, `dataset_gen_plan.pptx`, `nights.json`)를 함께 커밋했습니다. 곧바로 그 커밋을 되돌려 해당 파일을 원래의 미커밋 상태로 돌려놓았고, 파일 내용은 바뀌지 않았습니다. 이후 커밋은 모두 경로를 명시해서만 했습니다.
- **디스크:** 이번 작업이 새로 쓴 양은 약 13.9 GB입니다(JAX GPU 환경 4.3 GB, 대체 LLM 6.9 GB, PhaseCoder 1.5M 1.7 GB, SPATEX 0.2 GB, Nemotron 0.6 GB, LS-EEND 0.15 GB). 한도 15 GB 이내입니다. 디스크 감소의 대부분은 RECOVER-16 N02 probe-2입니다(아래).
- 유료 클라우드, 비용 지출, root 명령, 재부팅, 외부 장비 접근, 인증 우회, 메일 발송, remote push, main 병합은 하지 않았습니다. 데이터는 하나도 지우지 않았습니다(RSL2019 원본 archive 18 GB 포함).

### 사용자 결정이 필요한 것

1. **RECOVER-16 N02 probe-2 (긴급).** 01:00 probe가 스피커를 찾지 못한 뒤 01:05부터 UMA-16 녹음을 멈추지 않고 계속하고 있습니다(`uma16-data-gen/data/N02_2026-12-02/probe-2`, rig.py pid 512249). 15:22에 50 GB였고 시간당 약 3.7 GB씩 늘어납니다.
   - 16:04 기준 여유 공간은 28 GB입니다. 이번 작업의 하한 20 GB에는 18:15경 닿습니다.
   - 이대로면 자정 무렵 디스크가 가득 차고, N03(12-03 01:00)은 필요한 약 31 GB를 확보하지 못합니다.
   - 지시에 따라 건드리지 않았습니다. 멈출지, probe-2 파일을 지울지 결정해 주세요.
2. **Gemma licence.** `google/gemma-3n-E4B-it` 등의 licence를 Hugging Face에서 수락하면 공식 LLM 경로를 다시 시도할 수 있습니다. 다만 projector·LoRA·QA 평가셋은 여전히 미공개이고, 논문 규모 학습에는 80 GB급 GPU가 필요합니다.
3. **Strict 기준 (선택).**
   - Nemotron: 16 GB 패치 경로를 Strict에 인정하려면 새 기준 등록과 판정 코드 변경이 필요합니다. 그러면 READY 4개 모델의 재감사 binding이 무효가 되고, 그렇게 해도 8조건 중 최대 4개만 통과합니다. 권장하지 않습니다.
   - SPATEX: 허용오차가 등록되지 않은 지표(dIPD·dITD·dILD·PESQ·Pres@5)를 Strict에 넣을지 결정해야 합니다.
4. **정리 후보(지우지 않았음).** 이번 작업에서 만든 것 중 다시 만들 수 있는 파일입니다.
   - PhaseCoder 1.5M RIR ring 826 MB(seed로 재생성 가능).
   - SPATEX fixed-4 epoch 0 checkpoint.
   - 지우려면 확인해 주세요.

### 남은 구성요소와 필요한 조건 (10시간 지시 종료 시점)

| 구성요소 | 상태 | 필요한 것 |
|---|---|---|
| PhaseCoder 1.5M | 저자 checkpoint 미공개, 독립 재학습은 위치를 배우지 못함 | 저자 checkpoint, 또는 논문 일정(약 70만 step, 이 GPU에서 약 28 GPU-h) |
| PhaseCoder Gemma LLM | BLOCKED | Gemma licence 수락(사용자), projector·LoRA·QA 평가셋 공개, 논문 규모 학습에는 80 GB급 GPU |
| PhaseCoder Strict | BLOCKED | 평가 목록, speech-frame 규칙(미공개) |
| SPATEX fixed-4 | 저자 97.pt 미공개, 축소 재학습 재현 안 됨 | 97.pt, 또는 논문 규모 학습(약 225 GPU-h, 메모리 문제는 해결됨). 재학습 평가는 설치 A GPU만 돌렸습니다. 독립 CPU 재채점(25장면)은 일치합니다 |
| SPATEX Strict | READY 아님 | 미등록 지표 허용오차에 대한 사용자 결정 |
| Nemotron Strict | READY 아님 | 24 GB 이상 GPU, 또는 판정 코드 변경 승인(권장하지 않음, 최대 4/8) |
| LS-EEND | MISMATCH | 저자 정보(8 kHz 파일, dither, max_speakers, Table VII checkpoint) |

### 재개와 Git

- branch `baseline-community-ready`, 로컬 commit만 했습니다. remote push와 main 병합은 하지 않았습니다(이번 지시에서 금지).
- 진행 기록과 재개 명령: `FINAL_DIRECTIVE_STATE.md`의 "FINAL 10-HOUR AUTONOMOUS REPRODUCTION" 절. 모델별 재실행·재개 명령은 위 각 절과 `FINAL_MODEL_TABLE_20261202.csv`의 `rerun_command`, `resume_command` 열에 있습니다.
- 사전 등록과 결과: `PROTOCOL.md` 1857행 이후(Nemotron 10:10, LS-EEND 10:15, SPATEX fixed-4 10:19와 수정 3건, PhaseCoder 1.5M 10:25, SPATEX 허용오차 10:28, PLLM 12:14, 각 Outcome 블록).

---

아래는 이전 지시(2026-12-02 06시 기준)의 결과입니다. 위 10시간 지시 결과가 우선합니다.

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
  7a7a83c36 이후 한 줄도 바뀌지 않았습니다(`git diff --stat 7a7a83c36 HEAD -- <보호 파일>` 결과 변경 0줄).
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
