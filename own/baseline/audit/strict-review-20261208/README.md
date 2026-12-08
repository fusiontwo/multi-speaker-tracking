# 8개 베이스라인의 발표값과 구현값

2026년 12월 8일 원장의 126조건·283지표를 집계했다. Gemma의 추가 24셀은 마지막 표에 있다. 본문 수치는 최대 소수점 여섯 자리로 표시하며 원장의 문자열을 십진수로 읽어 판정했다. 각 행의 오차는 발표값과의 절대차다. 백분율의 차이는 %p로 읽는다. —는 값이 없음을 뜻한다. [모델별 Excel](paper-vs-implementation.xlsx) · [정밀값·A/B별 초과분·근거 CSV](metrics.csv) · [원래 판정 원장](../../FINAL_REPRODUCTION_LEDGER.csv) · [판정 규칙](../../PROTOCOL.md)

출판 수치 307셀을 보존된 원 논문 표·본문, 고정 모델 카드 또는 Figure 2 원시 자료에 다시 대조했다. Nemotron의 24개 DER는 논문과 카드 양쪽에서 교차 확인했다. 0.64초 전체 DER 및 화자 수·화자별 지표의 표적은 모델 카드에서 가져왔다. Community-1의 표적은 공개 카드이고, DiCoW AMI SDM 추정 화자의 표적은 논문 18.6%다. 이 조건의 체크포인트 카드에는 18.7%가 적혀 있다. [원본 행·파일 해시 검산](source-check.json) · [DiCoW 출처별 수치](../../evidence/inputs/dicow-published-targets.json)

## 공차만 적용한 조건별 집계

| 모델 | 등록 조건 | 지표 | Strict PASS | 양쪽 충족 | 양쪽 평가·초과 | 공차 일부 미등록 | 한쪽·일부 측정 | 측정값 없음 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Community-1 | 12 | 12 | 6 | 6 | 2 | 0 | 0 | 4 |
| DiariZen | 16 | 16 | 10 | 10 | 4 | 0 | 0 | 2 |
| DiCoW v3.3 | 20 | 20 | 16 | 19 | 1 | 0 | 0 | 0 |
| Dixtral_QA | 10 | 10 | 3 | 3 | 0 | 0 | 3 | 4 |
| Nemotron-3 | 32 | 140 | 0 | 12 | 11 | 0 | 1 | 8 |
| LS-EEND | 17 | 30 | 0 | 0 | 4 | 0 | 0 | 13 |
| SPATEX | 12 | 42 | 0 | 5 | 0 | 3 | 0 | 4 |
| PhaseCoder | 7 | 13 | 0 | 0 | 4 | 0 | 0 | 3 |
| 전체 | 126 | 283 | 35 | 55 | 26 | 3 | 4 | 38 |

양쪽 충족은 모든 지표의 최종 A/B 실측값과 등록 공차가 있고 전부 공차 안인 조건이다. 일부만 측정했거나 공차가 비어 있으면 이미 관측한 오차가 커도 해당 열에 집계한다. 각 열은 상호 배타적이다. CSV의 component 및 followup은 다른 경로로 얻은 보조 측정이며 빈 최종값을 대신하지 않는다.

## 공차 민감도

각 조건의 모든 지표와 A/B를 유지하고 백분율 지표에만 동일한 추가 여유를 적용했다. 다른 단위의 공차는 원래 값으로 계산한다. 합계는 수치 일치 조건 수이며 Strict 판정에는 반영하지 않았다.

| 추가 여유 (%p) | 수치 일치 조건 | 기존 공차에 비해 추가로 들어오는 조건 |
|---:|---:|---|
| 0 | 55/126 | — |
| 0.001 | 56/126 | DiCoW v3.3 NOTSOFAR-1 Small-SDM oracle tcpWER, 5 s collar |
| 0.005 | 57/126 | Nemotron-3 AMI Test SDM 1.04 s, DiCoW v3.3 NOTSOFAR-1 Small-SDM oracle tcpWER, 5 s collar |
| 0.020 | 58/126 | Nemotron-3 AMI Test SDM 1.04 s, Nemotron-3 AMI Test SDM 0.64 s, DiCoW v3.3 NOTSOFAR-1 Small-SDM oracle tcpWER, 5 s collar |
| 0.050 | 58/126 | Nemotron-3 AMI Test SDM 1.04 s, Nemotron-3 AMI Test SDM 0.64 s, DiCoW v3.3 NOTSOFAR-1 Small-SDM oracle tcpWER, 5 s collar |
| 0.100 | 61/126 | Community-1 RAMC test collar 0, overlap included, Nemotron-3 AMI Test SDM 1.04 s, Nemotron-3 AMI Test SDM 0.64 s, DiariZen AISHELL-4 test WavLM Large 80%, 16 s, 2-speaker overlap, DiariZen AISHELL-4 test WavLM Large 80%, 16 s, 4-speaker overlap, DiCoW v3.3 NOTSOFAR-1 Small-SDM oracle tcpWER, 5 s collar |

## Strict PASS 기준 검토

등록 단위는 모델·체크포인트·데이터 분할·실행 조건이다. 각 지표는 두 설치 모두에서 원장에 등록된 절대 공차 이하여야 한다. DER·WER·정확도는 통상 0.10%p, 분리 점수 0.10 dB, 방위 오차 0.10°, STOI 및 화자 수 MAE는 0.01이다. 공식 입력 채널·전체 녹음·참조·가중치·전처리·디코딩·scorer·추론 재실행 근거도 요구한다. 승인된 35조건 중 PASS는 27건이며, 사후에 채택한 근거를 제외하면 전체 29/126, 승인 범위 21/35다. 수치 민감도 분석에는 126개를 그대로 포함했다. [Acceptance policy](../../PROTOCOL.md) · [사후 결정 목록](../../research_baseline/post_hoc_decisions.json)

연구 운영에는 현재 Strict 열과 함께 위의 수치 충족 열, 절대 오차 및 프로토콜 확인 여부를 함께 쓰는 것이 적합하다. 작은 경계 차이만 남은 결과에는 원래 점수·공차 초과분·오류 한 건의 크기를 기록하고, 수치가 이미 충족된 조건은 동일 학습을 반복하기보다 남은 입력·배치·채점 근거를 확인하는 편이 적절하다. 향후 새로운 허용치를 설계한다면 데이터셋의 이산 해상도, 공개값의 자릿수 및 회의 단위 변동성을 반영해 결과를 보기 전에 정할 수 있다. 현재 기록에는 새 기준을 소급 적용하지 않았다.

## 수치 일치와 Strict 판정이 갈리는 이유

- 현행 양쪽 수치 충족 55건 중 Strict PASS는 35건이다. 남은 20건은 DiCoW 3건, Nemotron 12건, SPATEX 5건이다. DiCoW는 전체 A/B 디코딩과 재채점을 완료했지만 동결 프로토콜 승인 근거가 부족하다. Nemotron은 11건의 설치·배치 대조와 1건의 원본 MHM 혼합 명세, SPATEX는 논문 당시 실행 설정 등의 문제가 남는다. [DiCoW 판정](../../audit/completion-20261203/dicow/adjudication.md) · [검증 범위](../../FINAL_MODEL_READINESS.md)
- DiCoW NOTSOFAR-1 oracle은 235,740단어 중 오류 37,482개다. 참조 16.0%와의 절대차 0.100279969%p 중 공차 초과는 0.000279969%p다. 같은 분모에서 오류가 1개 더 생기면 0.0004242%p 증가해 공차 안에 든다. 그 한 단어를 이유로 디코더를 조정할 과학적 근거는 없다. [정수 오류 수](../../audit/completion-20261203/dicow/nsf-oracle-a.json) · [논문값과 모델 카드 비교](../../evidence/inputs/dicow-published-targets.json)
- Nemotron은 논문 Table 1의 전체 DER 외에 모델 카드의 화자 수 정확도(SCA), 화자 수 MAE, 일부 데이터의 인원수별 DER도 모두 요구한다. 최종 A/B DER가 있는 공개 23조건 중 전체 DER만 보면 18조건이 등록 공차 안이다. AliMeeting Near 30.4초는 별도 component A/B 6.41007/6.41984%까지 보면 19/24다. 논문 Table 1에 실제 실린 세 latency에 한정하면 접근 가능한 18조건 중 원장 최종 양쪽 DER가 있는 17조건에서 13건, 별도 component까지 포함하면 14/18이다. 20회의 SCA는 회의 1개가 5%p이고 160회의 SCA는 0.625%p다. 이때 0.10%p는 사실상 같은 수의 회의에서 화자 수를 맞히라는 기준이다.
- Community-1 MSDWild의 발표 22.8%와 기존 경로 23.416193%는 공차 밖이고, 별도 8월 공개판 22.846463%는 안이다. 당시 revision이 미확인이다. DiariZen AISHELL-4의 repeatable SoX는 2화자 9.939412%, 4화자 10.049998%로 두 설치가 일치한다. 각각의 발표값 9.8%, 10.1%에 대해 4화자만 수치상 충족한다. 두 개입 모두 등록 경로와 구분했다. [MSDWild 교차 채점](../../audit/resolution-20261207/community-cross-score.json) · [AISHELL-4 대조](../../audit/resolution-20261207/diarizen-repeatable.json)
- SPATEX 공개 variable-array에서 등록 공차가 있는 19/19 지표가 양쪽 모두 충족한다. 나머지 12개 지표는 등록 공차가 비어 있다. Figure 2의 긴 표적 소수는 저자 공개 signed-offset CSV에서 묶어 계산한 값이다. [공개 평가셋 점수](../../research_baseline/paper_faithful/spatex_official_20261202.csv) · [Figure 2 표적 계산](../../evidence/inputs/spatex-figure2-targets.json)
- LS-EEND의 AMI 4개 DER는 약 0.233–1.097%p 차이가 나고, Dixtral NOTSOFAR-1은 약 1.377%p 차이가 난다. PhaseCoder의 LOCATA는 평가 분모를 바꾸면 고정한 예측의 정확도가 달라진다. 일부 산출물은 논문보다 더 좋아 보여도 동일 프로토콜의 증거가 필요하다. [LOCATA 분모 비교](../../audit/final-20261206/locata-populations.json)

## 모델별 전수 대조

동일한 데이터셋의 여러 지표는 같은 조건 ID를 공유한다. 양쪽 최대 초과는 관측된 A/B 중 큰 절대오차에서 해당 공차를 뺀 양의 부분이다. 한쪽만 실행한 경우에도 관측한 쪽의 초과는 표시한다. 공차·실측이 없으면 —로 표시한다. 양쪽 모두 공차 안이어도 등록 상태가 다를 수 있다. 단일 물리 호스트의 두 설치이며 값이 같은 것 자체가 PASS 요건은 아니다.

### Community-1

[고정 모델 카드](https://huggingface.co/pyannote/speaker-diarization-community-1/blob/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee/README.md)

| 데이터셋 · 조건 | 발표 위치 | 지표 (단위) | 발표값 | 구현 A | 구현 B | 절대차 A / B | 공차 | 최대 초과 | 현행 상태 |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| AMI test · sdm | Release card benchmark | DER_percent (% (차이 %p)) | 19.9 | 19.908608 | 19.908608 | 0.008608 / 0.008608 | 0.1 | 0 | PASS |
| AMI test · ihm | Release card benchmark | DER_percent (% (차이 %p)) | 17 | 17.048544 | 17.048544 | 0.048544 / 0.048544 | 0.1 | 0 | PASS |
| AISHELL-4 test · microphone 1, collar 0, overlap included | Release card benchmark | DER_percent (% (차이 %p)) | 11.7 | 11.691139 | 11.691139 | 0.008861 / 0.008861 | 0.1 | 0 | PASS |
| AliMeeting test channel 1 · collar 0, overlap included | Release card benchmark | DER_percent (% (차이 %p)) | 20.3 | 20.320828 | 20.320828 | 0.020828 / 0.020828 | 0.1 | 0 | PASS |
| VoxConverse v0.3 test · collar 0, overlap included | Release card benchmark | DER_percent (% (차이 %p)) | 11.2 | 11.142851 | 11.142862 | 0.057149 / 0.057138 | 0.1 | 0 | PASS |
| MSDWild few.val · collar 0, overlap included | Release card benchmark | DER_percent (% (차이 %p)) | 22.8 | 23.416193 | 23.416193 | 0.616193 / 0.616193 | 0.1 | 0.516193 | MISMATCH |
| RAMC test · collar 0, overlap included | Release card benchmark | DER_percent (% (차이 %p)) | 20.8 | 20.633203 | 20.633203 | 0.166797 / 0.166797 | 0.1 | 0.066797 | PROTOCOL_UNVERIFIED |
| AVA-AVD test · collar 0, overlap included | Release card benchmark | DER_percent (% (차이 %p)) | 44.6 | 44.610608 | 44.610608 | 0.010608 / 0.010608 | 0.1 | 0 | PASS |
| CALLHOME Part 2 · collar 0, overlap included | Release card benchmark | DER_percent (% (차이 %p)) | 26.7 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD 3 full · collar 0, overlap included | Release card benchmark | DER_percent (% (차이 %p)) | 20.2 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| Ego4D dev · collar 0, overlap included | Release card benchmark | DER_percent (% (차이 %p)) | 46.8 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| REPERE phase2 · collar 0, overlap included | Release card benchmark | DER_percent (% (차이 %p)) | 8.9 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |

### DiariZen

[원 논문](https://arxiv.org/abs/2506.18623v3)

| 데이터셋 · 조건 | 발표 위치 | 지표 (단위) | 발표값 | 구현 A | 구현 B | 절대차 A / B | 공차 | 최대 초과 | 현행 상태 |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| AMI SDM · WavLM Large 80%, 16 s, 2-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 14 | 13.987288 | 13.987288 | 0.012712 / 0.012712 | 0.1 | 0 | PASS |
| AMI SDM · WavLM Large 80%, 16 s, 4-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 13.9 | 13.920709 | 13.920709 | 0.020709 / 0.020709 | 0.1 | 0 | PASS |
| AliMeeting test · WavLM Large 80%, 16 s, 2-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 12.5 | 12.485447 | 12.485447 | 0.014553 / 0.014553 | 0.1 | 0 | PASS |
| AliMeeting test · WavLM Large 80%, 16 s, 4-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 10.8 | 10.744949 | 10.744949 | 0.055051 / 0.055051 | 0.1 | 0 | PASS |
| AISHELL-4 test · WavLM Large 80%, 16 s, 2-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 9.8 | 9.824087 | 9.984116 | 0.024087 / 0.184116 | 0.1 | 0.084116 | MISMATCH |
| AISHELL-4 test · WavLM Large 80%, 16 s, 4-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 10.1 | 10.011367 | 9.906003 | 0.088633 / 0.193997 | 0.1 | 0.093997 | MISMATCH |
| NOTSOFAR-1 SC · WavLM Large 80%, 16 s, 2-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 17.9 | 17.888237 | 17.888237 | 0.011763 / 0.011763 | 0.1 | 0 | PASS |
| NOTSOFAR-1 SC · WavLM Large 80%, 16 s, 4-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 16.7 | 16.727987 | 16.727987 | 0.027987 / 0.027987 | 0.1 | 0 | PASS |
| MSDWild few.val · WavLM Large 80%, 16 s, 2-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 15.6 | 15.580003 | 15.580003 | 0.019997 / 0.019997 | 0.1 | 0 | PASS |
| MSDWild few.val · WavLM Large 80%, 16 s, 4-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 15.8 | 15.749212 | 15.749212 | 0.050788 / 0.050788 | 0.1 | 0 | PASS |
| DIHARD3 full · WavLM Large 80%, 16 s, 2-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 14.5 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD3 full · WavLM Large 80%, 16 s, 4-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 14.5 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| RAMC test · WavLM Large 80%, 16 s, 2-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 11 | 11.516135 | 11.516135 | 0.516135 / 0.516135 | 0.1 | 0.416135 | PROTOCOL_UNVERIFIED |
| RAMC test · WavLM Large 80%, 16 s, 4-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 11 | 11.474359 | 11.474359 | 0.474359 / 0.474359 | 0.1 | 0.374359 | PROTOCOL_UNVERIFIED |
| VoxConverse v0.3 test · WavLM Large 80%, 16 s, 2-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 9.2 | 9.187083 | 9.187083 | 0.012917 / 0.012917 | 0.1 | 0 | PASS |
| VoxConverse v0.3 test · WavLM Large 80%, 16 s, 4-speaker overlap | Table VIII | DER_percent (% (차이 %p)) | 9.1 | 9.161971 | 9.161971 | 0.061971 / 0.061971 | 0.1 | 0 | PASS |

### DiCoW v3.3

[원 논문](https://arxiv.org/abs/2601.19194v1)

| 데이터셋 · 조건 | 발표 위치 | 지표 (단위) | 발표값 | 구현 A | 구현 B | 절대차 A / B | 공차 | 최대 초과 | 현행 상태 |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| AMI SDM · oracle tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 14.5 | 14.430042 | 14.430042 | 0.069958 / 0.069958 | 0.1 | 0 | PASS |
| AMI SDM · DiariZen tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 18.6 | 18.581363 | 18.581363 | 0.018637 / 0.018637 | 0.1 | 0 | PASS |
| AMI IHM-mix · oracle tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 11 | 10.983032 | 10.983032 | 0.016968 / 0.016968 | 0.1 | 0 | PASS |
| AMI IHM-mix · DiariZen tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 15.2 | 15.255633 | 15.255633 | 0.055633 / 0.055633 | 0.1 | 0 | PASS |
| NOTSOFAR-1 Small-SDM · oracle tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 16 | 15.89972 | 15.89972 | 0.10028 / 0.10028 | 0.1 | 0.00028 | MISMATCH |
| NOTSOFAR-1 Small-SDM · DiariZen tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 26.6 | 26.545347 | 26.545347 | 0.054653 / 0.054653 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeechMix 1 speaker · oracle tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 1.7 | 1.696287 | 1.696287 | 0.003713 / 0.003713 | 0.1 | 0 | PASS |
| LibriSpeechMix 1 speaker · DiariZen tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 1.8 | 1.773477 | 1.773477 | 0.026523 / 0.026523 | 0.1 | 0 | PASS |
| LibriSpeechMix 2 speakers · oracle tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 2.1 | 2.144363 | 2.144363 | 0.044363 / 0.044363 | 0.1 | 0 | PASS |
| LibriSpeechMix 2 speakers · DiariZen tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 3.1 | 3.088523 | 3.088523 | 0.011477 / 0.011477 | 0.1 | 0 | PASS |
| LibriSpeechMix 3 speakers · oracle tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 3.3 | 3.293421 | 3.293421 | 0.006579 / 0.006579 | 0.1 | 0 | PASS |
| LibriSpeechMix 3 speakers · DiariZen tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 21.7 | 21.704697 | 21.704697 | 0.004697 / 0.004697 | 0.1 | 0 | PASS |
| Libri2Mix both · oracle tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 9.7 | 9.693197 | 9.693197 | 0.006803 / 0.006803 | 0.1 | 0 | PASS |
| Libri2Mix both · DiariZen tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 9.7 | 9.673633 | 9.673633 | 0.026367 / 0.026367 | 0.1 | 0 | PASS |
| Libri2Mix clean · oracle tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 3.8 | 3.758115 | 3.758115 | 0.041885 / 0.041885 | 0.1 | 0 | PASS |
| Libri2Mix clean · DiariZen tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 3.5 | 3.452201 | 3.452201 | 0.047799 / 0.047799 | 0.1 | 0 | PASS |
| Libri3Mix both · oracle tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 27.7 | 27.701354 | 27.701354 | 0.001354 / 0.001354 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| Libri3Mix both · DiariZen tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 38.6 | 38.583833 | 38.583833 | 0.016167 / 0.016167 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| Libri3Mix clean · oracle tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 16 | 16.031845 | 16.031845 | 0.031845 / 0.031845 | 0.1 | 0 | PASS |
| Libri3Mix clean · DiariZen tcpWER, 5 s collar | Table 1 | tcpWER_percent (% (차이 %p)) | 31.6 | 31.568536 | 31.568536 | 0.031464 / 0.031464 | 0.1 | 0 | PASS |

### Dixtral_QA

[원 논문](https://arxiv.org/abs/2606.18134v1)

| 데이터셋 · 조건 | 발표 위치 | 지표 (단위) | 발표값 | 구현 A | 구현 B | 절대차 A / B | 공차 | 최대 초과 | 현행 상태 |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| NSF-QA eval · far-field, QA fine-tuned, content QA | Table 4 | content_accuracy (% (차이 %p)) | 73 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| NSF-QA eval · far-field, QA fine-tuned, emotion QA | Table 4 | emotion_accuracy (% (차이 %p)) | 47.6 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| NSF-QA eval · far-field, QA fine-tuned, gender QA | Table 4 | gender_accuracy (% (차이 %p)) | 95.5 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| NSF-QA eval · far-field, QA fine-tuned, speaker summary | Table 4 | ROUGE-L (점) | 41.4 | 38.275487 | — | 3.124513 / — | 0.1 | 3.024513 | PROTOCOL_UNVERIFIED |
| LibriSpeechMix 1 speaker · Table 3, oracle diarization, target-speaker ASR | Table 3 | cpWER_percent (% (차이 %p)) | 2.2 | 2.153777 | 2.153777 | 0.046223 / 0.046223 | 0.1 | 0 | PASS |
| NOTSOFAR-1 Small-SDM · Table 3, oracle diarization, target-speaker ASR | Table 3 | cpWER_percent (% (차이 %p)) | 24.3 | 25.677269 | — | 1.377269 / — | 0.1 | 1.277269 | MISMATCH |
| AMI SDM · Table 3, oracle diarization, target-speaker ASR | Table 3 | cpWER_percent (% (차이 %p)) | 19.4 | 19.685118 | — | 0.285118 / — | 0.1 | 0.185118 | MISMATCH |
| LibriSpeechMix 2 speakers · Table 3, oracle diarization, target-speaker ASR | Table 3 | cpWER_percent (% (차이 %p)) | 3.1 | 3.102643 | 3.102643 | 0.002643 / 0.002643 | 0.1 | 0 | PASS |
| LibriSpeechMix 3 speakers · Table 3, oracle diarization, target-speaker ASR | Table 3 | cpWER_percent (% (차이 %p)) | 5.6 | 5.604087 | 5.604087 | 0.004087 / 0.004087 | 0.1 | 0 | PASS |
| Mixer 6 CH4 · Table 3, oracle diarization, target-speaker ASR | Table 3 | cpWER_percent (% (차이 %p)) | 26.1 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |

### Nemotron-3

[원 논문](https://arxiv.org/abs/2611.12246v1) · [고정 모델 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/52a432672732425e4c19765b9fec9b5810e6f4ba/README.md)

| 데이터셋 · 조건 | 발표 위치 | 지표 (단위) | 발표값 | 구현 A | 구현 B | 절대차 A / B | 공차 | 최대 초과 | 현행 상태 |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| DIHARD III · 30.4 s | Table 1 and release card | DER_percent (% (차이 %p)) | 12.73 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 30.4 s | Release card dataset table | SCA_percent (% (차이 %p)) | 81.47 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 30.4 s | Release card dataset table | speaker_count_MAE (명) | 0.2664 | — | — | — / — | 0.01 | — | BLOCKED_ACCESS |
| DIHARD III · 30.4 s | Release card dataset table | DER_1_4_spk_percent (% (차이 %p)) | 9.13 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 30.4 s | Release card dataset table | DER_5_9_spk_percent (% (차이 %p)) | 27.58 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 1.04 s | Table 1 and release card | DER_percent (% (차이 %p)) | 13.18 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 1.04 s | Release card dataset table | SCA_percent (% (차이 %p)) | 76.83 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 1.04 s | Release card dataset table | speaker_count_MAE (명) | 0.3243 | — | — | — / — | 0.01 | — | BLOCKED_ACCESS |
| DIHARD III · 1.04 s | Release card dataset table | DER_1_4_spk_percent (% (차이 %p)) | 9.47 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 1.04 s | Release card dataset table | DER_5_9_spk_percent (% (차이 %p)) | 28.65 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 0.64 s | Release card dataset table | DER_percent (% (차이 %p)) | 13.28 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 0.64 s | Release card dataset table | SCA_percent (% (차이 %p)) | 77.22 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 0.64 s | Release card dataset table | speaker_count_MAE (명) | 0.3205 | — | — | — / — | 0.01 | — | BLOCKED_ACCESS |
| DIHARD III · 0.64 s | Release card dataset table | DER_1_4_spk_percent (% (차이 %p)) | 9.44 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 0.64 s | Release card dataset table | DER_5_9_spk_percent (% (차이 %p)) | 29.16 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 0.32 s | Table 1 and release card | DER_percent (% (차이 %p)) | 13.55 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 0.32 s | Release card dataset table | SCA_percent (% (차이 %p)) | 76.45 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 0.32 s | Release card dataset table | speaker_count_MAE (명) | 0.3282 | — | — | — / — | 0.01 | — | BLOCKED_ACCESS |
| DIHARD III · 0.32 s | Release card dataset table | DER_1_4_spk_percent (% (차이 %p)) | 9.69 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III · 0.32 s | Release card dataset table | DER_5_9_spk_percent (% (차이 %p)) | 29.49 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 30.4 s | Table 1 and release card | DER_percent (% (차이 %p)) | 9.1 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 30.4 s | Release card dataset table | SCA_percent (% (차이 %p)) | 91.6 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 30.4 s | Release card dataset table | speaker_count_MAE (명) | 0.084 | — | — | — / — | 0.01 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 30.4 s | Release card dataset table | DER_2_spk_percent (% (차이 %p)) | 5.98 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 30.4 s | Release card dataset table | DER_3_spk_percent (% (차이 %p)) | 9.26 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 30.4 s | Release card dataset table | DER_4_spk_percent (% (차이 %p)) | 11.03 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 30.4 s | Release card dataset table | DER_5_spk_percent (% (차이 %p)) | 15.82 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 30.4 s | Release card dataset table | DER_6_spk_percent (% (차이 %p)) | 15.8 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 1.04 s | Table 1 and release card | DER_percent (% (차이 %p)) | 10.29 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 1.04 s | Release card dataset table | SCA_percent (% (차이 %p)) | 89.2 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 1.04 s | Release card dataset table | speaker_count_MAE (명) | 0.108 | — | — | — / — | 0.01 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 1.04 s | Release card dataset table | DER_2_spk_percent (% (차이 %p)) | 6.98 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 1.04 s | Release card dataset table | DER_3_spk_percent (% (차이 %p)) | 10.9 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 1.04 s | Release card dataset table | DER_4_spk_percent (% (차이 %p)) | 11.84 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 1.04 s | Release card dataset table | DER_5_spk_percent (% (차이 %p)) | 18.47 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 1.04 s | Release card dataset table | DER_6_spk_percent (% (차이 %p)) | 16.01 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.64 s | Release card dataset table | DER_percent (% (차이 %p)) | 10.66 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.64 s | Release card dataset table | SCA_percent (% (차이 %p)) | 88.4 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.64 s | Release card dataset table | speaker_count_MAE (명) | 0.116 | — | — | — / — | 0.01 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.64 s | Release card dataset table | DER_2_spk_percent (% (차이 %p)) | 7.21 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.64 s | Release card dataset table | DER_3_spk_percent (% (차이 %p)) | 11.17 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.64 s | Release card dataset table | DER_4_spk_percent (% (차이 %p)) | 12.1 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.64 s | Release card dataset table | DER_5_spk_percent (% (차이 %p)) | 19.31 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.64 s | Release card dataset table | DER_6_spk_percent (% (차이 %p)) | 16.7 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.32 s | Table 1 and release card | DER_percent (% (차이 %p)) | 11.32 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.32 s | Release card dataset table | SCA_percent (% (차이 %p)) | 88.4 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.32 s | Release card dataset table | speaker_count_MAE (명) | 0.116 | — | — | — / — | 0.01 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.32 s | Release card dataset table | DER_2_spk_percent (% (차이 %p)) | 7.75 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.32 s | Release card dataset table | DER_3_spk_percent (% (차이 %p)) | 11.84 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.32 s | Release card dataset table | DER_4_spk_percent (% (차이 %p)) | 13.02 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.32 s | Release card dataset table | DER_5_spk_percent (% (차이 %p)) | 20.65 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME-Part2 · 0.32 s | Release card dataset table | DER_6_spk_percent (% (차이 %p)) | 17.3 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| AliMeeting Test Near · 30.4 s | Table 1 and release card | DER_percent (% (차이 %p)) | 6.4 | 6.410067 | — | 0.010067 / — | 0.1 | 0 | MISMATCH |
| AliMeeting Test Near · 30.4 s | Release card dataset table | SCA_percent (% (차이 %p)) | 90 | 95 | — | 5 / — | 0.1 | 4.9 | MISMATCH |
| AliMeeting Test Near · 30.4 s | Release card dataset table | speaker_count_MAE (명) | 0.1 | 0.05 | — | 0.05 / — | 0.01 | 0.04 | MISMATCH |
| AliMeeting Test Near · 1.04 s | Table 1 and release card | DER_percent (% (차이 %p)) | 6.59 | 6.58041 | 6.595844 | 0.00959 / 0.005844 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Near · 1.04 s | Release card dataset table | SCA_percent (% (차이 %p)) | 85 | 85 | 85 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Near · 1.04 s | Release card dataset table | speaker_count_MAE (명) | 0.15 | 0.15 | 0.15 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AliMeeting Test Near · 0.64 s | Release card dataset table | DER_percent (% (차이 %p)) | 6.74 | 6.737536 | 6.71728 | 0.002464 / 0.02272 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Near · 0.64 s | Release card dataset table | SCA_percent (% (차이 %p)) | 85 | 85 | 85 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Near · 0.64 s | Release card dataset table | speaker_count_MAE (명) | 0.15 | 0.15 | 0.15 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AliMeeting Test Near · 0.32 s | Table 1 and release card | DER_percent (% (차이 %p)) | 7.19 | 7.208523 | 7.212746 | 0.018523 / 0.022746 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Near · 0.32 s | Release card dataset table | SCA_percent (% (차이 %p)) | 80 | 80 | 80 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Near · 0.32 s | Release card dataset table | speaker_count_MAE (명) | 0.2 | 0.2 | 0.2 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AliMeeting Test Far · 30.4 s | Table 1 and release card | DER_percent (% (차이 %p)) | 10.47 | 10.473179 | 10.484806 | 0.003179 / 0.014806 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Far · 30.4 s | Release card dataset table | SCA_percent (% (차이 %p)) | 100 | 100 | 100 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Far · 30.4 s | Release card dataset table | speaker_count_MAE (명) | 0 | 0 | 0 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AliMeeting Test Far · 1.04 s | Table 1 and release card | DER_percent (% (차이 %p)) | 10.8 | 10.820957 | 10.837668 | 0.020957 / 0.037668 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Far · 1.04 s | Release card dataset table | SCA_percent (% (차이 %p)) | 95 | 95 | 95 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Far · 1.04 s | Release card dataset table | speaker_count_MAE (명) | 0.05 | 0.05 | 0.05 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AliMeeting Test Far · 0.64 s | Release card dataset table | DER_percent (% (차이 %p)) | 11.03 | 11.019717 | 11.038644 | 0.010283 / 0.008644 | 0.1 | 0 | MISMATCH |
| AliMeeting Test Far · 0.64 s | Release card dataset table | SCA_percent (% (차이 %p)) | 85 | 85 | 90 | 0 / 5 | 0.1 | 4.9 | MISMATCH |
| AliMeeting Test Far · 0.64 s | Release card dataset table | speaker_count_MAE (명) | 0.15 | 0.15 | 0.1 | 0 / 0.05 | 0.01 | 0.04 | MISMATCH |
| AliMeeting Test Far · 0.32 s | Table 1 and release card | DER_percent (% (차이 %p)) | 11.6 | 11.639174 | 11.628068 | 0.039174 / 0.028068 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Far · 0.32 s | Release card dataset table | SCA_percent (% (차이 %p)) | 85 | 85 | 85 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AliMeeting Test Far · 0.32 s | Release card dataset table | speaker_count_MAE (명) | 0.15 | 0.15 | 0.15 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AMI Test MHM · 30.4 s | Table 1 and release card | DER_percent (% (차이 %p)) | 9.25 | 9.200023 | 9.240678 | 0.049977 / 0.009322 | 0.1 | 0 | PROVISIONAL |
| AMI Test MHM · 30.4 s | Release card dataset table | SCA_percent (% (차이 %p)) | 87.5 | 87.5 | 87.5 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AMI Test MHM · 30.4 s | Release card dataset table | speaker_count_MAE (명) | 0.125 | 0.125 | 0.125 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AMI Test MHM · 1.04 s | Table 1 and release card | DER_percent (% (차이 %p)) | 9.48 | 9.510287 | 9.486966 | 0.030287 / 0.006966 | 0.1 | 0 | PROVISIONAL |
| AMI Test MHM · 1.04 s | Release card dataset table | SCA_percent (% (차이 %p)) | 81.25 | 81.25 | 81.25 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AMI Test MHM · 1.04 s | Release card dataset table | speaker_count_MAE (명) | 0.1875 | 0.1875 | 0.1875 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AMI Test MHM · 0.64 s | Release card dataset table | DER_percent (% (차이 %p)) | 9.62 | 9.689807 | 9.607556 | 0.069807 / 0.012444 | 0.1 | 0 | PROVISIONAL |
| AMI Test MHM · 0.64 s | Release card dataset table | SCA_percent (% (차이 %p)) | 81.25 | 81.25 | 81.25 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AMI Test MHM · 0.64 s | Release card dataset table | speaker_count_MAE (명) | 0.1875 | 0.1875 | 0.1875 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AMI Test MHM · 0.32 s | Table 1 and release card | DER_percent (% (차이 %p)) | 10.05 | 10.014873 | 10.044893 | 0.035127 / 0.005107 | 0.1 | 0 | PROVISIONAL |
| AMI Test MHM · 0.32 s | Release card dataset table | SCA_percent (% (차이 %p)) | 81.25 | 81.25 | 81.25 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AMI Test MHM · 0.32 s | Release card dataset table | speaker_count_MAE (명) | 0.1875 | 0.1875 | 0.1875 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AMI Test SDM · 30.4 s | Table 1 and release card | DER_percent (% (차이 %p)) | 11.14 | 11.110406 | 11.128408 | 0.029594 / 0.011592 | 0.1 | 0 | PROVISIONAL |
| AMI Test SDM · 30.4 s | Release card dataset table | SCA_percent (% (차이 %p)) | 87.5 | 87.5 | 87.5 | 0 / 0 | 0.1 | 0 | PROVISIONAL |
| AMI Test SDM · 30.4 s | Release card dataset table | speaker_count_MAE (명) | 0.125 | 0.125 | 0.125 | 0 / 0 | 0.01 | 0 | PROVISIONAL |
| AMI Test SDM · 1.04 s | Table 1 and release card | DER_percent (% (차이 %p)) | 12.8 | 12.815483 | 12.697408 | 0.015483 / 0.102592 | 0.1 | 0.002592 | MISMATCH |
| AMI Test SDM · 1.04 s | Release card dataset table | SCA_percent (% (차이 %p)) | 87.5 | 87.5 | 87.5 | 0 / 0 | 0.1 | 0 | MISMATCH |
| AMI Test SDM · 1.04 s | Release card dataset table | speaker_count_MAE (명) | 0.125 | 0.125 | 0.125 | 0 / 0 | 0.01 | 0 | MISMATCH |
| AMI Test SDM · 0.64 s | Release card dataset table | DER_percent (% (차이 %p)) | 13.06 | 13.175955 | 13.080132 | 0.115955 / 0.020132 | 0.1 | 0.015955 | MISMATCH |
| AMI Test SDM · 0.64 s | Release card dataset table | SCA_percent (% (차이 %p)) | 87.5 | 87.5 | 87.5 | 0 / 0 | 0.1 | 0 | MISMATCH |
| AMI Test SDM · 0.64 s | Release card dataset table | speaker_count_MAE (명) | 0.125 | 0.125 | 0.125 | 0 / 0 | 0.01 | 0 | MISMATCH |
| AMI Test SDM · 0.32 s | Table 1 and release card | DER_percent (% (차이 %p)) | 12.95 | 13.39178 | 13.08869 | 0.44178 / 0.13869 | 0.1 | 0.34178 | MISMATCH |
| AMI Test SDM · 0.32 s | Release card dataset table | SCA_percent (% (차이 %p)) | 87.5 | 87.5 | 87.5 | 0 / 0 | 0.1 | 0 | MISMATCH |
| AMI Test SDM · 0.32 s | Release card dataset table | speaker_count_MAE (명) | 0.125 | 0.125 | 0.125 | 0 / 0 | 0.01 | 0 | MISMATCH |
| NOTSOFAR1 MHM · 30.4 s | Table 1 and release card | DER_percent (% (차이 %p)) | 6.77 | 6.757333 | 6.748898 | 0.012667 / 0.021102 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 30.4 s | Release card dataset table | SCA_percent (% (차이 %p)) | 93.75 | 93.75 | 93.75 | 0 / 0 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 30.4 s | Release card dataset table | speaker_count_MAE (명) | 0.0625 | 0.0625 | 0.0625 | 0 / 0 | 0.01 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 30.4 s | Release card dataset table | DER_3_4_spk_percent (% (차이 %p)) | 5.25 | 5.195646 | 5.216404 | 0.054354 / 0.033596 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 30.4 s | Release card dataset table | DER_5_7_spk_percent (% (차이 %p)) | 7.86 | 7.890424 | 7.860808 | 0.030424 / 0.000808 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 1.04 s | Table 1 and release card | DER_percent (% (차이 %p)) | 7.7 | 7.789572 | 7.757097 | 0.089572 / 0.057097 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 1.04 s | Release card dataset table | SCA_percent (% (차이 %p)) | 79.37 | 77.5 | 78.75 | 1.87 / 0.62 | 0.1 | 1.77 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 1.04 s | Release card dataset table | speaker_count_MAE (명) | 0.2062 | 0.225 | 0.2125 | 0.0188 / 0.0063 | 0.01 | 0.0088 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 1.04 s | Release card dataset table | DER_3_4_spk_percent (% (차이 %p)) | 5.85 | 5.87913 | 5.860329 | 0.02913 / 0.010329 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 1.04 s | Release card dataset table | DER_5_7_spk_percent (% (차이 %p)) | 9.02 | 9.175703 | 9.133308 | 0.155703 / 0.113308 | 0.1 | 0.055703 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 0.64 s | Release card dataset table | DER_percent (% (차이 %p)) | 7.99 | 8.026795 | 7.986562 | 0.036795 / 0.003438 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 0.64 s | Release card dataset table | SCA_percent (% (차이 %p)) | 79.37 | 80 | 80 | 0.63 / 0.63 | 0.1 | 0.53 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 0.64 s | Release card dataset table | speaker_count_MAE (명) | 0.2062 | 0.2 | 0.2 | 0.0062 / 0.0062 | 0.01 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 0.64 s | Release card dataset table | DER_3_4_spk_percent (% (차이 %p)) | 6.07 | 6.046874 | 6.080632 | 0.023126 / 0.010632 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 0.64 s | Release card dataset table | DER_5_7_spk_percent (% (차이 %p)) | 9.39 | 9.463338 | 9.36942 | 0.073338 / 0.02058 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 0.32 s | Table 1 and release card | DER_percent (% (차이 %p)) | 8.65 | 8.574625 | 8.684625 | 0.075375 / 0.034625 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 0.32 s | Release card dataset table | SCA_percent (% (차이 %p)) | 74.38 | 76.25 | 77.5 | 1.87 / 3.12 | 0.1 | 3.02 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 0.32 s | Release card dataset table | speaker_count_MAE (명) | 0.2687 | 0.25 | 0.2375 | 0.0187 / 0.0312 | 0.01 | 0.0212 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 0.32 s | Release card dataset table | DER_3_4_spk_percent (% (차이 %p)) | 6.57 | 6.571981 | 6.609933 | 0.001981 / 0.039933 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM · 0.32 s | Release card dataset table | DER_5_7_spk_percent (% (차이 %p)) | 10.16 | 10.027654 | 10.18993 | 0.132346 / 0.02993 | 0.1 | 0.032346 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 SC · 30.4 s | Table 1 and release card | DER_percent (% (차이 %p)) | 11 | 10.99435 | 10.956265 | 0.00565 / 0.043735 | 0.1 | 0 | MISMATCH |
| NOTSOFAR1 SC · 30.4 s | Release card dataset table | SCA_percent (% (차이 %p)) | 78.12 | 80.625 | 79.375 | 2.505 / 1.255 | 0.1 | 2.405 | MISMATCH |
| NOTSOFAR1 SC · 30.4 s | Release card dataset table | speaker_count_MAE (명) | 0.2188 | 0.19375 | 0.20625 | 0.02505 / 0.01255 | 0.01 | 0.01505 | MISMATCH |
| NOTSOFAR1 SC · 30.4 s | Release card dataset table | DER_3_4_spk_percent (% (차이 %p)) | 7.94 | 7.86773 | 7.907184 | 0.07227 / 0.032816 | 0.1 | 0 | MISMATCH |
| NOTSOFAR1 SC · 30.4 s | Release card dataset table | DER_5_7_spk_percent (% (차이 %p)) | 13.21 | 13.262886 | 13.168543 | 0.052886 / 0.041457 | 0.1 | 0 | MISMATCH |
| NOTSOFAR1 SC · 1.04 s | Table 1 and release card | DER_percent (% (차이 %p)) | 12.77 | 12.894793 | 12.748071 | 0.124793 / 0.021929 | 0.1 | 0.024793 | MISMATCH |
| NOTSOFAR1 SC · 1.04 s | Release card dataset table | SCA_percent (% (차이 %p)) | 60.62 | 61.875 | 60.625 | 1.255 / 0.005 | 0.1 | 1.155 | MISMATCH |
| NOTSOFAR1 SC · 1.04 s | Release card dataset table | speaker_count_MAE (명) | 0.4062 | 0.39375 | 0.4125 | 0.01245 / 0.0063 | 0.01 | 0.00245 | MISMATCH |
| NOTSOFAR1 SC · 1.04 s | Release card dataset table | DER_3_4_spk_percent (% (차이 %p)) | 8.96 | 8.934572 | 8.964451 | 0.025428 / 0.004451 | 0.1 | 0 | MISMATCH |
| NOTSOFAR1 SC · 1.04 s | Release card dataset table | DER_5_7_spk_percent (% (차이 %p)) | 15.44 | 15.768154 | 15.493299 | 0.328154 / 0.053299 | 0.1 | 0.228154 | MISMATCH |
| NOTSOFAR1 SC · 0.64 s | Release card dataset table | DER_percent (% (차이 %p)) | 13.35 | 13.32044 | 13.293623 | 0.02956 / 0.056377 | 0.1 | 0 | MISMATCH |
| NOTSOFAR1 SC · 0.64 s | Release card dataset table | SCA_percent (% (차이 %p)) | 55 | 56.25 | 55 | 1.25 / 0 | 0.1 | 1.15 | MISMATCH |
| NOTSOFAR1 SC · 0.64 s | Release card dataset table | speaker_count_MAE (명) | 0.4625 | 0.45625 | 0.4625 | 0.00625 / 0 | 0.01 | 0 | MISMATCH |
| NOTSOFAR1 SC · 0.64 s | Release card dataset table | DER_3_4_spk_percent (% (차이 %p)) | 9.47 | 9.426165 | 9.492319 | 0.043835 / 0.022319 | 0.1 | 0 | MISMATCH |
| NOTSOFAR1 SC · 0.64 s | Release card dataset table | DER_5_7_spk_percent (% (차이 %p)) | 16.16 | 16.145954 | 16.051682 | 0.014046 / 0.108318 | 0.1 | 0.008318 | MISMATCH |
| NOTSOFAR1 SC · 0.32 s | Table 1 and release card | DER_percent (% (차이 %p)) | 14.53 | 14.406269 | 14.37722 | 0.123731 / 0.15278 | 0.1 | 0.05278 | MISMATCH |
| NOTSOFAR1 SC · 0.32 s | Release card dataset table | SCA_percent (% (차이 %p)) | 55 | 53.125 | 55.625 | 1.875 / 0.625 | 0.1 | 1.775 | MISMATCH |
| NOTSOFAR1 SC · 0.32 s | Release card dataset table | speaker_count_MAE (명) | 0.4625 | 0.475 | 0.45625 | 0.0125 / 0.00625 | 0.01 | 0.0025 | MISMATCH |
| NOTSOFAR1 SC · 0.32 s | Release card dataset table | DER_3_4_spk_percent (% (차이 %p)) | 10.28 | 10.276939 | 10.225078 | 0.003061 / 0.054922 | 0.1 | 0 | MISMATCH |
| NOTSOFAR1 SC · 0.32 s | Release card dataset table | DER_5_7_spk_percent (% (차이 %p)) | 17.61 | 17.402328 | 17.38983 | 0.207672 / 0.22017 | 0.1 | 0.12017 | MISMATCH |

### LS-EEND

[원 논문](https://arxiv.org/abs/2410.06670v2)

| 데이터셋 · 조건 | 발표 위치 | 지표 (단위) | 발표값 | 구현 A | 구현 B | 절대차 A / B | 공차 | 최대 초과 | 현행 상태 |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| AMI eval · mixed headsets, 8 kHz, no median filter | Table VII | DER_percent (% (차이 %p)) | 20.76 | 20.992594 | 20.992594 | 0.232594 / 0.232594 | 0.1 | 0.132594 | MISMATCH |
| AMI dev · mixed headsets, 8 kHz, no median filter | Table VII | DER_percent (% (차이 %p)) | 20.97 | 21.451234 | 21.451234 | 0.481234 / 0.481234 | 0.1 | 0.381234 | MISMATCH |
| AMI test · mixed headsets, 8 kHz, oracle SAD | Table VII | DER_percent (% (차이 %p)) | 16.66 | 17.30641 | 17.30641 | 0.64641 / 0.64641 | 0.1 | 0.54641 | MISMATCH |
| AMI dev · mixed headsets, 8 kHz, oracle SAD | Table VII | DER_percent (% (차이 %p)) | 16.74 | 17.836695 | 17.836695 | 1.096695 / 1.096695 | 0.1 | 0.996695 | MISMATCH |
| CALLHOME Part 2 · 8 kHz, 0.25 s collar, median filter | Table IV | DER_2_spk_percent (% (차이 %p)) | 7.03 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME Part 2 · 8 kHz, 0.25 s collar, median filter | Table IV | DER_3_spk_percent (% (차이 %p)) | 11.59 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME Part 2 · 8 kHz, 0.25 s collar, median filter | Table IV | DER_4_spk_percent (% (차이 %p)) | 15.3 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME Part 2 · 8 kHz, 0.25 s collar, median filter | Table IV | DER_5_spk_percent (% (차이 %p)) | 24.63 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME Part 2 · 8 kHz, 0.25 s collar, median filter | Table IV | DER_6_spk_percent (% (차이 %p)) | 27.89 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| CALLHOME Part 2 · 8 kHz, 0.25 s collar, median filter | Table IV | DER_percent (% (차이 %p)) | 12.11 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD II eval · 8 kHz, no median filter | Table V | DER_at_most_4_spk_percent (% (차이 %p)) | 20.52 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD II eval · 8 kHz, no median filter | Table V | DER_at_least_5_spk_percent (% (차이 %p)) | 43.17 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD II eval · 8 kHz, no median filter | Table V | DER_percent (% (차이 %p)) | 27.58 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD II eval · 8 kHz, no median filter, oracle SAD | Table V | DER_at_most_4_spk_percent (% (차이 %p)) | 13.05 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD II eval · 8 kHz, no median filter, oracle SAD | Table V | DER_at_least_5_spk_percent (% (차이 %p)) | 37.18 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD II eval · 8 kHz, no median filter, oracle SAD | Table V | DER_percent (% (차이 %p)) | 20.57 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III eval · 8 kHz, no median filter | Table VI | DER_at_most_4_spk_percent (% (차이 %p)) | 13.96 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III eval · 8 kHz, no median filter | Table VI | DER_at_least_5_spk_percent (% (차이 %p)) | 42.98 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III eval · 8 kHz, no median filter | Table VI | DER_percent (% (차이 %p)) | 19.61 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III eval · 8 kHz, no median filter, oracle SAD | Table VI | DER_at_most_4_spk_percent (% (차이 %p)) | 9.23 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III eval · 8 kHz, no median filter, oracle SAD | Table VI | DER_at_least_5_spk_percent (% (차이 %p)) | 37.05 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| DIHARD III eval · 8 kHz, no median filter, oracle SAD | Table VI | DER_percent (% (차이 %p)) | 14.65 | — | — | — / — | 0.1 | — | BLOCKED_ACCESS |
| Sim1spk test · 500 mixtures, 8 kHz, 0.25 s collar, median filter | Table III | DER_percent (% (차이 %p)) | 0.34 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| Sim2spk test · 500 mixtures, 8 kHz, 0.25 s collar, median filter | Table III | DER_percent (% (차이 %p)) | 2.84 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| Sim3spk test · 500 mixtures, 8 kHz, 0.25 s collar, median filter | Table III | DER_percent (% (차이 %p)) | 6.25 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| Sim4spk test · 500 mixtures, 8 kHz, 0.25 s collar, median filter | Table III | DER_percent (% (차이 %p)) | 8.34 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| Sim5spk test · 500 mixtures, 8 kHz, 0.25 s collar, median filter | Table III | DER_percent (% (차이 %p)) | 11.26 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| Sim6spk test · 500 mixtures, 8 kHz, 0.25 s collar, median filter | Table III | DER_percent (% (차이 %p)) | 15.36 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| Sim7spk test · 500 mixtures, 8 kHz, 0.25 s collar, median filter | Table III | DER_percent (% (차이 %p)) | 19.53 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| Sim8spk test · 500 mixtures, 8 kHz, 0.25 s collar, median filter | Table III | DER_percent (% (차이 %p)) | 23.35 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |

### SPATEX

[원 논문](https://arxiv.org/abs/2611.03119v1)

| 데이터셋 · 조건 | 발표 위치 | 지표 (단위) | 발표값 | 구현 A | 구현 B | 절대차 A / B | 공차 | 최대 초과 | 현행 상태 |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed | Table 3 | SI-SNRi (dB) | 12.9 | 12.897493 | 12.897493 | 0.002507 / 0.002507 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed | Table 3 | ΔIPD (rad) | 0.614 | 0.616194 | 0.616194 | 0.002194 / 0.002194 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed | Table 3 | ΔITD (µs) | 5 | 5.291667 | 5.291667 | 0.291667 / 0.291667 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed | Figure 2 | SI-SNRi (Fig. 2) (dB) | 12.898359 | 12.905679 | 12.905679 | 0.00732 / 0.00732 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed | Figure 2 | DOA_drift_deg (°) | 2.166072 | 2.167436 | 2.167436 | 0.001364 / 0.001364 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 2–8 matched | Table 2 | SI-SNRi (dB) | 14.23 | 14.230959 | 14.230959 | 0.000959 / 0.000959 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 2–8 matched | Table 1 | SNRi (dB) | 14.81 | 14.814325 | 14.814325 | 0.004325 / 0.004325 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 2–8 matched | Table 1 | pesq_nb (점) | 3.41 | 3.4116 | 3.4116 | 0.0016 / 0.0016 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 2–8 matched | Table 1 | stoi (점) | 0.891 | 0.891001 | 0.891001 | 0.000001 / 0.000001 | 0.01 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 2–8 matched | Table 1 | ΔIPD (rad) | 0.615 | 0.614489 | 0.614489 | 0.000511 / 0.000511 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 2–8 matched | Table 1 | ΔITD (µs) | 6 | 6.268453 | 6.268453 | 0.268453 / 0.268453 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 2–8 matched | Table 1 | ΔILD (dB) | 0.165 | 0.165054 | 0.165054 | 0.000054 / 0.000054 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 2–8 matched | Table 1 | DOA_drift_deg (°) | 2.871 | 2.870383 | 2.870383 | 0.000617 / 0.000617 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 2–8 matched | Table 1 | Pres@5 (% (차이 %p)) | 90.4 | 90.8 | 90.8 | 0.4 / 0.4 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 2–8 unmatched | Table 2 | SI-SNRi (dB) | 13.82 | 13.800047 | 13.800047 | 0.019953 / 0.019953 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones) · 9–10 matched | Table 2 | SI-SNRi (dB) | 15.04 | 15.027638 | 15.027638 | 0.012362 / 0.012362 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones) · 9–10 unmatched | Table 2 | SI-SNRi (dB) | 15.98 | 15.969724 | 15.969724 | 0.010276 / 0.010276 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones) · 9–10 unmatched | Table 1 | SNRi (dB) | 16.26 | 16.249554 | 16.249554 | 0.010446 / 0.010446 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones) · 9–10 unmatched | Table 1 | pesq_nb (점) | 3.65 | 3.646485 | 3.646485 | 0.003515 / 0.003515 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones) · 9–10 unmatched | Table 1 | stoi (점) | 0.923 | 0.920745 | 0.920745 | 0.002255 / 0.002255 | 0.01 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones) · 9–10 unmatched | Table 1 | ΔIPD (rad) | 0.604 | 0.607792 | 0.607792 | 0.003792 / 0.003792 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones) · 9–10 unmatched | Table 1 | ΔITD (µs) | 6.89 | 7.354167 | 7.354167 | 0.464167 / 0.464167 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones) · 9–10 unmatched | Table 1 | ΔILD (dB) | 0.203 | 0.203478 | 0.203478 | 0.000478 / 0.000478 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones) · 9–10 unmatched | Table 1 | DOA_drift_deg (°) | 1.235 | 1.235862 | 1.235862 | 0.000862 / 0.000862 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones) · 9–10 unmatched | Table 1 | Pres@5 (% (차이 %p)) | 97 | 96.9 | 96.9 | 0.1 / 0.1 | — | — | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training | Table 3 | SI-SNRi (dB) | 13.22 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training | Table 3 | ΔIPD (rad) | 0.627 | — | — | — / — | — | — | BLOCKED_ASSET |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training | Table 3 | ΔITD (µs) | 4.75 | — | — | — / — | — | — | BLOCKED_ASSET |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training | Figure 2 | SI-SNRi (Fig. 2) (dB) | 13.238387 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training | Figure 2 | DOA_drift_deg (°) | 2.0696 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, absolute DOA cue error 5 deg | Figure 2 | SI-SNRi (dB) | 12.074208 | 12.066588 | 12.066588 | 0.00762 / 0.00762 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, absolute DOA cue error 5 deg | Figure 2 | DOA_drift_deg (°) | 2.322438 | 2.322284 | 2.322284 | 0.000154 / 0.000154 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, absolute DOA cue error 10 deg | Figure 2 | SI-SNRi (dB) | 9.119324 | 9.109784 | 9.109784 | 0.00954 / 0.00954 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, absolute DOA cue error 10 deg | Figure 2 | DOA_drift_deg (°) | 3.146717 | 3.149466 | 3.149466 | 0.002748 / 0.002748 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, absolute DOA cue error 15 deg | Figure 2 | SI-SNRi (dB) | 4.699894 | 4.693773 | 4.693773 | 0.006121 / 0.006121 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, absolute DOA cue error 15 deg | Figure 2 | DOA_drift_deg (°) | 4.886789 | 4.886612 | 4.886612 | 0.000177 / 0.000177 | 0.1 | 0 | PROTOCOL_UNVERIFIED |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training, absolute DOA cue error 5 deg | Figure 2 | SI-SNRi (dB) | 11.422658 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training, absolute DOA cue error 5 deg | Figure 2 | DOA_drift_deg (°) | 2.507324 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training, absolute DOA cue error 10 deg | Figure 2 | SI-SNRi (dB) | 6.468273 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training, absolute DOA cue error 10 deg | Figure 2 | DOA_drift_deg (°) | 4.240939 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training, absolute DOA cue error 15 deg | Figure 2 | SI-SNRi (dB) | 1.278832 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| LibriSpeech test-clean, 500 generated mixtures · 4ch fixed, fixed-array training, absolute DOA cue error 15 deg | Figure 2 | DOA_drift_deg (°) | 7.142298 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |

### PhaseCoder

[원 논문](https://arxiv.org/abs/2601.21124v2)

| 데이터셋 · 조건 | 발표 위치 | 지표 (단위) | 발표값 | 구현 A | 구현 B | 절대차 A / B | 공차 | 최대 초과 | 현행 상태 |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| RSL2019 dev · 6M, development recordings | Table 1 | MAE_deg (°) | 4.33 | 4.6086 | 4.6086 | 0.2786 / 0.2786 | 0.1 | 0.1786 | PROTOCOL_UNVERIFIED |
| RSL2019 dev · 6M, development recordings | Table 1 | Acc10_percent (% (차이 %p)) | 95.54 | 97.988 | 97.988 | 2.448 / 2.448 | 0.1 | 2.348 | PROTOCOL_UNVERIFIED |
| RSL2019 test · 6M, 80 recordings | Table 1 | MAE_deg (°) | 11.63 | 10.2626 | 10.2626 | 1.3674 / 1.3674 | 0.1 | 1.2674 | PROTOCOL_UNVERIFIED |
| RSL2019 test · 6M, 80 recordings | Table 1 | Acc10_percent (% (차이 %p)) | 82.31 | 83.378 | 83.378 | 1.068 / 1.068 | 0.1 | 0.968 | PROTOCOL_UNVERIFIED |
| LOCATA dev+eval · 6M, NAO first 8, tasks 1+2 | Table 1 | MAE_deg (°) | 7.44 | 3.8166 | 3.8166 | 3.6234 / 3.6234 | 0.1 | 3.5234 | PROTOCOL_UNVERIFIED |
| LOCATA dev+eval · 6M, NAO first 8, tasks 1+2 | Table 1 | Acc10_percent (% (차이 %p)) | 86.96 | 92.5877 | 92.5877 | 5.6277 / 5.6277 | 0.1 | 5.5277 | PROTOCOL_UNVERIFIED |
| LOCATA dev+eval · 6M, NAO first 8, task 3 | Moving-source experiment in main text | MAE_deg (°) | 9.85 | 5.6724 | 5.6724 | 4.1776 / 4.1776 | 0.1 | 4.0776 | PROTOCOL_UNVERIFIED |
| RSL2019 dev · 1.5M small, Table 1 | Table 1 | MAE_deg (°) | 22.12 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| RSL2019 dev · 1.5M small, Table 1 | Table 1 | Acc10_percent (% (차이 %p)) | 28.03 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| RSL2019 test · 1.5M small, Table 1 | Table 1 | MAE_deg (°) | 27.77 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| RSL2019 test · 1.5M small, Table 1 | Table 1 | Acc10_percent (% (차이 %p)) | 45.73 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| LOCATA dev+eval · 1.5M small, Table 1 | Table 1 | MAE_deg (°) | 12.87 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |
| LOCATA dev+eval · 1.5M small, Table 1 | Table 1 | Acc10_percent (% (차이 %p)) | 40 | — | — | — / — | 0.1 | — | BLOCKED_ASSET |

### PhaseCoder Gemma 추가 24셀

논문 Table 3의 spatial SFT로 등록한 Synthetic·RSL2019 각 12셀이다. 로컬 개발 G3는 3/8이며, 이 표의 정식 재현 실측은 0/24다. [원 논문](https://arxiv.org/abs/2601.21124v2) · [셀별 평가 의존성](../../FINAL_GEMMA_METRICS.csv)

| 데이터셋 | 과제 | 지표 | 단위 | 발표값 | 구현 A | 구현 B | 상태 |
|---|---|---|---|---:|---:|---:|---|
| Synthetic | T1 | azimuth MAE | deg | 4.75 | — | — | BLOCKED |
| Synthetic | T1 | elevation MAE | deg | 3.15 | — | — | BLOCKED |
| Synthetic | T1 | distance MAE | m | 0.75 | — | — | BLOCKED |
| Synthetic | T2 | accuracy | % | 76.76 | — | — | BLOCKED |
| Synthetic | T3 | mean WER | % | 10.63 | — | — | BLOCKED |
| Synthetic | T3 | median WER | % | 0.0 | — | — | BLOCKED |
| Synthetic | T3 | azimuth MAE | deg | 5.25 | — | — | BLOCKED |
| Synthetic | T3 | elevation MAE | deg | 3.32 | — | — | BLOCKED |
| Synthetic | T3 | distance MAE | m | 0.73 | — | — | BLOCKED |
| Synthetic | T4 | accuracy | % | 44.92 | — | — | BLOCKED |
| Synthetic | T4 | mean WER | % | 8.77 | — | — | BLOCKED |
| Synthetic | T4 | median WER | % | 0.0 | — | — | BLOCKED |
| RSL2019 | T1 | azimuth MAE | deg | 11.92 | — | — | BLOCKED |
| RSL2019 | T1 | elevation MAE | deg | 8.68 | — | — | BLOCKED |
| RSL2019 | T1 | distance MAE | m | 1.28 | — | — | BLOCKED |
| RSL2019 | T2 | accuracy | % | 73.83 | — | — | BLOCKED |
| RSL2019 | T3 | mean WER | % | 51.80 | — | — | BLOCKED |
| RSL2019 | T3 | median WER | % | 42.86 | — | — | BLOCKED |
| RSL2019 | T3 | azimuth MAE | deg | 20.11 | — | — | BLOCKED |
| RSL2019 | T3 | elevation MAE | deg | 10.05 | — | — | BLOCKED |
| RSL2019 | T3 | distance MAE | m | 1.51 | — | — | BLOCKED |
| RSL2019 | T4 | accuracy | % | 52.73 | — | — | BLOCKED |
| RSL2019 | T4 | mean WER | % | 48.41 | — | — | BLOCKED |
| RSL2019 | T4 | median WER | % | 42.86 | — | — | BLOCKED |
