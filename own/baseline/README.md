# 음성 베이스라인

**모델을 찾을 때는 [models/](models/), 우리가 작성한 코드를 수정할 때는 [local/](local/), 실험 점수를 확인할 때는 [평가 원장](evidence/ledgers/)에서 시작한다.** 모델 이름은 공식 프로토콜에 등록한 10개를 사용한다.

## 논문 재현 판정 · 2026-12-11

Nemotron은 논문 Table 1의 **12/24조건**에서 입력·정답·채점과 DER 공차를 확인했다. 로컬 헤드셋 혼합을 사용한 6조건도 수치 공차 안에 들었고, 라이선스 음원이 필요한 6조건은 미측정이다. 기존 32조건 원장의 Nemotron Practical PASS는 **16/32**, 전체 원장은 **Practical 69/126, Strict 35/126**이다. PhaseCoder 6M의 LOCATA 무출력을 직접 분해했고, 독립 학습한 1.5M은 세 데이터셋 모두 논문 공차 밖이었다. [조건별 CSV](audit/protocol-recovery-20261211/conditions.csv) · [동결 원장](evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv)

### 조건별 실측

PhaseCoder의 두 값은 MAE(°) / Acc@10(%)이며 허용 절대 차이는 1° / 2%p다. Nemotron의 값은 DER(%), 공차는 0.5%p다. 반올림 전 수치로 판정했다. PhaseCoder의 ‘부분’은 채점 수식과 공개 데이터 조건을 확인했으나 저자의 VAD 또는 선택 녹음이 미확인이라는 뜻이다. 두 진단 행은 통과 수에서 제외한다. LOCATA Task 3은 논문 본문의 보충 실험으로 MAE만 보고한다. 공개 이동화자 8개 녹음의 유효 음성 439프레임을 모두 채점했다.

| 모델·평가 조건 | 논문값 | 최종 실측값 | 절대 차이 | Practical 공차 충족 | 공식 프로토콜 확인 | 최종 판정 |
| --- | --- | --- | --- | --- | --- | --- |
| PhaseCoder 6M · RSL Dev · 활성 화자 수 적용 | 4.33 / 95.54 | 4.69 / 97.64 | 0.36 / 2.10 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 6M · RSL Test · 활성 화자 수 적용 | 11.63 / 82.31 | 16.62 / 74.58 | 4.99 / 7.73 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 6M · LOCATA · 활성 화자 수 적용 | 7.44 / 86.96 | 10.02 / 69.71 | 2.58 / 17.25 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 6M · LOCATA Task 3 · 논문 보충 실험 | 9.85 | 10.98 | 1.13 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 6M · RSL Test · 모델 출력 구간 | 11.63 / 82.31 | 11.15 / 82.13 | 0.48 / 0.18 | 예 | 미확인 | 수치 통과 · 프로토콜 미확인 |
| PhaseCoder 6M · RSL Dev · GI 8 ms 가중 진단 | 4.33 / 95.54 | 4.96 / 96.98 | 0.63 / 1.44 | 예 | 진단 | 수치 통과 · 시간 단위 상이 |
| PhaseCoder 1.5M · RSL Dev · 독립 학습 | 22.12 / 28.03 | 90.07 / 6.93 | 67.95 / 21.10 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 1.5M · RSL Test · 독립 학습 | 27.77 / 45.73 | 89.96 / 14.99 | 62.19 / 30.74 | 아니오 | 부분 | 공차 밖 |
| PhaseCoder 1.5M · LOCATA · 독립 학습 | 12.87 / 40.00 | 101.55 / 0.00 | 88.68 / 40.00 | 아니오 | 부분 | 공차 밖 |
| Nemotron · DIHARD III · 30.4 s | 12.73 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · DIHARD III · 1.04 s | 13.18 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · DIHARD III · 0.32 s | 13.55 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · CALLHOME-Part2 · 30.4 s | 9.10 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · CALLHOME-Part2 · 1.04 s | 10.29 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · CALLHOME-Part2 · 0.32 s | 11.32 | — | — | — | 채점 규칙만 확인 | 라이선스 음원 미확보 |
| Nemotron · AliMeeting Test Near · 30.4 s | 6.40 | 6.41 | 0.01 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · AliMeeting Test Near · 1.04 s | 6.59 | 6.58 | 0.01 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · AliMeeting Test Near · 0.32 s | 7.19 | 7.21 | 0.02 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · AliMeeting Test Far · 30.4 s | 10.47 | 10.47 | 0.00 | 예 | 확인 | Practical PASS |
| Nemotron · AliMeeting Test Far · 1.04 s | 10.80 | 10.82 | 0.02 | 예 | 확인 | Practical PASS |
| Nemotron · AliMeeting Test Far · 0.32 s | 11.60 | 11.64 | 0.04 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test MHM · 30.4 s | 9.25 | 9.20 | 0.05 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test MHM · 1.04 s | 9.48 | 9.51 | 0.03 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test MHM · 0.32 s | 10.05 | 10.01 | 0.04 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test SDM · 30.4 s | 11.14 | 11.11 | 0.03 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test SDM · 1.04 s | 12.80 | 12.82 | 0.02 | 예 | 확인 | Practical PASS |
| Nemotron · AMI Test SDM · 0.32 s | 12.95 | 13.39 | 0.44 | 예 | 확인 | Practical PASS |
| Nemotron · NOTSOFAR1 MHM · 30.4 s | 6.77 | 6.76 | 0.01 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · NOTSOFAR1 MHM · 1.04 s | 7.70 | 7.79 | 0.09 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · NOTSOFAR1 MHM · 0.32 s | 8.65 | 8.57 | 0.08 | 예 | 정답 확인 · 입력 미확인 | 수치 통과 · 혼합 미확인 |
| Nemotron · NOTSOFAR1 SC · 30.4 s | 11.00 | 10.99 | 0.01 | 예 | 확인 | Practical PASS |
| Nemotron · NOTSOFAR1 SC · 1.04 s | 12.77 | 12.89 | 0.12 | 예 | 확인 | Practical PASS |
| Nemotron · NOTSOFAR1 SC · 0.32 s | 14.53 | 14.41 | 0.12 | 예 | 확인 | Practical PASS |

### PhaseCoder 채점 복원

GI-DOAEnet §IV-D/E, p.2368 식 (26)은 각 음성 프레임에서 VAD로 얻은 활성 화자 수 K를 사용한다. 정답과 추정 방향의 모든 일대일 대응 중 원형 각거리 합이 최소인 대응을 고른 후 K로 나눈다. 식 (27)은 그 **프레임 평균 오차**가 10° 이내인 프레임의 비율이다. 두 화자 오차가 0°와 18°이면 프레임 평균은 9°로 프레임 정답 한 개이며, 화자별 정답은 두 개 중 한 개다. 녹음 안에서 활성 프레임을 평균한 후 녹음을 동일 가중한다. PhaseCoder §4.1은 250 ms 비중첩 음성 프레임과 LOCATA Dev·Eval 평균을 명시한다. [GI-DOAEnet 원문](https://israelcohen.com/wp-content/uploads/2025/06/DNN-Based_Geometry-Invariant_DOA_Estimation_With_Microphone_Positional_Encoding_and_Complexity_Gradual_Training-1.pdf) · [GI 공식 코드](https://github.com/BaekMS/GI-DOAEnet/tree/af865978c783f309fc929f0f2499769a1c5499d5) · [PhaseCoder §4.1](https://arxiv.org/html/2601.21124v2)

| 항목 | 공개 근거 | 이번 적용 |
| --- | --- | --- |
| VAD 입력 | GI는 RSL Dev와 Eval에 WebRTC를 쓴다. 공개 추론 예제는 저장된 VAD를 받으며 실녹음 입력 채널·mode·packet 길이는 명시하지 않는다. | 기존 설정인 원래 샘플레이트의 물리 MIC1, mode 0, 10 ms를 고정했다. 4채널 인덱스 0, 6채널 인덱스 1이다. |
| 활성 프레임 | GI 코드의 16 kHz 신호는 512샘플 창, 128샘플 홉에서 VAD 평균 ≥0.6666을 사용한다. PhaseCoder는 250 ms 변환 규칙을 공개하지 않았다. | RSL은 25패킷 중 ≥17, LOCATA는 각 정답 화자 마스크 점유율 ≥2/3이다. 활성 화자의 추적 좌표가 모두 유효한 프레임을 사용했다. |
| 화자 수·무출력 | GI는 VAD로 얻은 K와 반복 피크 선택을 쓴다. PhaseCoder 공개 방위 헤드는 방향 37개와 no-source 하나를 출력한다. 별도 화자 수 헤드는 없다. | 수식 복원 시 K>0이면 no-source를 제외하고 K개 피크를 골라 모든 활성 프레임을 채점했다. 일반 추론 평가는 무출력을 보존하고 누락을 집계했다. |
| 방향·대응 | PhaseCoder는 360° 순환 오차를, GI 식 (26)은 순열 최적화를 명시한다. | 방향은 클래스 j에 대해 −180°+10°j다. 피크 선택 시 중복 끝점 ±180°를 합치고, 선택한 방향의 ±10°를 억제했다. 최소 원형 각거리 Hungarian 대응을 사용했다. 억제 폭은 인용된 피크 검출법에 따른 재구성이다. |
| 분모·분할 | GI는 발화별 MAE와 프레임 Acc@10의 데이터셋 평균, PhaseCoder는 LOCATA의 공식 Dev와 Eval 평균을 보고한다. | 논문 비교는 녹음별 평균, LOCATA는 분할별 평균에 각각 1/2 가중치다. 프레임 풀링, 출력 조건부, 화자별 지표를 별도로 기록했다. |

RSL Test는 80개·35,064프레임의 기존 6M 예측을 재사용했다. 13,135개 활성 프레임 모두를 채점하면 **16.62° / 74.58%**, 그중 방향이 나온 11,054개만 채점하면 **10.26° / 83.38%**다. 외부 VAD와 무관하게 방향이 나온 11,841개를 채점한 **11.15° / 82.13%**는 수치만 통과한다. 동일 원음에서 GI 비교 모델의 8 ms 결과는 **9.12° / 86.01%**로 GI 논문 **9.17° / 85.96%**와 근접했다. PhaseCoder 방향을 8 ms 창 중심에 대응한 대조군은 Dev **4.96° / 96.98%**, Test **19.46° / 70.49%**였다. [지표 및 분모](audit/protocol-recovery-20261211/metric-recovery.json) · [GI 비교 모델](audit/priority-20261210/phase-rsl-comparator.json)

RSL Dev는 두 거리(1.0·1.5 m)의 고정 음원 방위를 파일명에서 읽고 녹음자 좌표계의 MIC1–4를 사용했다. 공개 데이터의 5° 간격 발화 25,920개 중 마이크 4개를 제공하지 않는 짧은 스테레오 1개를 제외한 **25,919개·208,721프레임**을 식별했다. 논문은 26,199개·10° 간격으로 적었다. 활성 프레임이 있는 25,843개 녹음을 동일 가중하면 **4.69° / 97.64%**, 프레임 풀링은 **4.61° / 97.83%**다. 저자 명단과 VAD가 없어 남은 차이의 원인을 특정할 수 없다. [아카이브 검증](audit/protocol-recovery-20261211/rsl-archive.json) · [녹음별 해시·정답·고정 예측](audit/protocol-recovery-20261211/rsl-dev-scoring.npz) · [데이터셋 설명](https://bidishasharma.github.io/RSL2019/)

### LOCATA 무출력의 원인과 보정 결과

공개 6M 체크포인트의 방위·고도·거리 logits에 각각 softmax를 적용해 공식 출력과 대조했다. 전체 771프레임에서 보관된 방위 argmax가 모두 일치했다. 무출력 448프레임 모두에서 38개 방위 클래스 중 no-source가 1위였다. 별도 임계값에 의해 제거되는 단계는 없었다. 이 프레임의 no-source 확률 중앙값은 **0.745**, 최고 방향과의 logit 차이는 **2.60**, 입력 레벨 중앙값은 **−54.68 dBFS**였다. 아래의 ‘후보 적중’은 정답 활성 화자 중 한 명과 10° 이내를 뜻한다. [프레임별 근거](audit/protocol-recovery-20261211/locata-failure.json) · [세 헤드의 logits·확률·좌표·원음 샘플 오프셋·시각·정답 마스크](audit/protocol-recovery-20261211/locata-heads.npz)

| 구간 | 무출력 | 최고 방향 후보 적중 | 최고 방향 후보 실패 | 정답 K에서 프레임 평균 오차 ≤10° |
| --- | ---: | ---: | ---: | ---: |
| 전체 | 448 | 345 | 103 | 282 |
| Task 1 | 212 | 190 | 22 | 190 |
| Task 2 | 236 | 155 | 81 | 92 |
| 활성 1명 | 282 | 244 | 38 | 244 |
| 활성 2명 | 86 | 54 | 32 | 20 |
| 활성 3명 이상 | 80 | 47 | 33 | 18 |

NAO benchmark2 12채널의 첫 8개와 그 순서의 좌표를 썼다. 원음·VAD·트래커 파일 SHA-256, 48 kHz 원음 샘플 오프셋, 250 ms 창 중심을 대조했다. 좌표 강체 변환 최대 잔차는 1.5×10⁻¹⁵ m, 가장 가까운 트래커 시각과의 최대 차이는 4.0 ms였다. 로컬 순서·정렬에서 무출력을 설명할 오류는 발견되지 않았다. Task 1은 논문과 같은 16개다. Task 2는 공개 15개, 논문 14개이며 공개 녹음 10개에는 동시 활성 3명 이상이 등장한다. 가능한 한 녹음 제외 15가지를 모두 계산했을 때 정답 K의 MAE 범위는 **7.99–10.37°**, Acc@10 범위는 **68.83–76.62%**였다. [공개 LOCATA 평가 명단](audit/priority-20261210/phase-locata-public.json) · [제외 녹음별 결과](audit/protocol-recovery-20261211/metric-recovery.json)

기존 고정 causal gain(최대 20 dB)에 **방향 클래스 확률 합이 no-source 확률보다 크면 방향을 출력**하는 판정을 추가했다. 외부 VAD·정답 없이 동작하며 시험 자료로 임계값을 조정하지 않았다. CLI에서 `--gain causal --speech-decision binary-presence`로 선택한다. 기본값은 기존 38클래스 판정이다. 정답 화자 수를 사용한 행은 논문 수식을 점검하는 진단이다. 독립 출력은 프레임당 최대 한 방향이므로 겹침 발화자의 누락이 남는다. [디코더](local/by_model/phasecoder/phase_decode.py) · [CLI 진입점](local/research_baseline/inference/run.py)

| 조건 | 음성 프레임 | 출력률 % | 출력 MAE ° | 출력 Acc % | 전체 음성 Acc % | 출력 수 부족 | 10° 누락 화자 | 10° 오검출 화자 | 무음 오검출 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 전체 · 원본 | 522 | 14.18 | 5.30 | 86.49 | 12.26 | 761 | 771 | 10 | 0 |
| 전체 · 이진 판정만 | 522 | 31.23 | 7.23 | 76.07 | 23.75 | 672 | 711 | 39 | 0 |
| 전체 · 기존 gain | 522 | 89.46 | 6.33 | 81.80 | 73.18 | 368 | 453 | 85 | 0 |
| 전체 · gain + 이진 판정 | 522 | 96.36 | 6.31 | 81.91 | 78.93 | 332 | 423 | 97 | 6 |
| 전체 · 정답 화자 수 | 522 | 100.00 | 11.42 | 62.45 | 62.45 | 0 | 342 | 342 | 0 |
| Task 1 · 원본 | 237 | 10.55 | 4.42 | 96.00 | 10.13 | 212 | 213 | 1 | 0 |
| Task 1 · 기존 gain | 237 | 86.50 | 4.62 | 94.63 | 81.86 | 32 | 43 | 11 | 0 |
| Task 1 · gain + 이진 판정 | 237 | 97.47 | 4.77 | 93.51 | 91.14 | 6 | 21 | 18 | 3 |
| Task 1 · 정답 화자 수 | 237 | 100.00 | 6.81 | 90.30 | 90.30 | 0 | 23 | 23 | 0 |
| Task 2 · 원본 | 285 | 17.19 | 5.76 | 81.63 | 14.04 | 549 | 558 | 9 | 0 |
| Task 2 · 기존 gain | 285 | 91.93 | 7.67 | 71.76 | 65.96 | 336 | 410 | 74 | 0 |
| Task 2 · gain + 이진 판정 | 285 | 95.44 | 7.61 | 72.06 | 68.77 | 326 | 402 | 79 | 3 |
| Task 2 · 정답 화자 수 | 285 | 100.00 | 15.26 | 39.30 | 39.30 | 0 | 319 | 319 | 0 |

유효 음성 522프레임에는 정답 화자 인스턴스가 835개 있다. 전체 음성 Acc는 무출력을 실패로 센다. 10° 화자 누락·오검출은 일대일 대응 후의 집계로, 잘못된 방향은 두 항목에 각각 하나씩 반영한다. 오검출에는 완전 무음 171프레임의 출력을 포함했다. 나머지 78프레임은 전이 또는 좌표 불확실로 분모에서 제외했다. 원본에서 64/522였던 적중이 보정 후 **412/522**로 증가했고, 완전 무음 오검출도 **0→6**으로 증가했다. 실제 CLI로 처리한 Dev Task 1 첫 녹음은 12프레임 모두 저장된 보정 결과와 일치했다. 기존 gain 단독 대비 판정이 바뀐 프레임은 4개였다.

### PhaseCoder Small 독립 학습

1,533,253파라미터 JAX Small의 99,168스텝 부모와 Adam 상태를 복원해 clean 8,192회, noisy 367회를 연속 학습했다. 유효 배치 512(128×4), 새 발화 crop, 학습 RIR 43개 shard, LibriSpeech train-clean-100, ESC-50 학습 fold 1–4를 사용했다. 공식 마이크 임베딩을 대조하고 마이크 좌표·채널 순서를 함께 변환했으며, 발화가 RIR을 거쳐 해당 프레임에 도달하는지 반영하는 라벨을 적용했다. 합성 검증은 별도 방·dev-clean 화자 768예다. 추가 256스텝에서 훈련 손실 7.058, clean 마지막 6.810, noisy 마지막 7.302였다. 같은 검증셋의 정확한 방위 클래스 적중률은 각각 **5.86%, 6.64%, 3.52%**였다. 논문의 670k clean + 30k noisy 업데이트, 전체 합성 데이터 및 Freesound 구성과 차이가 있다. [학습 코드](local/by_model/phasecoder/phase_small_continue.py) · [학습 곡선·해시·시드](local/by_model/phasecoder/training_runs/independent-107727/training.json) · [가중치 및 재개용 Adam 상태](local/by_model/phasecoder/training_runs/independent-107727/)

독립 모델의 기본 디코더는 RSL Dev 208,721프레임, Test 35,064프레임에서 모두 no-source를 냈으며 LOCATA 유효 음성 522프레임에서도 방향을 내지 못했다. 조건표의 1.5M 수치는 동일 모델에 활성 화자 수를 제공한 결과다. RSL Test에서 강제로 택한 최고 방향은 35,064프레임 중 35,005개가 **−20°**였다. 공간 일반화와 음성 판정 모두 재현에 실패했다. G4는 별도 합성 방 64개에서 활성 2,912예, Wilson 95% 하한 >10%, 2,000스텝 대비 +5%p, 예측 방향 ≥30/37·최빈 <15%, 좌표 순열 시 ≥5%p 하락을 요구하는 연구 기준이다. 서로 다른 자료와 지표를 쓰므로 Table 1의 목표보다 높거나 낮은 단일 기준으로 환산할 수 없다. 기존 G4 판정과 Gemma Adam 11,000 기록을 보존했다. [RSL 실측](audit/protocol-recovery-20261211/metric-recovery.json) · [LOCATA 녹음별 실측](audit/protocol-recovery-20261211/small-locata.json) · [기존 G4 원문 PROTOCOL.md](evidence/historical-documents.zip)

### Nemotron 정답·헤드셋 혼합과 환경 편차

AMI 16개와 AliMeeting 20개의 RTTM은 NTT 강제정렬 revision `9527b7c`와 바이트 단위로 일치했다. NOTSOFAR-1 Eval 160개는 FastMSS revision `e3d6c15` 배포 tar의 RTTM과 일치했다. 두 자료의 해당 평가 폴더에는 별도 UEM이 없어 원음 전체 구간을 사용했다. 기존 36개 실행 명단의 녹음 ID·길이·정답, collar 0 s 및 겹침 포함을 대조했다. CALLHOME의 논문 collar는 0.25 s다. 세 GPU 환경에서 18조건 모두 ±0.5%p, 13조건은 공통으로 ±0.1%p 이내였다. [논문 §3.1](https://arxiv.org/html/2611.12246v1) · [NTT 정답](https://github.com/nttcslab-sp/diar-forced-alignment/tree/9527b7c64846fb38316a610f32e9d3466bd6d8b7) · [FastMSS 정답](https://github.com/popcornell/FastMSS/blob/e3d6c157d5e02c41ba409e3c032e467158b11100/resources/notsofar1-channels_mfa_rttms.tar.gz) · [녹음별 해시](audit/protocol-recovery-20261211/nemotron-protocol.json)

AliMeeting Near는 20개 회의·헤드셋 60개, NOTSOFAR MHM은 80개 혼합·헤드셋 379개를 평가 ID 160개에 대응했다. 로컬 혼합음은 16 kHz 헤드셋을 같은 샘플 인덱스에 맞춰 산술 평균한 24-bit mono다. 추가 gain·지연 보정·리샘플링은 없었다. 길이가 다른 AliMeeting 8건에서 채널 끝을 0으로 채운 구간은 총 5,335샘플이며 그 구간의 정답 발화는 0초였다. 혼합을 재계산한 최대 PCM24 차이는 각각 0.333·0.571 LSB였다. 저자 채널 선택·지연·가중치·정규화 또는 입력 파형 해시가 없어 6조건은 수치 통과로 남긴다. DIHARD III Eval 259개와 CALLHOME Part 2 250개는 라이선스 원음이 필요하다. [AliMeeting PCM 검산](evidence/inputs/nemo-ali-headset-pcm.json) · [NOTSOFAR PCM 검산](evidence/inputs/nemo-nsf-headset-pcm.json)

AMI SDM 0.32 s의 대표값은 기존 기본 환경 NeMo `9b3fd80`, PyTorch 2.12.0+cu132, bf16, 배치 32로 고정했다. 전체 DER는 이 환경 **13.392%**, 다른 두 GPU 환경 **12.895%·13.089%**, 논문 **12.95%**다. TS3003c의 CPU DER는 8.71%, 세 GPU는 9.05%, 8.79%, 13.72%였다. 두 GPU 실행 간 전체 DER 차이 중 약 92%가 이 회의에서 발생했다. 저장된 posterior와 RTTM을 정답 화자 ID에 대응시키면 활성 집합이 처음 갈린 시각은 32.03초다. 두 실행에서 모두 활성일 때 우세 화자가 처음 갈린 시각은 **433.14초(C/B)**, 1초 이상 처음 지속한 구간은 **838.86–840.24초(B/C)**다. 우세 화자가 다른 posterior 구간은 24.72초, 후처리된 RTTM에서 같은 화자 수에 다른 ID를 낸 구간은 22.22초였다. 실행 환경에 따른 출력 민감성이 관측됐으며, 저장된 자료에서 로컬 구현 오류나 최초 내부 cache 원인은 특정되지 않았다. [posterior 비교](audit/protocol-recovery-20261211/nemotron-ami-posterior.json) · [RTTM 대응](audit/protocol-recovery-20261211/nemotron-protocol.json)

### 남은 공식 자산

PhaseCoder의 논문 수치를 공식 조건으로 종결하려면 250 ms VAD·no-source 처리, RSL Dev 명단, LOCATA Task 2의 14개 ID와 겹침 처리, Small 가중치 또는 저자의 학습 데이터·recipe가 필요하다. Nemotron은 헤드셋 2종의 저자 입력 명단과 혼합 절차, 라이선스 데이터 2종의 평가 음원이 남았다. 이번 검증에서 공식 조건으로 종결한 Nemotron 12셀은 이미 동결 원장에 반영되어 있어 전체 원장의 추가 PASS는 0개다.

### 재실행

아래 명령은 `own/baseline`에서 실행한다. 원음과 GPU 없이 결과를 검산하려면 NumPy·SciPy 환경에서 `python local/by_model/phasecoder/phase_verify_recovery.py`를 실행한다. 원음·학습 자료가 설치된 환경에서 `--archive`는 공식 RSL 아카이브를 가리키며, Dev 임시 캐시에는 약 13.4 GB가 필요하다. 프레임별 원본 logits 추출 코드는 별도로 제공한다. [공식 헤드 추출](local/by_model/phasecoder/phase_failure.py) · [공식 PhaseCoder revision](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa)

```bash
cpu=.artifacts/env/phasecoder/bin/python
gpu=.artifacts/env/phasecoder-gpu/bin/python
pc=local/by_model/phasecoder
run=$pc/training_runs/independent-107727
# 학습부터 다시 실행하려면 새 출력 디렉토리를 지정한다.
$gpu -IB "$pc/phase_small_continue.py" /tmp/phasecoder-training
$cpu -IB "$pc/phase_rsl_cache.py" /tmp/phasecoder-rsl --archive /path/to/RSL2019.tar.gz
$gpu -IB "$pc/phase_small_endpoint.py" "$run/small-107727.npz" dev test locata --cache /tmp/phasecoder-rsl
$cpu -IB "$pc/phase_recovery_score.py" --cache /tmp/phasecoder-rsl
$cpu -IB local/by_model/nemotron/nemo_protocol.py
.artifacts/env/nemotron-official-cu13/bin/python -IB local/by_model/nemotron/nemo_posteriors.py
```

## 우선 재현 대상

### Nemotron-3 Diarization

논문 표 1의 Nemotron-3 행은 8개 데이터 조건에서 지연 30.4·1.04·0.32초의 화자분할 오류율(DER)을 보고한다. 기존 CUDA 12·13 실행의 회의별 예측을 독립 채점기로 다시 계산했다. 두 실행 모두 **18/24조건에서 논문과 ±0.5%p 이내**였고, 그중 14조건은 ±0.1%p 이내였다. 최대 차이는 AMI SDM 0.32초의 +0.442%p였다. 18조건 중 AliMeeting Near와 NOTSOFAR1 MHM의 6조건은 로컬 헤드셋 혼합을 사용해 저자 입력과의 파형 일치 여부가 남아 있다. [24조건 결과](audit/priority-20261210/nemotron-table1.json) · [논문 표 1](https://arxiv.org/html/2611.12246v1) · [공식 평가 설정](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/52a432672732425e4c19765b9fec9b5810e6f4ba/README.md)

각 칸은 **논문 DER / PyTorch 2.12·CUDA 13.2 DER**이며 단위는 %다. [환경별 원점수](audit/priority-20261210/nemotron-software-stacks.json)

| 평가 조건 | 30.4초 | 1.04초 | 0.32초 |
|---|---:|---:|---:|
| AliMeeting Near (헤드셋 혼합) | 6.40 / 6.41 | 6.59 / 6.58 | 7.19 / 7.21 |
| AliMeeting Far | 10.47 / 10.47 | 10.80 / 10.82 | 11.60 / 11.64 |
| AMI MHM | 9.25 / 9.20 | 9.48 / 9.51 | 10.05 / 10.01 |
| AMI SDM | 11.14 / 11.11 | 12.80 / 12.82 | 12.95 / 13.39 |
| NOTSOFAR-1 MHM (헤드셋 혼합) | 6.77 / 6.76 | 7.70 / 7.79 | 8.65 / 8.57 |
| NOTSOFAR-1 SC | 11.00 / 10.99 | 12.77 / 12.89 | 14.53 / 14.41 |

AMI SDM 30.4초는 16개 회의 원음에서 공식 체크포인트로 추론도 다시 실행했다. DER는 논문 **11.14%**, GPU는 PyTorch 2.8·2.11·2.12 순서로 **11.43 / 11.13 / 11.11%**, 이번 CPU FP32는 **11.36%**였다. 두 데이터셋의 CPU 실행은 Python 3.13.12, PyTorch 2.12.0+cu132, NeMo 3.1.0+9b3fd80, Lhotse 2.0.0a6에서 배치 크기 1, 시드 42를 사용했다. [입력 해시·설정·전체 예측 RTTM](audit/priority-20261210/nemotron-ami-sdm-cpu.json) · [세 환경과 독립 비교](audit/priority-20261210/nemotron-ami-sdm-cpu-comparison.json)

NOTSOFAR-1 SC 30.4초도 단일채널 원음 160개에서 CPU FP32로 다시 추론했다. DER는 논문 **11.00%**, GPU 세 환경 **10.96–10.99%**, CPU **11.0362%**였다. CPU의 3–4인 녹음 70개는 **7.80%**, 5–7인 녹음 90개는 **13.38%**였다. 전체 160개의 예측 RTTM을 독립 채점기로 다시 확인했다. [원음 해시·전체 예측·공식 채점](audit/priority-20261210/nemotron-nsf-sc-cpu-30.4.json) · [회의별 독립 비교](audit/priority-20261210/nemotron-nsf-sc-cpu-30.4-comparison.json)

공개 6개 데이터 조건의 392개 평가 항목에 대해 오디오와 정답 파일을 대조했다. NOTSOFAR1 MHM은 공식 헤드셋 원음 379개에서 만든 80개 혼합음을 160개 평가 ID에 대응시킨다. NIST `md-eval`로 36회 실행의 예측을 재채점한 결과, 독립 채점기와의 DER 최대 차이는 0.000001%p 미만이었다. [입력 검증](audit/priority-20261210/nemotron-inputs.json) · [NIST 채점 결과](audit/priority-20261210/nemotron-md-eval.json)

`nemo_cpu.py --public-manifest`는 다른 머신에서도 오디오·정답의 절대 경로를 지정한 명단으로 사용할 수 있다. 명단의 상위 디렉토리 이름은 `ali-near`, `ali-far`, `ihm`, `sdm`, `nsf-mhm`, `nsf-sc` 중 하나를 사용한다. 녹음 ID·오디오·정답·재생 시간을 위 입력 검증 파일의 해시와 대조한 뒤 공식 모델을 실행한다.

PyTorch 2.8 / CUDA 12.8로 수행한 기존 독립 설치 2건도 같은 오디오·정답으로 검증했다. 두 설치의 예측 RTTM은 18조건 모두에서 일치했고, 16조건이 논문 대비 ±0.1%p 이내였다. PyTorch 2.8·2.11·2.12 세 환경 모두가 동시에 만족한 조건은 ±0.5%p에서 18개, ±0.1%p에서 13개다. AMI SDM 0.32초 DER는 각각 **12.895 / 13.089 / 13.392%**였고 논문값은 **12.95%**다. [환경별 전 조건 결과](audit/priority-20261210/nemotron-software-stacks.json)

AMI SDM 0.32초에서 환경 차이에 가장 크게 기여한 회의 `TS3003c`를 원음 전 구간에서 CPU FP32로 재실행했다. 이 회의의 DER는 CPU **8.71%**, GPU 세 환경에서 각각 **9.05 / 8.79 / 13.72%**였다. PyTorch 2.11·2.12 환경 간 전체 16개 회의의 DER 차이 0.303%p 중 0.278%p(약 92%)가 이 한 회의에서 발생했다. 환경 간에는 프레임워크 버전과 실행 설정의 차이가 함께 있다. [회의 전체 예측 RTTM](audit/priority-20261210/nemotron-ami-sdm-cpu-0.32-TS3003c.json) · [환경별 회의 DER·전체 기여도](audit/priority-20261210/nemotron-ami-sdm-cpu-0.32-TS3003c-comparison.json)

남은 6조건은 DIHARD III Eval 259개와 CALLHOME Part 2 250개다. 아래 명령은 입력을 검증한다. `--latency 0.32 --output /path/to/new-run`을 붙이면 공식 체크포인트로 추론하고 점수를 저장한다. DIHARD는 LDC 배포본의 `data/flac`, `data/rttm`, `data/uem`을 사용한다. CALLHOME JSONL에는 모노 원음과 녹음별 정답 RTTM 경로를 넣는다. 중첩 발화를 포함하며 경계 허용 구간(collar)은 각각 0초와 0.25초다. [DIHARD 배포본](https://catalog.ldc.upenn.edu/LDC2022S14) · [CALLHOME 정답·분할 출처](evidence/inputs/callhome/origin.json)

LDC가 공개한 DIHARD 예시 `DH_EVAL_0002`(49.32초)는 원음으로 다시 실행했다. 30.4·1.04·0.32초 지연의 CPU DER는 각각 **16.08 / 16.05 / 14.49%**로 기존 GPU 예측의 DER와 모두 일치했다. 공개 예시의 전체 길이를 채점했으며, 이 녹음은 위 18조건 집계에서 제외했다. [30.4초](audit/priority-20261210/nemotron-dihard-sample-cpu-30.4.json) · [1.04초](audit/priority-20261210/nemotron-dihard-sample-cpu-1.04.json) · [0.32초](audit/priority-20261210/nemotron-dihard-sample-cpu-0.32.json)

```bash
# own/baseline/ 기준
nemo=.artifacts/env/nemotron-official-cu13/bin/python
"$nemo" -IB local/by_model/nemotron/nemo_table1.py
python3 -IB local/by_model/nemotron/nemo_inputs.py  # --export /path/to/new-directory 로 평가 명단 생성
"$nemo" -IB local/by_model/nemotron/nemo_crosscheck.py
"$nemo" -IB local/by_model/nemotron/nemo_crosscheck.py --software-stacks
"$nemo" -IB local/by_model/nemotron/nemo_cpu.py
"$nemo" -IB local/by_model/nemotron/nemo_cpu.py --latency 0.32 --session TS3003c
"$nemo" -IB local/by_model/nemotron/nemo_cpu.py --latency 0.32 --dihard-sample
# nemo_inputs.py --export로 만든 6개 명단 중 하나를 원음에서 실행
"$nemo" -IB local/by_model/nemotron/nemo_cpu.py --public-manifest /path/to/export/nsf-sc/audio.jsonl --latency 30.4
"$nemo" -IB local/by_model/nemotron/nemo_crosscheck.py --cpu-result audit/priority-20261210/nemotron-nsf-sc-cpu-30.4.json
"$nemo" -IB local/by_model/nemotron/nemo_licensed.py dihard3 /path/to/LDC2022S14
"$nemo" -IB local/by_model/nemotron/nemo_licensed.py callhome2 /path/to/callhome-part2.jsonl
```

### PhaseCoder

공개 **6M** 가중치의 방향 추정 오차(MAE)와 정답 ±10° 이내 비율(Acc@10)을 비교했다. 허용 오차는 MAE ±1°, Acc@10 ±2%p다. 논문은 발화가 검출된 250 ms 프레임을 사용하며 검출기를 특정하지 않는다. 사전에 정한 로컬 평가 규칙은 WebRTC와 모델 출력을 함께 사용한다. 모델 출력만 사용하는 규칙은 같은 예측을 대상으로 추가 검증했다. 두 경우 모두 녹음별 지표의 평균을 보고한다. [논문 §4.1·표 1](https://arxiv.org/html/2601.21124v2) · [사전 평가 설정](local/recipes/phasecoder_paperfaithful_20261202.py) · [공식 코드·체크포인트](https://github.com/google-deepmind/phasecoder)

| 평가셋 | 논문 MAE / Acc@10 | 모델이 방향을 출력한 프레임 | 그중 WebRTC도 발화로 판정한 프레임 |
|---|---:|---:|---:|
| [RSL 테스트 80개](audit/priority-20261210/phase-rsl-test.json) | 11.63° / 82.31% | **11.15° / 82.13%** | 10.26° / 83.38% |
| [RSL 개발 25,919개](audit/priority-20261210/phase-rsl-development.json) | 4.33° / 95.54% | 4.65° / 97.76% | 4.61° / 97.99% |

테스트 원음에서 모델이 방향을 출력한 11,841프레임을 각 녹음의 고정 방위에 대조하면 두 지표가 허용 오차에 든다. WebRTC 조건은 배열의 첫 번째 마이크에서 10 ms 구간 25개 중 17개 이상을 발화로 판정한 프레임만 사용하며, 이때 787프레임이 빠진다. 개발셋은 같은 녹음에 대한 기존 추론 2회를 재채점했고, 두 규칙 모두 Acc@10이 허용 오차를 벗어났다. RSL 제작자는 5° 간격·두 거리에서 25,920개를 설계했고, 공개 배포본에서 한 파일만 2채널이라 4채널 평가에 25,919개를 사용했다. PhaseCoder 논문에 기재된 수는 26,199개다. [RSL 제작자](https://bidishasharma.github.io/RSL2019/) · [2채널 파일 확인](evidence/inputs/rsl-dev-stereo-interruption.json)

RSL 테스트는 공식 Git 체크아웃(`7db2e47`)과 공개 원음 80개로 독립 실행할 수 있다. 배포 가중치와 원음 해시를 확인하고, 최신 Orbax 로더에 필요한 트리 구조 메타데이터 한 파일을 임시로 생성한다. 이 경로에서 원음 35,064프레임의 클래스가 이전 두 환경의 예측과 모두 일치했다. 실행에 사용한 JAX·Flax 등 패키지 버전과 녹음별 점수를 결과에 기록했다. [독립 실행 코드](local/by_model/phasecoder/phase_rsl_public.py) · [결과·환경 버전](audit/priority-20261210/phase-rsl-public.json) · [RSL2019 공개 원음](https://zenodo.org/records/4925958)

같은 RSL 테스트 원음과 배열 좌표로 논문의 비교 모델 GI-DOAEnet도 실행했다. 공개 PM 체크포인트를 원래의 8 ms 간격으로 채점하면 **9.12° / 86.01%**로, 문헌값 **9.17° / 85.96%**에 근접한다. PhaseCoder에서는 다른 조건을 고정하고 SoXR로 리샘플러만 바꾸면 **10.18° / 83.75%**, WebRTC에서 Silero로 발화 검출기만 바꾸면 **9.22° / 84.80%**였다. 개발셋은 정확히 10°인 프레임이 27,131개여서 경계를 포함하면 Acc@10이 97.99%, 제외하면 79.62%였다. [비교 모델·동일 프레임 결과](audit/priority-20261210/phase-rsl-comparator.json) · [SoXR](audit/priority-20261210/phase-rsl-soxr.json) · [발화 검출기](audit/priority-20261210/phase-rsl-protocol.json) · [개발셋 경계값](audit/priority-20261210/phase-rsl-development.json)

마이크 위치 임베딩의 순서도 검증했다. 공개 가중치를 고정하고 각 입력 패치에 같은 마이크의 좌표가 붙도록 순서만 바꾸면 RSL 테스트는 **24.20° / 43.85%**로 떨어졌고, 정적 LOCATA에서는 발화 522프레임 모두에서 무음 클래스를 출력했다. 베이스라인에는 공개 코드의 순서를 유지했다. [RSL 순서 대조](audit/priority-20261210/phase-rsl-mic-order.json) · [LOCATA 순서 대조](audit/priority-20261210/phase-locata-mic-order.json)

정적 LOCATA에서 논문은 Task 1·2 녹음을 각각 16·14개 사용했고 공개 자료에는 16·15개가 있다. 무보정 입력으로 31개를 모두 실행했을 때 정답 발화 522프레임 중 74개에서 방향을 출력했고, 그중 64개가 ±10° 이내였다. 모든 프레임을 합친 적중률은 출력 프레임 기준 **86.49%**, 전체 발화 기준 **12.26%**다. 개발·평가셋에 같은 가중치를 주고 각 셋의 녹음별 점수를 평균하면 **3.82° / 92.59%**였고, 논문은 **7.44° / 86.96%**다. Task 2에서 한 녹음씩 제외한 15가지 조합 모두 두 지표의 허용 오차를 동시에 충족하지 못했다. 기존에 고정한 인과적 이득 보정을 적용하면 같은 522프레임에서 467개를 출력하고 382개를 맞혔다(**73.18%**). [정적 LOCATA와 녹음 제외 민감도](audit/priority-20261210/phase-locata.json) · [이득 보정 비교](audit/priority-20261210/phase-locata-gain-control.json)

LOCATA도 공개 체크포인트와 원음·위치·발화 주석 244개 파일로 독립 실행했다. 31개 녹음의 771프레임에서 이전 두 환경과 예측 클래스가 모두 일치했다. 방향 출력은 총 78프레임이었고, 그중 발화 주석이 한 샘플도 없는 프레임은 0개였다. [독립 결과·파일 해시](audit/priority-20261210/phase-locata-public.json) · [LOCATA 공개 배포본](https://zenodo.org/records/3630471)

단일 파일 CLI는 기본적으로 `--gain causal`을 사용한다. 위 무보정 측정 조건은 `--gain raw`다. 아래 재실행기는 RSL 테스트 원본 WAV에도 `--rsl-test-dir /path/to/RSL2019/test_data`로 접근할 수 있다. 공개 저장소에서 확인한 가중치는 6M이며, [자체 1.5M 학습 결과](local/by_model/phasecoder/training_runs/)는 논문 1.5M의 정확도에 도달하지 못했다.

LOCATA의 겹침 발화 204프레임 중 38프레임에서 무보정 6M이 방향을 출력했다. 출력 하나를 가장 가까운 화자에 대응시키면 31/38프레임이 10° 이내다. 정답 활성 화자 수를 주고, 비교 논문의 10° 간격 피크 선택과 일대일 대응을 적용하면 같은 프레임에서 11/38이다. 공개 Task 2 녹음 15개 중 10개에는 3명 이상이 동시에 발화하는 구간도 있다. 따라서 어떤 14개를 고르더라도 최소 9개에서 이 구간을 어떻게 처리할지 정해야 한다. 자체 학습한 1.5M 체크포인트 두 개(각 99,168스텝)의 RSL 테스트 MAE는 89.95–90.18°, Acc@10은 1.55–4.88%였다. 논문 Small은 27.77° / 45.73%다. [LOCATA 채점별 분모·결과](audit/priority-20261210/phase-locata-protocol.json) · [LOCATA 비교 모델](audit/priority-20261210/phase-locata-comparator.json) · [Small 실측](audit/priority-20261210/phase-small-real.json) · [피크 선택 방법](https://www.isca-archive.org/interspeech_2023/baek23_interspeech.html)

표 2의 연산량도 동일한 10초 원음에서 검증했다. 2·4·8채널에서 GI-DOAEnet은 문헌 **2.65 / 4.65 / 8.67 GFLOPs**, 실측 **2.66 / 4.65 / 8.67**이었다. 공개 PhaseCoder 6M은 문헌 **8.50 / 16.87 / 33.60**, 실측 **17.86 / 39.05 / 92.12**였다. 동일 가중치의 PyTorch 구현으로 `fvcore`를 실행했고, 공식 JAX 출력과 방위·고도·거리 세 분류 결과가 120개 입력 모두에서 일치했다. PhaseCoder의 선형층만 세어도 **15.99 / 31.73 / 63.22 GFLOPs**다. H100에서의 속도와 메모리는 미검증이다. [PhaseCoder 층별 연산·출력 비교](audit/priority-20261210/phase-table2-fvcore.json) · [GI-DOAEnet 프로파일](audit/priority-20261210/phase-table2-comparator.json)

```bash
phase=.artifacts/env/phasecoder/bin/python
# 독립 RSL 평가. webrtcvad-wheels==2.0.14.post1을 해당 환경에 설치했으면 --webrtc-path 생략
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_rsl_public.py \
  --release models/phasecoder/source --audio-dir /path/to/RSL2019/test_data \
  --webrtc-path .artifacts/tools/rsl-vad --output rsl-test.json
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_locata_public.py \
  --release models/phasecoder/source --data-dir /path/to/LOCATA --output locata-static.json
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_replay.py
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_replay.py --locata-gain
"$phase" -IB local/by_model/phasecoder/phase_development.py
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_replay.py --soxr-control
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_replay.py --paper-mic-order
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$phase" -IB local/by_model/phasecoder/phase_small.py
torch=.artifacts/env/dicow/bin/python
"$torch" -IB local/by_model/phasecoder/phase_comparator.py
"$torch" -IB local/by_model/phasecoder/phase_comparator.py --locata
"$torch" -IB local/by_model/phasecoder/phase_protocol.py locata
"$torch" -IB local/by_model/phasecoder/phase_protocol.py rsl  # silero-vad 6.0 사용
# 표 2는 fvcore==0.1.5.post20221221 필요. 별도 설치 경로는 --fvcore-path로 지정 가능
"$torch" -IB local/by_model/phasecoder/phase_compute.py
"$torch" -IB local/by_model/phasecoder/phase_compute.py --gi-comparator
```

## 모델별 위치

모델마다 `source/`에는 고정 커밋의 공식 Git 체크아웃, `checkpoints/`에는 배포 가중치와 설정, `local/`에는 우리 실행 진입점이 있다. 공식 소스의 라이선스와 제작자 README도 해당 체크아웃에 포함된다.

| 모델 | 용도 | 원본 | 가중치 | 우리 코드 |
|---|---|---|---|---|
| Community-1 | 단일채널 화자분할 → RTTM | [pyannote.audio](models/community/source/) | [Community-1](models/community/checkpoints/release/) | [실행·채점](local/by_model/community/) |
| DiariZen | 단일채널 화자분할 → RTTM | [DiariZen](models/diarizen/source/) | [초기 릴리스·v2·공유 임베딩](models/diarizen/checkpoints/) | [실행·채점](local/by_model/diarizen/) |
| DiCoW v3.3 | 화자 활동을 조건으로 전사 → JSON | [TS-ASR-Whisper](models/dicow/source/) · [공식 파이프라인](models/dicow/source_pipeline/) | [v3.3 및 활동 모델](models/dicow/checkpoints/) | [실행·채점](local/by_model/dicow/) |
| Dixtral_QA | 화자 조건부 전사·QA | [Dixtral](models/dixtral/source/) | [릴리스 설정과 샤드 위치](models/dixtral/checkpoints/release/) | [실행·채점](local/by_model/dixtral/) |
| Nemotron-3 | 스트리밍 화자분할 → RTTM | [NVIDIA NeMo Speech](models/nemotron/source/) | [NeMo 체크포인트](models/nemotron/checkpoints/release/) | [실행](local/by_model/nemotron/) |
| LS-EEND | 8 kHz 화자분할 → RTTM | [FS-EEND](models/lseend/source/) | [AMI·CH·DIHARD·모의 데이터 체크포인트](models/lseend/checkpoints/release/) | [실행·채점](local/by_model/lseend/) |
| SPATEX | 지정한 방향의 화자 음성 추출 → WAV | [SPATEX](models/spatex/source/) | [공개 variable-array 가중치](models/spatex/checkpoints/release/) | [실행·자체 fixed-4 학습](local/by_model/spatex/) |
| PhaseCoder | 다채널 음성의 방위 추정 → CSV | [PhaseCoder](models/phasecoder/source/) | [공개 v1 / 6M 체크포인트](models/phasecoder/checkpoints/release/) | [실행·자체 1.5M 학습](local/by_model/phasecoder/) |
| MOSS-Transcribe-Diarize | 화자별 전사 | [MOSS](models/moss/source/) | [고정 Hub 릴리스](models/moss/checkpoints/release/) | [전용 평가](local/by_model/moss/) |
| ArrayDPS | 다채널 음원 분리 | [ArrayDPS](models/arraydps/source/) | [확산 모델 체크포인트](models/arraydps/checkpoints/release/) | [전용 평가](local/by_model/arraydps/) |

가중치·환경·녹음의 공유 저장소는 `.artifacts`가 가리킨다. 모델별 가중치 경로는 같은 실파일에 연결된다. SPATEX와 PhaseCoder의 공개 체크포인트는 공식 Git 트리에 들어 있다. 자체 학습 결과는 두 모델의 `local/training_runs/`에서 찾는다. 재현을 위해 수정한 upstream 실행본은 `.artifacts/src/`에 있고, 공식 코드에 대한 변경은 [patches/](local/patches/)에서 확인한다. [공식 소스·조건·체크포인트 원장](evidence/ledgers/official_protocol_manifest.json)

**가중치 검증 결과.** 10종의 공식 소스와 서브모듈을 확인했고, 배포 원장에 등록된 파일 106개 중 104개의 SHA-256이 일치했다. 현재 확인할 수 없는 파일은 Dixtral_QA 가중치 샤드 2개다. 두 샤드는 외장 볼륨 `/media/yereum/1897C4D00B061E53`의 고정 revision `83d1ee5649097e4b6c0bd711080aa0cabadd96db`를 가리킨다. 정리 당시 이 볼륨은 마운트되지 않았다. 체크포인트 전체를 사용하려면 해당 볼륨을 연결하거나, 충분한 저장공간에 `python local/tools/fetch_hub.py dixtral --root /path/to/models`로 9.35 GB의 공개 샤드와 설정을 복구한 뒤 릴리스 경로를 연결한다. 두 샤드의 개별 해시는 [배포 파일 원장](evidence/releases.json)에 있다.

## 실행 및 검증

아래 명령은 `own/baseline/` 기준이다. 설치된 공통 CLI는 모델에 맞는 환경을 선택한다. 새 출력 파일명을 사용한다.

```bash
python3 -B -m research_baseline.inference --help
python3 -B -m research_baseline.inference lseend --help
python3 -B -m research_baseline.inference lseend recording.wav speakers.rttm
python3 -B -m research_baseline.inference spatex array.wav target.wav --geometry geometry.json --azimuth 60
```

SPATEX와 PhaseCoder는 입력 채널 순서와 일치하는 미터 단위 `mic_xyz`가 필요하다. DiCoW와 Dixtral의 단일 녹음 경로는 `--activity-rttm` 및 `--conditioning oracle|estimated`를 받는다. MOSS와 ArrayDPS는 위 표의 전용 평가 코드를 사용한다. [공통 입력 계약과 실행 코드](local/research_baseline/inference/run.py) · [데이터셋 단위 ASR 명령](local/research_baseline/inference/cutset.py)

```bash
python3 -B local/prepare_models.py                      # 고정된 공식 소스와 서브모듈 복원
python3 -B local/prepare_models.py --check               # 커밋, 원본 변경 여부, 배포 파일 SHA-256
python3 -B local/prepare_models.py --check spatex lseend
python3 -B -m unittest research_baseline.inference.test_cutset
```

새 checkout에서는 `.artifacts`를 공유 저장소에 연결하거나 빈 저장소로 구성한 뒤 준비한다. 공식 체크아웃은 로컬 Git 원본을 우선 사용하고 필요한 경우 고정 커밋을 원격에서 받는다. 대형 모델 내려받기는 별도다. Hub 릴리스는 [fetch_hub.py](local/tools/fetch_hub.py), LS-EEND·ArrayDPS 직접 배포 파일은 [fetch_direct.py](local/tools/fetch_direct.py), 패치를 적용한 실행본은 [bootstrap.py](local/tools/bootstrap.py), 환경 설치는 [environment.sh](local/recipes/environment.sh)를 사용한다. [고정 버전·환경 목록](locks/)

## 결과와 판정 기준

| 찾고 싶은 것 | 파일 |
|---|---|
| 10종의 논문 표·공식 설정에 대응하는 전체 지표 394행 | [지표별 원장](evidence/ledgers/master_evaluation.csv) |
| 데이터 판본·독립 설치·허용오차까지 검사한 Strict 126조건 | [Strict 원장](evidence/ledgers/FINAL_REPRODUCTION_LEDGER.csv) |
| 연구에서 사용할 수 있는 Practical 126조건 | [Practical 원장](evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv) |
| 별도 관리하는 PhaseCoder/Gemma 24셀 | [Gemma 지표](evidence/ledgers/FINAL_GEMMA_METRICS.csv) |
| 실행별 관측값·산출물 | [실행 증빙](evidence/master-evaluation.csv) · [감사 및 재채점 자료](audit/) |

2026-12-08 동결한 **8종·126조건**에서 Strict 통과는 **35개**, 이를 포함한 Practical 통과는 **69개**다. 모델별 Strict/Practical 통과 수는 Community-1 6/7, DiariZen 10/12, DiCoW 16/20, Dixtral 3/4, Nemotron 0/16, LS-EEND 0/2, SPATEX 0/8, PhaseCoder 0/0이다. MOSS와 ArrayDPS는 10종 지표 원장에서 관리한다. SPATEX의 공개 variable-array 모델과 PhaseCoder의 공개 6M 모델을 실행할 수 있다는 사실은 별도 학습 모델이나 논문 전체 조건의 재현 판정과 구분한다. [동결 집계 및 검증 기록](audit/practical-20261208/validation.json)

## 코드 유지보수와 과거 기록

- [local/by_model/](local/by_model/)은 모델별 진입점이다. 실제 공통 CLI·채점기는 [local/research_baseline/](local/research_baseline/), 실험 실행기는 [local/recipes/](local/recipes/), 자료 준비·검증 도구는 [local/tools/](local/tools/), 회귀 테스트는 [local/tests/](local/tests/)에 있다. 자체 UMA-16 연구는 [local/observations/](local/observations/)에 있다.
- 이전 명령, 관측 실험, 동결된 원장이 사용하는 루트 경로에는 호환 심볼릭 링크가 있다. 실제 코드 편집은 `local/`에서, 데이터 원장 편집은 `evidence/ledgers/`에서 한다.
- 과거 진행 보고서, 실행 명령, 판정 정책, 사전등록 원문 342개를 원래 상대경로와 바이트 그대로 [문서 아카이브](evidence/historical-documents.zip)에 모았다. 과거 실험의 판정 입력을 확인할 때는 `unzip -p evidence/historical-documents.zip PROTOCOL.md`처럼 읽는다. 과거의 원래 경로 전체를 전제로 하는 감사 작업은 정리 전 Git 리비전 `35b7769869`을 별도 작업 트리에 열고 원문과 공유 자산을 연결해 재현할 수 있다.
- 예전 실행의 RAM 파일을 가리키던 끊어진 링크는 [원래 경로 목록](evidence/retired-ram-links.csv.gz)에 기록했다. 등록한 측정값, 판정 원장, 참조 녹음과 체크포인트는 각각의 원장에서 추적한다.
- Dixtral의 11월 29일 재검증 결과는 [판정 기록](audit/reaudit-dixtral/acceptance-test-20261129-0236-sandbox.json)에 있다. 당시 임시 작업본에서 달랐던 파일 23개와 전체 파일의 경로·해시는 [작업본 차이 아카이브](audit/reaudit-dixtral/sandbox-differences.zip)에 보관했다.
