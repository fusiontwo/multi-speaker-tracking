# Practical Reproduction v1.0

2026년 12월 8일 기준이다. **이미 실측값과 Strict 판정이 공개된 뒤 도입한 사후 실용 기준**이다. 비교 단위는 기존 126개 조건, 283개 등록 지표다. Gemma T1–T4의 추가 24셀은 별도 분모다. [Strict 규약](PROTOCOL.md) · [원래 수치표](audit/strict-review-20261208/metrics.csv) · [Practical 원장](PRACTICAL_REPRODUCTION_LEDGER.csv)

## 절대 공차

반올림하기 전의 십진수로 각 설치와 발표값의 절대차를 비교한다. 경계값은 통과다. 예를 들어 DER 20%의 0.5%p 범위는 19.5%부터 20.5%까지다. 양쪽 값이 있으면 모두 충족해야 한다.

| 지표 | 절대 공차 | 적용 근거 |
|---|---:|---|
| DER, WER, cpWER, tcpWER | 0.5%p | 오류율 |
| SI-SDR, SI-SNR, SI-SNRi, SNRi | 0.2 dB | 신호 개선량의 dB 척도 |
| DOA MAE, DOA drift | 1° | 각도 |
| Accuracy, Acc@10, Pres@5, 화자 수 정확도 | 2%p | 맞은 평가 단위의 비율 |
| ROUGE-L | 1점 | 0–100 척도 |
| 화자 수 MAE | 0.01명 | 기존 모델 카드 공차. 평균에서 녹음 100개당 한 명에 해당 |
| STOI | 0.01 | 기존 공차. 0–1 지수의 1/100 |
| PESQ-NB | 0.01점 | 표에 제시한 소수 둘째 자리의 한 단위 |
| SPATEX Table 1 matched ΔIPD / ΔITD / ΔILD | 0.0105 rad / 1.275 μs / 0.0005 dB | 아래 비교 간격 규칙 |
| SPATEX Table 1 unmatched ΔIPD / ΔITD / ΔILD | 0.0155 rad / 0.525 μs / 0.003 dB | 같은 규칙 |
| SPATEX Table 3 ΔIPD / ΔITD | 0.0345 rad / 1.085 μs | 같은 규칙, 다른 구조와의 비교 |

SPATEX의 공간 왜곡 지표는 마이크 쌍별 값을 평가 장면에 걸쳐 평균한다. 8 kHz GCC-PHAT의 개별 지연은 125 μs 단위여서 개별 지연 한 칸을 평균의 공차로 쓰면 논문 표의 모델 차이가 묻힌다. 이 세 지표에서는 **해당 표·조건에서 발표한 SPATEX와 가장 가까운 비교 방법 또는 ablation 사이의 절대차의 절반**을 쓴다. matched의 발표 간격은 0.021 rad, 2.55 μs, 0.001 dB이고 unmatched는 0.031 rad, 1.05 μs, 0.006 dB다. Table 3에서는 두 SPATEX 설정 중 외부 비교 구조와 가장 가까운 간격 0.069 rad, 2.17 μs를 사용한다. 이 비교는 두 SPATEX 설정 사이의 우열까지 보증하지 않는다. 이는 논문 비교 해석을 위한 사후 판단이며 표본 오차의 신뢰구간으로 해석할 수 없다. 발표 대상, 단위, 공식 scorer와 근거가 없는 새 지표는 보류한다. [SPATEX 발표 표와 지표 출처](audit/strict-review-20261208/README.md)

## 지표 역할과 증거

- 논문 표에서 해당 조건이 검증하는 성능을 핵심으로 삼는다. 다중 지표를 주장한 행은 모든 핵심 지표를 함께 본다. Nemotron 논문의 latency별 전체 DER와 모델 카드의 세부 인원별 DER, 화자 수 정확도·MAE는 각각 표시한다. 카드 전용 0.64초 전체 DER와 Community-1의 공개 벤치마크는 별도의 release benchmark다.
- 동일 물리 호스트의 두 설치를 A/B로 기록한다. 두 결과를 평균하여 불일치를 숨기지 않는다. 전체 한쪽 실행만 있는 예외는 같은 조건의 환경·데이터·공식 채점과 독립 재채점 또는 원본 재생 증거를 함께 기록한다. 이번 원장의 단독 승인 예외는 Community-1 8월 MSDWild와 Dixtral AMI SDM이다. 원래 판본의 A/B와 대체 공개판 수치는 각각 보존한다.
- checkpoint 또는 학습 recipe, split, 입력·채널, oracle 여부, 평가 분모, scorer와 핵심 지표의 정합성이 승인 근거다. 장비 커널 또는 당시 묶음의 세부 차이는 결과 해석에 미치는 검증된 영향으로 판단한다. 수정 objective나 외부 모델로 초기화한 학습은 별도 모델로 기록한다.

## 판정 및 동결

| 표시 | 조건별 의미 |
|---|---|
| STRICT PASS | 기존 동결 원장의 PASS. Practical 집계에도 포함 |
| PRACTICAL PASS | 위 핵심 절차와 모든 핵심 지표를 확인했고, 해당 조건의 결과 해석을 바꿀 구현 오류가 남아 있지 않음 |
| NUMERICAL PASS / PROTOCOL UNVERIFIED | 수치가 범위 안이지만 원래 평가 입력·분모·참조 중 중요한 부분이 미확인 |
| RESEARCH READY | 검증된 공개 경로로 연구 가능. 해당 조건은 공식 성능 미승인 |
| NEEDS FIX | 검증된 절차에서 실질적 성능 차이·구현 오류·일반화 실패 |
| BLOCKED | 필수 외부 자산 또는 접근 부재. 일부 재구성 측정이 있는 경우 값과 공차 초과도 함께 기록 |

모델별 연구 투입 가능 범위와 내부 학습 문제는 별도로 기록한다. 공개 체크포인트의 지정 입력에 대한 승인과 독립 재학습 완료는 각각 평가한다. 원장의 PASS 행은 실질적 구현 오류, 평가 오염, oracle 조건·핵심 채점 오류, 성능 회귀 또는 결론을 바꾸는 새 증거가 확인될 때만 다시 연다. [실행 코드](audit/practical-20261208/build.py) · [조건 및 모델 집계](FINAL_BASELINE_READINESS.md)
