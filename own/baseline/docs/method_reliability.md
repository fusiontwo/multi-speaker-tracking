# 6개 다중화자 Baseline의 방법론 검증

SpatialNet-Small과 MCA-DCF-DS 로컬 MC 분기는 각각 LibriCSS 발화 단위 ASR, NOTSOFAR 추정 RTTM 기반 회의 전사의 주 비교군으로 사용할 수 있다. PATSE는 목표 방향 제공 조건, PhaseCoder는 공간 특징과 명시된 위치 디코더, ArrayDPS는 경계와 화자 수 정책이 명시된 중첩 구간 분리에서 정량 비교할 수 있다. Beyond DER는 로컬 학습 및 세션 ID 실패를 분석하는 제한적 재현이다. 보고서의 5개 판정축은 가중치 출처·실제 추론·입력 계약·독립 채점을 각각 반영한다. [PDF](../results/observations/six_method_reliability.pdf) · [방법론 판정표와 체크포인트](../results/tables/method_reliability_qualification.csv) · [수식–코드 대응표](../results/tables/method_reliability_equation_code.csv)

## Beyond DER

기존 67.83%는 **decoupled TA**에 개발셋 활동 임계값 0.25를 적용한 수치다. 시험 129개 회의의 참조 화자 수는 3~7명이고 첫 stop 이전 슬롯 수는 129개 모두 6이었다. 전체 세션에서 한 번 수행한 최적 ID 매칭의 confusion은 34.88%이고, 같은 출력을 정답으로 5초마다 재매칭하면 7.97%다. 10 ms 프레임에서 세션 길이의 최대 반올림 오차는 2.625 ms다. 36개 개발 회의에서 동일한 프레임별 활동 확률에 정답 화자 수를 적용하면 DER는 67.62%에서 68.08%가 됐다. 화자 수 보정만으로 이 가중치의 ID 병합과 장기 추적 오류를 해결할 수 없었다. [기존 지표 분해](../results/metrics/four_model_validation/beyond/decoupled/summary.json) · [실제 파형과 타임라인 24건](../results/figures/beyond_activity_review) · [개발셋 개입 결과](../results/metrics/method_reliability/beyond/eval_original_dev/summary.json)

동일한 합성 파형 3개에서 TA는 실제 배치 정규화로 1·2·4인 화자 수를 모두 학습했다. EDA도 수를 모두 맞혔지만 2인 구간 DER 6.2%로 사전 기준을 통과하지 못했다. 녹음별로 gradient만 누적하면 순전파에서 녹음별 BN 통계를 계산한다. 수정 학습기는 길이가 다른 녹음의 **실제 프레임만** 합쳐 각 BN 통계를 한 번 갱신한다. Attention과 PIT는 녹음별로 계산한다. [배치 정규화 수정](../baselines/beyond_der/physical_batch.py) · [동일 길이 출력·gradient·버퍼 및 가변 길이 추론 검증](../tests/test_beyond_physical_batch.py) · [합성 과적합 곡선](../results/metrics/method_reliability/beyond)

학습 세션 128개와 Dev 61개에서 동일한 로컬 α=1 가중치로 시작해 speaker-hybrid α=2를 각 12 epoch, 192회 업데이트했다. 논문 임계값 0.5/0.5와 Dev DER 상위 10개 평균을 사전에 고정했다. NOTSOFAR 129개에서 기존 배치 방식 DER는 **70.23%**, 실제 배치 방식은 **86.13%**였다. 같은 비교의 JER는 **85.09% → 71.30%**였다. 합성 과적합과 실제 전이의 결과가 달랐다. LOCATA eval 26개에서 DER는 각각 70.32%, 72.34%였다. 두 평가 코호트 모두 훈련과 분리돼 있지만 이전 연구에서 결과를 열람했다. 저자의 약 8만 시간 사전학습 초기화와 동일한 미세조정 말뭉치가 부재하며 이 격차의 기여는 분리 추정되지 않았다. [고정 학습 규약](../results/metrics/method_reliability/beyond/real_protocol.json) · [대조 가중치](../results/metrics/method_reliability/beyond/real_serial/averaged.pt) · [수정 가중치](../results/metrics/method_reliability/beyond/real_physical/averaged.pt) · [수정 후 채점](../results/metrics/method_reliability/beyond/eval_physical/summary.json)

## PhaseCoder

LOCATA 26개 녹음의 단일 활성 음원 270프레임 중 10° 이내인 것은 공개 Colab 각도 매핑에서 원래 레벨 및 공통 gain 모두 0개, signed 매핑에서 원래 레벨 31개와 공통 gain 235개다. 공통 gain은 모든 채널에 같은 양수를 곱해 녹음의 피크를 0.9로 맞춘다. 단일 음원 프레임에서 유효한 방위각 출력은 32개에서 266개로 증가했다. 3차원 실측 좌표의 +x 기준 반시계 방향, 48 kHz의 28개 마이크 쌍의 도달시간 차이, 16 kHz 공통 리샘플링을 검산했다. 직접음 12방향에서 signed 매핑은 93/96, 샘플과 좌표를 함께 역순으로 하면 90/96, 좌표와 기대 방향을 함께 90° 회전하면 93/96이었다. 세 조건의 Colab 매핑은 각각 0/96이었다. [프레임·좌표·도달시간 검산](../results/metrics/method_reliability/phasecoder/summary.json) · [물리 방향별 결과](../results/metrics/method_reliability/phasecoder/known_bearings.jsonl) · [공식 95개 파라미터 트리 leaf와 출력 일치](../results/metrics/four_model_validation/phasecoder/summary.json)

다중 음원에서 한 개 출력의 최근접 정답 일치는 127/189프레임, 검출한 방향에 대응하는 음원은 127/484개다. 위치별 거리 MAE는 공통 gain을 적용한 실제 단일 음원의 유효 출력 264개에서 1.02 m였다. 실제 고도는 참조 좌표에서 계산할 수 있으나 공개 가중치의 elevation bin 경계가 확정되지 않았다. 물리 각도로 환산한 고도 성능은 미확정이다. signed 조건은 로컬 전이 디코더로 명시하며 원 논문 표의 동일 조건 점수라고 주장할 수 없다. [공식 모델](https://github.com/google-deepmind/phasecoder) · [논문](https://proceedings.mlr.press/v306/dementyev26a.html)

## ArrayDPS

기존 400-step 파형을 원문과 같은 직접음·초기반사·후기 잔향 합의 참조 마이크 음상으로 채점했다. 3개 합성 장면의 5개 구간, 13개 목표를 평가했다. 4·7채널에서 평균 SI-SDR은 원음 −3.79 dB에서 각각 −3.44·−4.15 dB였다. 같은 FCP 필터 추정 절차를 IVA 초기 출력과 최종 출력에 적용하면 전체 마이크 혼합음의 복원 SNR은 각각 8.56→17.74, 5.79→17.51 dB로 향상됐다. 목표 음원에 대한 간섭·직교 잔차, 원음의 척도를 유지하는 SDR, 저자 채점기 및 SI-SDR을 별도 보존했다. [참조별 채점](../results/metrics/method_reliability/arraydps/source_images.jsonl) · [공식 혼합음 오차 항 재측정](../results/metrics/method_reliability/arraydps/data_terms.jsonl)

각 18개 실녹음 중첩 구간에서 LibriCSS cpWER는 61.12→85.82%, NOTSOFAR는 61.78→91.89%였다. 전자는 치환이 26→174, 후자는 23→93이었다. 36구간 모두 음향적 MDL 추정 수가 정답인 2와 일치했고, cpWER의 순열 최적화와 원음·출력 클리핑 여부를 확인했다. 6구간에서는 공식 prior와 400-step solver를 유지하면서 분리기 입력에 공통 gain을 적용하고 ASR 앞에서 역변환한 조건, 기존 파형의 ASR 레벨만 바꾼 조건까지 비교했다. 표에 각 조건의 **오류 단어 수와 동일한 분모**가 있다. 분리기 입력 레벨만 바꾸고 ASR 앞에서 원래 레벨로 복원하면 LibriCSS 3구간은 107/73→11/73 오류, NOTSOFAR 3구간은 43/43→137/43 오류였다. NOTSOFAR 한 구간의 정답은 12단어였고 삽입이 108단어 발생했다. 구간별 분리 음상의 정답은 합성 자료에만 있다. [회의 오류](../results/metrics/method_reliability/arraydps/meeting_errors.jsonl) · [입력 레벨별 성적](../results/tables/method_reliability_array_gain.csv) · [논문](https://proceedings.mlr.press/v267/xu25f.html)

## 재현과 보존

아래 명령은 저장소 루트에서 실행한다. 재학습을 처음부터 그대로 반복할 때는 이전 결과·등록 파일을 복제한 별도 작업공간을 사용한다. 체크포인트와 이전 보고서의 일치만 확인하려면 마지막 명령으로 충분하다.

```bash
bash scripts/method_reliability.sh capacity
bash scripts/method_reliability.sh training
bash scripts/method_reliability.sh scoring
bash scripts/method_reliability.sh phase
bash scripts/method_reliability.sh array
bash scripts/method_reliability.sh array-level
bash scripts/method_reliability.sh test
bash scripts/method_reliability.sh report
bash scripts/method_reliability.sh verify
```

배치 수정을 제외한 기존 모델·학습 진입점은 원래 스냅숏에 있다. 새 학습은 원본 α=1 가중치, seed 2026, 기존 23-mel 특징 및 라벨의 SHA-256이 같은 경우에 시작한다. 과적합 비교의 seed는 20261123이다. 학습은 RTX 5080에서 순차 실행했고, 임시 epoch 가중치는 RAM 디스크에서 평균 계산 후 정리했다. 분리기 입력 gain 검증도 학습이 끝난 후 같은 GPU에서 수행했다. [신규 소스와 측정값 무결성](../results/logs/method_reliability_delivery.json) · [기존 6종 결과](four_model_qualification.md) · [실행 환경](../results/logs/four_model_environment.json) · [쌍체 신뢰구간](../results/metrics/method_reliability/paired_intervals.json) · [Beyond DER 원문](https://arxiv.org/html/2609.27315v1)
