# Figure index and camera-ready captions

논문 Motivation의 첫 그림으로 F7을 권한다. F4는 호출 수와 실측 CPU를 같은 운용점에서 비교한다. F5와 F6는 강한 고정 배열을 기준으로 설계 주장의 범위를 정한다. 모든 PNG는 400 dpi이며, PDF는 임베드된 TrueType 벡터, SVG는 편집 가능한 텍스트다.

## F1_duration

**실제 같은 발화에서 관측 시간을 늘리면 어느 단서가 이득을 얻는가?**

공식 평가의 같은 긴 발화 127개·26회에서 위치 3곳을 잘라 계산한 등록 화자 오류율이다. 발화 내 반복을 먼저 평균했다. 우측은 NOTSOFAR A 47회, AMI 15회, ICSI 12회의 짧은 발화와 나머지 간 Voice 오류 차이다. 점별 95% 회의 구간이다.

Left, error on 127 held-out utterances observed at six durations, with repeated crop positions averaged within utterances. Right, within-corpus difference in voice error between naturally short and longer turns. Intervals resample meetings.

**관찰.** 0.25초에서 0.75초로 늘리면서 Voice의 상대 정확도가 30.71%p 상승했다 [21.76, 41.83]. 서로 다른 발화 유형이 섞이는 자연 비교에서는 세 코퍼스를 각자 채점했다.

**범위.** 0.75초 한 점에서의 우위 구간은 0을 포함한다. 4초 이상 원천을 잘랐으며 세 코퍼스의 장치와 전사 관행이 다르다.

권장 용도 · 논문 본문

[PDF](figures/F1_duration.pdf) · [SVG](figures/F1_duration.svg) · [PNG](figures/F1_duration.png) · [생성 코드](code/figures.py) · [F1_controlled](figures/source_data/F1_controlled.csv) · [F1_corpora](figures/source_data/F1_corpora.csv)

## F2_joint

**어떤 발화를 Voice만, Spatial만, 또는 둘 다 맞히는가?**

공식 평가 34회·616개. 좌측은 각 그룹에서 두 모델의 정오를 상호 배타적으로 집계했다. 우측 녹색은 Voice, 청색은 Spatial에 유리한 고정 ID 정확도 차이다. 괄호는 표본 수다. 회의 5개 또는 발화 20개 미만인 칸에는 수만 표시했다. 굵은 수는 점별 95% 회의 구간이 0을 포함하지 않는 차이다.

Four mutually exclusive outcomes and the paired accuracy difference across duration and registered-angle bins. Cells with fewer than 20 targets or five meetings show only counts. Bold differences have pointwise intervals excluding zero. No interpolation.

**관찰.** 0.75초 초과·15° 이내에서 56개 중 Voice만 27개, Spatial만 0개였다. 0.75초 이하·15° 초과에서는 107개 중 각각 6개와 18개였다.

**범위.** 간격 조회에는 실제 표적 ID를 쓴다. 즉시 쓸 수 있는 온라인 단서와 다르다. 세부 칸은 소표본이며 Holm 보정 후 일반적인 경계선을 주장할 수 없다.

권장 용도 · 논문 본문 또는 F1 보조

[PDF](figures/F2_joint.pdf) · [SVG](figures/F2_joint.svg) · [PNG](figures/F2_joint.png) · [생성 코드](code/figures.py) · [F2_disjoint_outcomes](figures/source_data/F2_disjoint_outcomes.csv) · [F2_grid](figures/source_data/F2_grid.csv)

## F3_recoverability

**Voice의 실패와 공간 처리의 이득은 얼마나 구분되는가?**

실제 DiariZen 검출 3,324구간·34회. 좌측은 개발 분위수로 자른 Voice margin별 실제 활성 시간 중 Voice 오류·균등 결합 복구·훼손이다. 우측은 기존 게이트가 호출한 807개에서 사전 등록 각도 차이(개발 중앙값 86°)와 호출 후 관측된 방향 margin(약 31°)으로 나눈 순복구다. 오차 막대는 95% 회의 구간이다.

Fractions of detected active time with a wrong voice identity, a repair, or a newly damaged identity. Within 807 low-margin requests, the enrolled candidate separation is available before processing. The measured spatial margin requires running SRP. Error bars resample meetings.

**관찰.** 중간 margin에서 복구 1.36%, 훼손 2.67%다. 같은 저신뢰 요청에서도 공간 margin이 작을 때 순복구 3.00%p, 클 때 20.31%p다.

**범위.** 후자 그룹의 시간과 사용 가능한 후처리 비용을 분리해야 한다. 공간 margin 작은 그룹은 구간이 넓고 두 집단의 차이는 관찰적이다.

권장 용도 · 논문 본문

[PDF](figures/F3_recoverability.pdf) · [SVG](figures/F3_recoverability.svg) · [PNG](figures/F3_recoverability.png) · [생성 코드](code/figures.py) · [F3_low_margin](figures/source_data/F3_low_margin.csv) · [F3_margins](figures/source_data/F3_margins.csv)

## F4_budget

**호출을 줄이면 어느 비용이 줄며 무엇을 복구하는가?**

공식 D 3,324구간. 가로축은 실제 요청률이다. 개발 임계값을 고정한 Voice margin·사전 gain 정책과, 같은 수의 요청을 회의별로 배분한 100회 무작위 평균 및 정답 기반 최적 선택을 비교한다. 무작위·oracle 곡선은 Voice margin 정책의 요청 수에 대응한다. 오른쪽은 같은 807회 요청에서 항상 켜 둔 S+V 대비 공간 호출 수, 귀속 CPU, 공통 검출기를 포함한 전체 CPU의 절감률이다. 세로 점선과 빈 원은 같은 운용점이다. 정책별 DER·Miss·Confusion·95% 구간은 원표에 있다.

DER, gross fixed-ID repairs and collateral damage as the observed SRP request rate varies. Random and optimal selectors match each meeting’s voice-gate budget. At the circled operating point, the entire 3,324-segment population was replayed from waveform to enrolled identity. The right panel compares requests, attribution CPU, and CPU including the common DiariZen front end replayed on all 34 meetings. Intervals resample meetings.

**관찰.** 공간 호출, 귀속 CPU, 검출 포함 CPU의 절감률은 각각 75.72%, 3.05% [2.88, 3.21], 0.035% [0.032, 0.039]다. 단일 출력의 Miss는 모든 예산에서 21.91%였다.

**범위.** 전체 CPU는 같은 회의에서 측정한 전단과 귀속의 CPU초를 합산했다. 모델 로딩·등록 준비·장치 전력은 측정 범위 밖이다. Oracle은 바람직한 처리를 알 수 있는 사후 상한이다. 시각적 연결선 사이의 예산에서 측정값을 주장하지 않는다.

권장 용도 · 논문 본문

[PDF](figures/F4_budget.pdf) · [SVG](figures/F4_budget.svg) · [PNG](figures/F4_budget.png) · [생성 코드](code/figures.py) · [F4_cost_scope](figures/source_data/F4_cost_scope.csv) · [F4_cpu](figures/source_data/F4_cpu.csv) · [F4_policies](figures/source_data/F4_policies.csv)

## F5_history

**처리 요청이 늦으면 빠진 과거를 되살릴 가치가 있는가?**

좌측은 616개에서 기존 394개 요청의 표적·시각·등록 fallback을 고정한 파형 재생이다. 우측은 4→7에서 같은 125 ms pilot으로 호출되고 네 지연에서 모두 적격인 190개·30회의 실제 오류 수다. 각 셀은 같은 표적 집합이며, —는 요청 지연을 넘는 보존 조건이다.

Left, keep the same 394 requests and decision times while changing the four-channel core. Right, errors for exactly 190 eligible targets at four delays and five retention settings. Dashes denote infeasible history longer than the delay.

**관찰.** 기존 초기 배치에서 17복구·2훼손 [순 2.44%p, 0.20–5.02], 개발 최적 배치에서 7복구·2훼손 [0.81%p, −0.15–2.03]이다. 190개 공통 집단은 지연·보존에 따라 34–37개 오류였다.

**범위.** 모두 저장된 음원을 시간 제한에 맞게 잘라 재생했다. 수집 단계의 전력과 실시간 요청 지연은 다른 측정이다. 190개는 1.04초 이상이라 짧은 발화로 외삽할 수 없다.

권장 용도 · 논문 본문 또는 보조

[PDF](figures/F5_history.pdf) · [SVG](figures/F5_history.svg) · [PNG](figures/F5_history.png) · [생성 코드](code/figures.py) · [F5_delay](figures/source_data/F5_delay.csv) · [F5_matched](figures/source_data/F5_matched.csv)

## F6_channel_cost

**강한 고정 배치와 같은 시간 예산에서 동적 방식이 이기는가?**

616개·34회의 고정 ID 오류율과 같은 34회에서 확률 표집한 151개의 평균 CPU 시간을 결합했다. 각 정책을 세 번 순서 교대 측정했다. 고정 2/4/6/7은 개발 147개에서 각 크기의 모든 배열을 탐색했다. 삼각형·다이아몬드는 다섯 확장 쌍, 원은 개발 pair-frame 한도에서 선택한 경로다. 오른쪽은 실제 CPU 한도 안의 최선 고정 무작위 혼합과의 정확도 차이 및 회의 95% 구간이다.

Fixed configurations were selected by exhaustive development search. Points combine accuracy on 616 targets with weighted, warm CPU measurements on 151 paired targets. The fixed comparator can randomly mix two fixed masks within the measured budget. Intervals condition on measured costs.

**관찰.** 고정 6채널은 78개 오류다. 2→7과 4→6의 250 ms 버퍼는 각 75개를 틀렸으나, 개발 정보만으로 고른 두 동적 경로의 동일 예산 이득은 +0.21%p 및 −1.97%p로 양쪽 구간에 0이 든다.

**범위.** 5종 경로를 함께 공개했다. 평가셋에서 사후 고른 최선의 조합을 배치 가능한 새 정책으로 해석할 수 없다. 동일 CPU 혼합의 신뢰구간은 지연 추정의 불확실성을 추가 전파하지 않는다.

권장 용도 · 논문 본문

[PDF](figures/F6_channel_cost.pdf) · [SVG](figures/F6_channel_cost.svg) · [PNG](figures/F6_channel_cost.png) · [생성 코드](code/figures.py) · [F6_equal_cpu](figures/source_data/F6_equal_cpu.csv) · [F6_measured](figures/source_data/F6_measured.csv)

## F7_output_capacity

**화자 점수나 처리량을 바꾸지 않고 출력 형식만 바꾸면 얼마나 달라지는가?**

같은 34회·3,324개 구간과 5,570.861 참조 화자-초. (a)는 구간마다 단일 ID를 반드시 출력할 때 달성할 수 있는 최저 DER의 원인별 분해다. (b)의 세 조건은 동일한 DiariZen 트랙, 동일한 등록 및 실제 동일 303회의 Voice 관측을 사용한다. 단일 ID는 누적 투표 또는 정답으로 고른다. 다중 출력은 누적 투표로 매긴 ID 전체를 유지한다. (b)는 등록 신원을 고정한 시간 오류와 회의 단위 95% 구간이다. (c)는 Community-1 및 DiariZen v2의 익명 트랙에서 단일 ID 최저 DER과 원 DER의 차이다. 점은 회의별 대응 95% 구간을 보인다. 회의 시리즈/방별 민감도는 원표에 있다.

(a) Minimum DER with one identity per detected interval. (b) Identical tracks and 303 ECAPA calls projected to one or multiple registered identities. The single-ID oracle maximizes fixed-identity time credit among the predicted candidates. (c) Single-ID oracle DER minus native anonymous-track DER in three external corpora. Intervals resample meetings within corpus. Source data include meeting-series/room sensitivity.

**관찰.** 동일한 후보에서 정답을 보고 최선의 한 명을 골라도 고정 ID 오류 24.06%다. 동시 ID를 유지하면 15.85%다. 차이는 8.21%p [6.55, 9.79]다. AMI·AliMeeting의 단일 ID 하한과 원 DER 차이는 Community-1에서 +2.06·+3.96%p, DiariZen v2에서 +5.90·+11.95%p였다. AISHELL-4의 Community-1 차이는 −1.34%p였다.

**범위.** DiariZen의 익명 트랙 자체는 회의 전체를 본다. 투표는 해당 시점까지의 근거만 사용한다. Community-1의 AMI 시리즈·AliMeeting 방 단위 구간은 0을 포함하며 AISHELL-4의 방은 두 개뿐이다. 미등록 화자 일반화·스트리밍 검출·전체 시스템 에너지 우위는 검증하지 않았다.

권장 용도 · 논문 본문 · 교수님 우선 공유

[PDF](figures/F7_output_capacity.pdf) · [SVG](figures/F7_output_capacity.svg) · [PNG](figures/F7_output_capacity.png) · [생성 코드](code/figures.py) · [F7_cross_corpus](figures/source_data/F7_cross_corpus.csv) · [F7_floor](figures/source_data/F7_floor.csv) · [F7_matched_output](figures/source_data/F7_matched_output.csv) · [F7_stopping](figures/source_data/F7_stopping.csv) · [F7_track_binding](figures/source_data/F7_track_binding.csv)

