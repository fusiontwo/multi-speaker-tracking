# Figure 색인

마감 결과 · 2026-12-04 09:01 KST · 20261203T233924KST

| Figure | Research question | Key observation | Evidence strength | Recommended usage | 공유 |
| --- | --- | --- | --- | --- | --- |
| M1 | RQ1·RQ3 | 두 언어 모델의 오류가 가장 많이 겹친다. Qwen의 모호 그룹 대 전체 DER 차이는 그룹별 화자 순열로 −4.41%p, 회의 전체 순열을 고정하면 +0.81%p다. | 한정된 표본·경계 조건은 캡션에 표시 | Proposal figure |  |
| M2 | RQ1 | 음성 단서의 짧은 발화 취약성과 방향 간격에 따른 공간 모델의 비단조적인 변화가 함께 관찰된다. | 한정된 표본·경계 조건은 캡션에 표시 | Supplementary / Internal analysis |  |
| M3 | RQ3 | 기존 언어 모델이 공동 실패 13개 중 5개를 맞혔다. 실제 불일치 102개에 Astra를 호출하자 균등 S/V 오류 9개를 고치고 11개를 새로 도입했다(순개선 −0.32%p, 회의 95% CI −2.18~1.72). | 902개 전수/공동 오류 13개 | Main paper figure | 교수님 공유 |
| M4 | RQ1·RQ2 | 세 코퍼스에서 짧은 발화의 음성 오류가 증가했다. 같은 원본의 0.25초 crop에서는 Spatial이, 0.75초에서는 Acoustic이 더 낮은 오류를 보였다. | 세 코퍼스+동일 발화 통제 | Main paper figure | 교수님 공유 |
| M5 | RQ4·RQ6 | 음성 실패 신호는 AMI·ICSI에서도 남았다. S/V 결합은 새 28회의 329개 발화에서 33개를 순회복했으며, 두 가중 방식의 총 오류 수는 같았다. 실제 검출 구간에서 게이트는 공간을 807회 요청해 음성 단독 대비 DER을 0.82%p [0.44, 1.21] 줄였다. | 공식 평가 34회/616개 | Main paper figure | 교수님 공유 |
| M6 | RQ5·RQ6 | 같은 4채널 기록에 추가 3채널의 과거 신호를 제공하면 17개를 복구하고 2개를 새로 틀렸다. 4채널 기록만 보존한 정책은 고정 6채널보다 43개를 더 틀렸다. 고정 좌석 UMA 재생에서는 분산 2~16채널의 오류가 모두 0이었다. | 자연 회의 34개/실물 1개 원 콘텐츠 | Main paper figure | 교수님 공유 |
| S1 | RQ2 | 공식 34개 표적에서 1→3개 등록의 순개선은 Qwen 4B Q4 +4.41%p, Astra +14.71%p, 공간 -1.47%p, 음성 +5.88%p였다. | 한정된 표본·경계 조건은 캡션에 표시 | Supplementary / Internal analysis |  |
| S2 | RQ1·RQ2 | 공식 평가 34개 회의에서 Astra의 10턴 오류 15개가 전체 이전 대화에서는 6개로 줄었다. | 한정된 표본·경계 조건은 캡션에 표시 | Supplementary / Internal analysis |  |
| S3 | RQ2 | 공식 평가에서 WebRTC와 ASR 경계로 바꾸면 1초 길이 정책의 DER 이득이 확인되지 않았다. WebRTC에서는 실제 20 ms 프레임 순서로 모든 라우팅 결정을 재현했다. | 한정된 표본·경계 조건은 캡션에 표시 | Supplementary / Internal analysis |  |
| S4 | RQ4 | 음성 위험 점수가 낮은 발화에서는 오류가 더 적다. | 한정된 표본·경계 조건은 캡션에 표시 | Supplementary / Internal analysis |  |
| S5 | RQ1 | 간섭 조건에 따라 두 음향 계열 귀속기의 오류가 달라졌다. | 한정된 표본·경계 조건은 캡션에 표시 | Supplementary / Internal analysis |  |
| S6 | RQ4·RQ6 | 1초 규칙은 음성 단독보다 발화당 8.57 ms를 절약했다(95% CI 7.20–10.12). 균등 결합은 18개, 길이 규칙은 20개, 음성 단독은 31개를 틀렸다. | 한정된 표본·경계 조건은 캡션에 표시 | Supplementary / Internal analysis |  |

## M1 · conditions and overlap

(a) 평가 발화 수를 조건 아래에 표시했다. 각 회의·조건에서 화자순열을 다시 맞춘 DER이다. (b) Q·A·S·V는 범례 순서다. 분모는 적어도 한 모델이 틀린 발화다. 구간은 회의 bootstrap 95% CI다.

(a) Counts below conditions give utterances. DER uses an optimal mapping within each meeting and condition. (b) Q, A, S and V follow the legend. The denominator is the union of both error sets. Intervals are meeting-bootstrap 95% CIs.

**관찰.** 두 언어 모델의 오류가 가장 많이 겹친다. Qwen의 모호 그룹 대 전체 DER 차이는 그룹별 화자 순열로 −4.41%p, 회의 전체 순열을 고정하면 +0.81%p다.

**범위.** 성공적인 검출이 전제된 비중첩 평가. 그룹별 재매핑 효과와 오류 기저율을 고려해야 한다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M1_conditions_and_overlap.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M1_conditions_and_overlap.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M1_conditions_and_overlap.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_M1.py) · [M1_conditions_and_overlap_der.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M1_conditions_and_overlap_der.csv) · [M1_conditions_and_overlap_pairs.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M1_conditions_and_overlap_pairs.csv)

## M2 · condition gradients

텍스트 엔트로피, 등록 화자의 추정 방향 간격, 원래 발화 길이에 따른 SAE와 회의 bootstrap 95% CI. 5개 미만 발화 또는 2개 미만 회의의 점은 생략했다.

Fixed-ID error by text entropy, enrollment-derived angular separation and natural utterance duration. Bars are 95% meeting-bootstrap CIs. Bins with fewer than five utterances or two meetings are omitted.

**관찰.** 음성 단서의 짧은 발화 취약성과 방향 간격에 따른 공간 모델의 비단조적인 변화가 함께 관찰된다.

**범위.** 자연 발화 비교는 관찰 분석이다. 간격은 정답 화자로 조회한 등록 DOA 대리지표이고, 일부 각도 구간에는 소수 회의만 있다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/M2_condition_gradients.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/M2_condition_gradients.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/M2_condition_gradients.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_M2.py) · [M2_condition_gradients_angle.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M2_condition_gradients_angle.csv) · [M2_condition_gradients_duration.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M2_condition_gradients_duration.csv) · [M2_condition_gradients_entropy.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M2_condition_gradients_entropy.csv)

## M3 · conditional recovery

(a) 행에 있는 모델이 실패했을 때 다른 모델이 정답을 맞힌 비율이다. (b) 902개 중 S/V 공동 오류 13개와, 그중 WeSpeaker도 실패한 7개에서 10턴 Qwen·Astra의 정답을 구분한다. (c) 별도 공식 평가 616개에서 S/V 불일치 시 등록 정보로 고른 두 후보를 전체 과거 Astra에 제공했다. 낮은 margin 조건은 개발에서 정했다. 양수는 균등 S/V의 오류를 고친 수, 음수는 정답을 틀리게 바꾼 수다.

(a) Fraction of errors of the row model recovered by the column model. (b) Ten-turn language verdicts on 13 joint spatial and ECAPA errors within the 902 targets, including the seven also missed by WeSpeaker. (c) Actual full-history Astra calls restricted to two S/V candidates on 616 official targets. Positive counts are corrections to uniform S/V, negative counts are newly introduced errors. The margin threshold was fixed on development.

**관찰.** 기존 언어 모델이 공동 실패 13개 중 5개를 맞혔다. 실제 불일치 102개에 Astra를 호출하자 균등 S/V 오류 9개를 고치고 11개를 새로 도입했다(순개선 −0.32%p, 회의 95% CI −2.18~1.72).

**범위.** (a,b)는 정답으로 식별한 오류에서의 잠재 회복이다. (c)는 정답 없이 호출한 별도 정책이다. 문맥 탐색의 34개를 제외한 582개에서도 9복구·10신규였다. 두 LLM의 관련 오류 수가 작아 독립 기여의 일반화는 제한된다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M3_conditional_recovery.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M3_conditional_recovery.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M3_conditional_recovery.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_M3.py) · [M3_conditional_recovery_actual_gates.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M3_conditional_recovery_actual_gates.csv) · [M3_conditional_recovery_directed.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M3_conditional_recovery_directed.csv) · [M3_conditional_recovery_full_context_diagnostic.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M3_conditional_recovery_full_context_diagnostic.csv) · [M3_conditional_recovery_second_encoder.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M3_conditional_recovery_second_encoder.csv) · [M3_conditional_recovery_sv_counts.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M3_conditional_recovery_sv_counts.csv)

## M4 · short speech across corpora

(a) ECAPA의 자연 발화 ≤0.75초와 나머지 간 고정 ID 오류율 차이. 괄호는 회의 수다. (b) 37개 회의에서 4초 이상인 같은 발화 175개를 세 위치에서 잘랐다. 구간은 회의 단위 95% CI다.

(a) ECAPA error difference between natural speech ≤0.75 s and longer speech. Parentheses give meeting counts. (b) Three crops at each duration for the same 175 utterances from 37 meetings. Intervals are meeting-bootstrap 95% CIs.

**관찰.** 세 코퍼스에서 짧은 발화의 음성 오류가 증가했다. 같은 원본의 0.25초 crop에서는 Spatial이, 0.75초에서는 Acoustic이 더 낮은 오류를 보였다.

**범위.** AMI·ICSI의 녹음 및 경계 정책이 다르다. crop은 4초 이상인 NOTSOFAR 발화에 한정하며 원본 전사는 사용하지 않았다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M4_short_speech_across_corpora.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M4_short_speech_across_corpora.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M4_short_speech_across_corpora.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_M4.py) · [M4_short_speech_across_corpora_paired_corpora.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M4_short_speech_across_corpora_paired_corpora.csv) · [M4_short_speech_across_corpora_within_utterance.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M4_short_speech_across_corpora_within_utterance.csv)

## M5 · predicting and recovering failures

(a) 공식 평가 B의 616개에서 입력 특징 기반 오류 판별. L은 텍스트 특징을 사용했다. (b) NOTSOFAR에서 고정한 길이·상위 cosine·margin 세 특징의 음성 위험 추정기. C-new는 A에서 제외됐던 28회의 329개 발화다. (c) B는 원 위험 모델, C는 이식 가능한 점수 기반 위험 모델을 사용한다. 구간은 회의 95% CI다. (d) DiariZen의 실제 검출 3,324구간에서 동일 구간을 사용했다. Gate는 개발에서 동결한 음성 cosine margin이 작을 때만 공간 점수를 더한다. 회의 단위 95% CI다.

(a) Failure detection on the 616 official B targets using input-only features, including text proxies for the LLMs. (b) A three-feature acoustic risk model frozen on NOTSOFAR and applied unchanged. C-new contains 329 targets from 28 previously excluded meetings. (c) Uniform and risk-weighted fusion relative to acoustic only; B uses the full risk model and C uses the portable model. Bars are meeting-bootstrap 95% CIs. (d) All three comparisons use the same 3,324 DiariZen segments. The gate adds spatial scores only when the endpoint acoustic margin is below its frozen development threshold.

**관찰.** 음성 실패 신호는 AMI·ICSI에서도 남았다. S/V 결합은 새 28회의 329개 발화에서 33개를 순회복했으며, 두 가중 방식의 총 오류 수는 같았다. 실제 검출 구간에서 게이트는 공간을 807회 요청해 음성 단독 대비 DER을 0.82%p [0.44, 1.21] 줄였다.

**범위.** B는 화자당 3개, C는 1개 등록이다. C-new 28회의 명단과 9개 방은 B에도 등장했다. 코퍼스별 분모와 오류 기저율이 다르다. 식별 불가 ASR/오디오 오류는 위험특징을 정의할 수 없어 별도 coverage에 포함했다. 게이트 대 균등 결합 차이는 +0.21%p [-0.31, 0.88]였다. 게이트 대 음성 단독의 방 9개 기준 세 비교 Holm p=0.094. 처리 시간은 이 패널에서 측정하지 않았다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M5_predicting_and_recovering_failures.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M5_predicting_and_recovering_failures.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M5_predicting_and_recovering_failures.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_M5.py) · [M5_predicting_and_recovering_failures_detected_segment_policies.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M5_predicting_and_recovering_failures_detected_segment_policies.csv) · [M5_predicting_and_recovering_failures_independent_fusion.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M5_predicting_and_recovering_failures_independent_fusion.csv) · [M5_predicting_and_recovering_failures_policies.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M5_predicting_and_recovering_failures_policies.csv) · [M5_predicting_and_recovering_failures_reliability.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M5_predicting_and_recovering_failures_reliability.csv) · [M5_predicting_and_recovering_failures_transport.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M5_predicting_and_recovering_failures_transport.csv)

## M6 · accuracy and channel cost

(a) 공식 평가 34개 회의 616발화에서 채널 수(숫자), 배열, 추가처리 정책을 비교했다. (b) 첫 0.25초로 결정한 동일한 394번의 추가 채널 요청에서 기존 4채널의 전체 신호를 보존했다. 왼쪽은 새 3채널의 과거까지 저장한 효과, 오른쪽은 기존 4채널의 과거만 갖는 정책과 고정 6채널의 차이다. 양수는 첫 정책의 오류 감소이며 구간은 회의별 짝지은 95% CI다. (c) 실물 UMA-16 A2는 고정 좌석을 제공했다. (a,c)의 시간은 워밍업 후 세 번의 중앙값을 창별 평균했다.

(a) Measured cost and error on 616 targets from 34 meetings. Numbers mark channel counts. (b) The same 0.25 s gate requested three extra channels 394 times. The four original channels retain all past frames in both arms. The left point isolates history of the three extra channels. The right compares four-channel history against continuous fixed six. Positive values favor the first policy. Intervals are paired meeting-bootstrap 95% CIs. (c) Physical UMA-16 A2 replay with calibrated seats. Panels (a,c) average the median of three warmed runs per window.

**관찰.** 같은 4채널 기록에 추가 3채널의 과거 신호를 제공하면 17개를 복구하고 2개를 새로 틀렸다. 4채널 기록만 보존한 정책은 고정 6채널보다 43개를 더 틀렸다. 고정 좌석 UMA 재생에서는 분산 2~16채널의 오류가 모두 0이었다.

**범위.** 채널 활성화·20 ms 전환은 저장된 녹음에서 소프트웨어로 모사했다. UMA 패널은 단일 원 콘텐츠의 재생이다. 물리적 전력과 USB 전송량은 측정하지 않았다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M6_accuracy_and_channel_cost.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M6_accuracy_and_channel_cost.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M6_accuracy_and_channel_cost.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_M6.py) · [M6_accuracy_and_channel_cost_acquisition.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M6_accuracy_and_channel_cost_acquisition.csv) · [M6_accuracy_and_channel_cost_conditional_cost.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M6_accuracy_and_channel_cost_conditional_cost.csv) · [M6_accuracy_and_channel_cost_natural.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M6_accuracy_and_channel_cost_natural.csv) · [M6_accuracy_and_channel_cost_paired_recovery.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M6_accuracy_and_channel_cost_paired_recovery.csv) · [M6_accuracy_and_channel_cost_physical_replay.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/M6_accuracy_and_channel_cost_physical_replay.csv)

## S1 · enrollment dose

(a,b) 같은 ID와 시드로 선택한 공간·음성 등록 결과이며 눈금 아래는 각 용량의 평가 발화 수다. (c) 공식 34회에서 1개씩 고정한 대상에 같은 10턴을 주고 화자당 등록을 1개에서 3개로 늘렸다. Qwen 4B Q4와 Astra, 두 신호 모델에 같은 두 시드의 등록 ID를 사용했다. 양수는 3개 등록의 이득이다. 구간은 회의 95% CI다.

(a,b) Spatial and voice registration using the same example IDs. Counts beneath each dose show eligible targets. (c) One locked target per official meeting, ten past turns, and two matched draws of the same reference IDs for every model. A positive change favors three references over one. Bars are 95% meeting-bootstrap intervals.

**관찰.** 공식 34개 표적에서 1→3개 등록의 순개선은 Qwen 4B Q4 +4.41%p, Astra +14.71%p, 공간 -1.47%p, 음성 +5.88%p였다.

**범위.** 전체 코호트의 초 기준 결과는 등록 가능 범위가 달라진다. 34개 공통 목표는 회의당 한 발화이며, 3개 초과 등록의 언어 결과는 AMI·ICSI 소표본으로 제한된다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S1_enrollment_dose.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S1_enrollment_dose.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S1_enrollment_dose.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_S1.py) · [S1_enrollment_dose_accuracy.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S1_enrollment_dose_accuracy.csv) · [S1_enrollment_dose_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S1_enrollment_dose_coverage.csv) · [S1_enrollment_dose_official_one_to_three.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S1_enrollment_dose_official_one_to_three.csv) · [S1_enrollment_dose_qwen4q_official.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S1_enrollment_dose_qwen4q_official.csv)

## S2 · matched context

공식 평가에서 여섯 문맥을 모두 처리한 표적. (a) 모델별 같은 표적의 SAE, 괄호는 표적 수. (b) 두 모델의 실제 입력 해시가 일치하는 표적에서 새 10턴 대조군 대비 SAE 변화. 세로선은 회의 단위 95% CI다.

Official-evaluation targets with all six context conditions. (a) Within-model SAE; legend counts are targets. (b) Change from a fresh ten-turn control on the same inputs for both models. Lines show meeting-bootstrap 95% intervals.

**관찰.** 공식 평가 34개 회의에서 Astra의 10턴 오류 15개가 전체 이전 대화에서는 6개로 줄었다.

**범위.** Astra는 회의당 한 표적이다. 전체 대 10턴의 다섯 비교 Holm p=0.059이며, 서비스 추론은 비결정적이다. 왼쪽의 모델별 표적 집합은 다르다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S2_matched_context.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S2_matched_context.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S2_matched_context.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_S2.py) · [S2_matched_context_astra_full_panel.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S2_matched_context_astra_full_panel.csv) · [S2_matched_context_official_same_keys.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S2_matched_context_official_same_keys.csv) · [S2_matched_context_shared_target_changes.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S2_matched_context_shared_target_changes.csv)

## S3 · real segmentation

(a) 모든 분할 방법의 결과가 있는 같은 회의 47개에서 등록 후 UEM의 DER을 분해했다. 처음 네 조건은 ECAPA 단일 화자 출력, 마지막은 원 다중 화자 출력이다. (b) 공식 평가 34회에서 개발 회의로 고정한 1초 기준으로 Spatial·ECAPA를 선택한 효과다. 구간은 짝지은 회의 95% CI다.

(a) DER components for 47 meetings common to all segmenters, scored over the post-enrollment UEM. The first four use single-speaker ECAPA and the last uses native multi-speaker output. (b) Paired DER reduction relative to ECAPA on all 34 official meetings using the one-second routing rule frozen on development. Bars show 95% meeting-bootstrap intervals.

**관찰.** 공식 평가에서 WebRTC와 ASR 경계로 바꾸면 1초 길이 정책의 DER 이득이 확인되지 않았다. WebRTC에서는 실제 20 ms 프레임 순서로 모든 라우팅 결정을 재현했다.

**범위.** Oracle activity도 단일 화자 출력으로 참 중첩의 두 번째 화자를 놓칠 수 있다. ASR 경계는 offline이며 WebRTC의 종점 확정에는 일반적으로 200 ms가 추가된다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S3_real_segmentation.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S3_real_segmentation.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S3_real_segmentation.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_S3.py) · [S3_real_segmentation_decomposition.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S3_real_segmentation_decomposition.csv) · [S3_real_segmentation_matched_meetings.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S3_real_segmentation_matched_meetings.csv) · [S3_real_segmentation_official_duration_routes.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S3_real_segmentation_official_duration_routes.csv)

## S4 · risk and calibration

공식 평가의 사전 예측 실패확률이 낮은 발화부터 받아들이면서 실제 오류율을 표시했다. 별표집 없는 616개 평가 발화다.

Observed error among increasingly large fractions of the 616 official evaluation utterances, accepted in order of predicted risk.

**관찰.** 음성 위험 점수가 낮은 발화에서는 오류가 더 적다.

**범위.** 언어 위험 모델은 텍스트 대리지표에 의존한다. calibration bin별 support와 평균 점수는 동봉한 CSV에 있다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S4_risk_and_calibration.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S4_risk_and_calibration.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S4_risk_and_calibration.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_S4.py) · [S4_risk_and_calibration_calibration.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S4_risk_and_calibration_calibration.csv) · [S4_risk_and_calibration_risk_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S4_risk_and_calibration_risk_coverage.csv)

## S5 · noise and overlap

같은 902개 원음에 설정된 SNR의 잡음 또는 다른 등록 화자의 등전력 음성을 겹쳤다. 목표는 원발화 화자 한 명이다. 구간은 회의 단위 95% CI다.

Gaussian noise at specified SNRs or equal-power speech from another enrolled speaker was added to the same 902 targets. The original single target remains the scoring identity. Intervals resample meetings.

**관찰.** 간섭 조건에 따라 두 음향 계열 귀속기의 오류가 달라졌다.

**범위.** 실제 잡음 분포와 자연 중첩률의 추정이 아니다. 이 단일 표적 과제로 다중화자 활동 검출 성능을 측정할 수 없다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S5_noise_and_overlap.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S5_noise_and_overlap.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S5_noise_and_overlap.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_S5.py) · [S5_noise_and_overlap_interventions.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S5_noise_and_overlap_interventions.csv)

## S6 · measured routing cost

공식 평가 34회의 616개 정답 구간에서 실제로 요청된 채널만 읽고 해당 모델만 실행했다. (a) 등록 ID 고정 오류율. (b) 같은 발화에서 세 번 순서를 바꿔 측정한 시간의 중앙값을 발화 전체에 평균했다. 모든 구간은 회의 단위 95% CI다. 모델은 CPU에 미리 올렸다.

Five frozen policies on 616 oracle segments in 34 official evaluation meetings. (a) Fixed-ID attribution error. (b) Mean per-utterance wall time from waveform access to decision, using the median of three randomized warm CPU runs per target. Intervals resample meetings.

**관찰.** 1초 규칙은 음성 단독보다 발화당 8.57 ms를 절약했다(95% CI 7.20–10.12). 균등 결합은 18개, 길이 규칙은 20개, 음성 단독은 31개를 틀렸다.

**범위.** 길이와 구간 종료를 알고 처리하는 조건이다. 실제 분할에서는 같은 길이 규칙의 DER 개선이 확인되지 않았다. 같은 평균 시간을 허용한 고정 처리 조합 대비 길이 규칙의 오류 감소는 +1.17%p [−0.62, 3.64]였다. 서비스 대기·마이크 전력은 포함되지 않는다.

[PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S6_measured_routing_cost.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S6_measured_routing_cost.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/supplementary/S6_measured_routing_cost.png) · [생성 코드](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code/plot_S6.py) · [S6_measured_routing_cost_endpoint_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S6_measured_routing_cost_endpoint_metrics.csv) · [S6_measured_routing_cost_equal_budget_fixed_mixtures.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S6_measured_routing_cost_equal_budget_fixed_mixtures.csv) · [S6_measured_routing_cost_replay_checks.csv](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data/S6_measured_routing_cost_replay_checks.csv)
