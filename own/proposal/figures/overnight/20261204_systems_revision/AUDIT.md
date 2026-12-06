# 원 Figure와 원본 산출물 감사

기준 커밋 `a241b563b2f1b52759847b7a4d527c54b31c0516`. 기존 run `20261203T233924KST`의 12개 도판, 36개 렌더링 파일, 12개 Python 진입점과 38개 원천 표를 추적했다. 평가기 31개를 격리 사본에서 재실행했다. 대형 모델의 과거 생성 과정은 보관된 입력 해시·원응답·모델 영수증을 확인하고 채점을 재실행했다. 원본 가중치와 오디오 경로는 읽기 전용 입력으로 재사용했다.

## 원본 보존 및 발견 사항

원자료 인벤토리 2,031개, 모델 인벤토리 45개, overnight 산출물 인벤토리 7,054개를 SHA-256으로 확인했다. 중복 제거 후 9,091개 파일이다. 기존 실험과 새 작업의 출력 디렉터리는 별개다. 재생성한 PDF와 보존 PDF는 동일한 Poppler 렌더러·120 dpi에서 픽셀 단위로 비교했다. [해시 검증](results/source_integrity.json) · [재생성 단계](results/original_audit_steps.csv) · [표별 해시·판정](results/original_figure_audit.csv) · [컬럼 차이](results/original_column_differences.csv) · [렌더링 대조](results/original_visual_replay.csv).

M5의 `*_policies.csv`는 현재 생성기가 내보내지 않는 구버전 표다. E11 정책 원표에서 같은 행과 열을 선택하자 값이 일치했다. M6의 `natural.csv`에서 재측정하는 경량 정책 결정 시간으로 인해 `compute_ms`와 `rtf`에 작은 차이가 생겼다. 정확도·화자 예측·비용의 원 측정 기록은 재현됐다. S2의 diagnostics 폴더에는 45개 회의 Astra, 31개 회의 Qwen, 4개 회의 Qwen4Q의 과거 중간 집계가 있다. 해당 CSV에 개별 표적 키·중간 스냅샷이 없어 당시의 정확한 표본 구성은 식별할 수 없다. 최종 S2는 동일한 공식 34개 키에서 재구성했다.

## 입력, 분모 및 누출 검토

A는 train/dev/eval을 합친 47회·902개, B는 공식 eval 129회 중 등록·추출 규칙을 충족한 34회·616개다. 원 주석 58,428개 → 시간·텍스트 유효 56,961개 → 다른 유효 발화와 교차하지 않는 6,569개 → 모든 화자에 등록 예시 3개가 있는 회의의 2,623개 → 마지막 등록이 끝난 뒤 902개다. A 47회 중 19회에 NaturalMeeting 태그가 있다. L/S/V의 등록 ID와 표적 ID를 맞췄다. B는 A 안에 포함된다. D는 등록 종료부터 녹음 끝까지를 채점하므로 침묵·동시 발화·미검출이 분모에 영향을 준다. 공식 D의 기준은 34회, 5,570.861 참조 화자-초이다. 코퍼스, 동일 원천 재생, 회의 반복과 같은 의존성을 구분했다.

L은 익명 ID별 등록 예문, 발화 시작 전 **끝난** 이전 전사 및 현재 전사를 받는다. 정답 과거 화자, 파일명, 회의·표적 ID는 프롬프트에서 제외했다. Qwen 30B는 Qwen3-30B-A3B-Instruct-2507 Q4_K_M llama.cpp, 원 4B는 BF16, 수정본의 로컬 대조는 4B Q4_K_M이다. Astra는 실제 식별자 gpt-6.2-astra, max reasoning, 포함 구독 세션이다. 동일 입력이어도 원격 버전과 출력은 변할 수 있다. S는 7채널 16 kHz, 512/256 FFT/hop, 300–3500 Hz, 1° 격자와 등록 방향 원형 평균을 쓴다. V는 ch0 ECAPA-TDNN 192차원, 정규화한 등록 중심과 cosine 비교다. 후보 점수는 표적 혼합음과 등록 자료에서 나오며 경로에 표적 화자명이 없다. 실제 인물의 학습 코퍼스 중복까지 식별할 수는 없다.

고정 ID SAE는 틀린 표적 수를 전체 표적 수로 나눈다. 미등록 ID·무효 응답을 오류에 포함한다. DER은 (Miss + false alarm + confusion) / 참조 화자-초, collar 0, overlap 포함, 회의별 최적 화자 순열로 합산한다. A/B UEM은 고른 발화들의 합집합이다. D에서는 연속 UEM이다. 등록 고정 오류 및 subset별 재매핑 결과를 별도로 기록했다. cpWER은 화자별 단어 스트림의 최소 편집거리 합을 전역 최소 순열로 채점한다. 정답 전사 재할당과 ASR 전사 채점은 별도이다. 원 그림의 회의 부트스트랩은 10,000회·시드 20261203이다.

외부 검출기 비교는 인접 baseline 저장소의 NIST 원 평가 묶음, 실행 프로토콜과 회의별 RTTM 해시를 추적했다. 세 데이터셋 56개 회의에 대해 원 익명 트랙과 단일 ID 오라클을 동일 UEM에서 다시 채점했다. 공식 비교 두 검출기와 철회된 AISHELL-4 전처리 두 변형을 구분했다. [검출기 입력 인벤토리](results/transport_input_hashes.csv) · [외부 채점 대조](results/transport_nist_check.csv).

## Figure별 감사 기록

### M1

**Source.** E00 per_meeting, E07 pairwise; original five prediction streams and common ID manifest.

A 902/47; L-ambiguous 547, S-ambiguous 107, short 164. DER with a new optimal permutation per meeting and subset. Error intersection divided by union, six pairs.

Subset optimization reverses a language trend. No speech-detection errors can occur with these valid fixed-boundary outputs.

[Original PDF](../20261203T233924KST/main/M1_conditions_and_overlap.pdf) · [Original script](../20261203T233924KST/code/plot_M1.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [M1_conditions_and_overlap_der.csv](../20261203T233924KST/source_data/M1_conditions_and_overlap_der.csv) | 16 × 6 | 일치 |
| [M1_conditions_and_overlap_pairs.csv](../20261203T233924KST/source_data/M1_conditions_and_overlap_pairs.csv) | 6 × 19 | 일치 |

### M2

**Source.** E04 entropy_bins, E05 angle_bins, E06 duration_bins; reference combinations, enrolled SRP and target duration.

A 902; SAE counts incorrect enrolled IDs equally. Bootstrap by meeting; omitted points have <5 targets or <2 meetings.

True speaker indexes enrolled angular gap for retrospective diagnosis. Never supply this field to a selector.

[Original PDF](../20261203T233924KST/supplementary/M2_condition_gradients.pdf) · [Original script](../20261203T233924KST/code/plot_M2.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [M2_condition_gradients_angle.csv](../20261203T233924KST/source_data/M2_condition_gradients_angle.csv) | 32 × 26 | 일치 |
| [M2_condition_gradients_duration.csv](../20261203T233924KST/source_data/M2_condition_gradients_duration.csv) | 28 × 26 | 일치 |
| [M2_condition_gradients_entropy.csv](../20261203T233924KST/source_data/M2_condition_gradients_entropy.csv) | 20 × 26 | 일치 |

### M3

**Source.** E07 recovery, sv_recovery, two_acoustic_encoder_joint_errors; E11 selective_astra raw responses.

A 902; conditional recovery normalized by row-model errors. Both S/V fail on 13, second encoder also fails on 7. B 616 separately measures deployable disagreement routing (102 or 74 actual calls).

Error-selected 13 and full-history case review are oracle strata. Actual call results support a separate estimand.

[Original PDF](../20261203T233924KST/main/M3_conditional_recovery.pdf) · [Original script](../20261203T233924KST/code/plot_M3.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [M3_conditional_recovery_actual_gates.csv](../20261203T233924KST/source_data/M3_conditional_recovery_actual_gates.csv) | 2 × 25 | 일치 |
| [M3_conditional_recovery_directed.csv](../20261203T233924KST/source_data/M3_conditional_recovery_directed.csv) | 12 × 7 | 일치 |
| [M3_conditional_recovery_full_context_diagnostic.csv](../20261203T233924KST/source_data/M3_conditional_recovery_full_context_diagnostic.csv) | 4 × 18 | 일치 |
| [M3_conditional_recovery_second_encoder.csv](../20261203T233924KST/source_data/M3_conditional_recovery_second_encoder.csv) | 6 × 10 | 일치 |
| [M3_conditional_recovery_sv_counts.csv](../20261203T233924KST/source_data/M3_conditional_recovery_sv_counts.csv) | 1 × 10 | 일치 |

### M4

**Source.** E08 short_vs_long from scored cross-corpus rows; E06 interventions from per-target crop journals.

NOTSOFAR 164/738; AMI 125/320; ICSI 46/297 short/long. 175 eligible long utterances from 37 meetings sampled at 3 crop positions. Fixed-ID SAE, paired meeting resampling.

Voice-only corpora comparison. Repeated crops and fixed seats do not constitute independent meetings. F1 reports B separately.

[Original PDF](../20261203T233924KST/main/M4_short_speech_across_corpora.pdf) · [Original script](../20261203T233924KST/code/plot_M4.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [M4_short_speech_across_corpora_paired_corpora.csv](../20261203T233924KST/source_data/M4_short_speech_across_corpora_paired_corpora.csv) | 3 × 11 | 일치 |
| [M4_short_speech_across_corpora_within_utterance.csv](../20261203T233924KST/source_data/M4_short_speech_across_corpora_within_utterance.csv) | 12 × 16 | 일치 |

### M5

**Source.** E10 metrics and transported_risk; E11 policy_metrics; E12 candidate scores, detected tracks and NIST checks.

B 616 near-ideal targets, C-new 329/28 with one registration, cross-corpus Voice reliability, D 3324/34 detected segments. AUPRC, SAE change, meeting-permuted DER.

C meeting IDs are new but rooms/participants can recur. The old call fraction was a score-replay count. Real CPU census now in F4.

[Original PDF](../20261203T233924KST/main/M5_predicting_and_recovering_failures.pdf) · [Original script](../20261203T233924KST/code/plot_M5.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [M5_predicting_and_recovering_failures_detected_segment_policies.csv](../20261203T233924KST/source_data/M5_predicting_and_recovering_failures_detected_segment_policies.csv) | 6 × 18 | 일치 |
| [M5_predicting_and_recovering_failures_independent_fusion.csv](../20261203T233924KST/source_data/M5_predicting_and_recovering_failures_independent_fusion.csv) | 4 × 19 | 일치 |
| [M5_predicting_and_recovering_failures_policies.csv](../20261203T233924KST/source_data/M5_predicting_and_recovering_failures_policies.csv) | 5 × 17 | 일치 · E11 원표에서 복원 |
| [M5_predicting_and_recovering_failures_reliability.csv](../20261203T233924KST/source_data/M5_predicting_and_recovering_failures_reliability.csv) | 4 × 17 | 일치 |
| [M5_predicting_and_recovering_failures_transport.csv](../20261203T233924KST/source_data/M5_predicting_and_recovering_failures_transport.csv) | 4 × 11 | 일치 |

### M6

**Source.** E13 per-mask journals, E14 causal and retained_core traces/conditional_cpu; original UMA replay.

B 616 real-array oracle targets. Native geometry and request pilot vary by original method. Fixed-ID SAE, measured spatial cost, buffer switch and per-target corrected/damaged. UMA 402 trials on a single source programme.

UMA reproductions share content. Frozen-core control, stronger fixed masks and new full-pipeline timing materially reduce the original buffer advantage.

[Original PDF](../20261203T233924KST/main/M6_accuracy_and_channel_cost.pdf) · [Original script](../20261203T233924KST/code/plot_M6.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [M6_accuracy_and_channel_cost_acquisition.csv](../20261203T233924KST/source_data/M6_accuracy_and_channel_cost_acquisition.csv) | 5 × 22 | 일치 |
| [M6_accuracy_and_channel_cost_conditional_cost.csv](../20261203T233924KST/source_data/M6_accuracy_and_channel_cost_conditional_cost.csv) | 2 × 5 | 일치 |
| [M6_accuracy_and_channel_cost_natural.csv](../20261203T233924KST/source_data/M6_accuracy_and_channel_cost_natural.csv) | 27 × 19 | 시간 컬럼 차이 |
| [M6_accuracy_and_channel_cost_paired_recovery.csv](../20261203T233924KST/source_data/M6_accuracy_and_channel_cost_paired_recovery.csv) | 4 × 12 | 일치 |
| [M6_accuracy_and_channel_cost_physical_replay.csv](../20261203T233924KST/source_data/M6_accuracy_and_channel_cost_physical_replay.csv) | 29 × 17 | 일치 |

### S1

**Source.** E02 enrollment lists, wave/embedding dose predictions, actual local and Astra responses.

Per-dose eligibility changes. Count, duration, common-key sets and coverage separate. One target per 34 official meetings in primary 1→3 language contrast.

One or more seeds on the same speaker or target are repeats. Registration is labeled, historical and disjoint. Hard reference shortages reduce coverage.

[Original PDF](../20261203T233924KST/supplementary/S1_enrollment_dose.pdf) · [Original script](../20261203T233924KST/code/plot_S1.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [S1_enrollment_dose_accuracy.csv](../20261203T233924KST/source_data/S1_enrollment_dose_accuracy.csv) | 16 × 8 | 일치 |
| [S1_enrollment_dose_coverage.csv](../20261203T233924KST/source_data/S1_enrollment_dose_coverage.csv) | 1551 × 6 | 일치 |
| [S1_enrollment_dose_official_one_to_three.csv](../20261203T233924KST/source_data/S1_enrollment_dose_official_one_to_three.csv) | 3 × 12 | 일치 |
| [S1_enrollment_dose_qwen4q_official.csv](../20261203T233924KST/source_data/S1_enrollment_dose_qwen4q_official.csv) | 1 × 12 | 일치 |

### S2

**Source.** E03 original prompts, six matched raw responses, context_model_interaction and astra_official_contrasts.

34 held-out meetings, one common key per meeting. Match target, enrolled text and roster, change number of prior unlabeled turns. SAE; paired contrasts and multiplicity checks.

Full prior transcript uses more lexical information; current and previous reference transcripts provided. Original causal text context and offline recognition differ.

[Original PDF](../20261203T233924KST/supplementary/S2_matched_context.pdf) · [Original script](../20261203T233924KST/code/plot_S2.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [S2_matched_context_astra_full_panel.csv](../20261203T233924KST/source_data/S2_matched_context_astra_full_panel.csv) | 20 × 16 | 일치 |
| [S2_matched_context_official_same_keys.csv](../20261203T233924KST/source_data/S2_matched_context_official_same_keys.csv) | 18 × 6 | 일치 |
| [S2_matched_context_shared_target_changes.csv](../20261203T233924KST/source_data/S2_matched_context_shared_target_changes.csv) | 6 × 17 | 일치 |

### S3

**Source.** E12 per_meeting and routed tracks; native, Oracle activity, WebRTC, ASR and DiariZen; md-eval.

47 matched meetings, 7607.575 reference speaker-s in decomposition; official duration-route contrasts use 34. DER components in a continuous post-registration UEM.

Native diarizer can emit concurrent identities. Attribution baseline assigns one ID per interval. F7 quantifies the resulting output constraint.

[Original PDF](../20261203T233924KST/supplementary/S3_real_segmentation.pdf) · [Original script](../20261203T233924KST/code/plot_S3.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [S3_real_segmentation_decomposition.csv](../20261203T233924KST/source_data/S3_real_segmentation_decomposition.csv) | 5 × 10 | 일치 |
| [S3_real_segmentation_matched_meetings.csv](../20261203T233924KST/source_data/S3_real_segmentation_matched_meetings.csv) | 423 × 14 | 일치 |
| [S3_real_segmentation_official_duration_routes.csv](../20261203T233924KST/source_data/S3_real_segmentation_official_duration_routes.csv) | 4 × 21 | 일치 |

### S4

**Source.** E10 blind_features, failure_probabilities, fixed risk/calibration bins.

616 B utterances. Risk = errors among lowest-risk retained targets. Calibration bins compare mean forecast with actual frequency.

Features and model confidence have different semantics. Text proxies do not provide Astra token likelihood.

[Original PDF](../20261203T233924KST/supplementary/S4_risk_and_calibration.pdf) · [Original script](../20261203T233924KST/code/plot_S4.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [S4_risk_and_calibration_calibration.csv](../20261203T233924KST/source_data/S4_risk_and_calibration_calibration.csv) | 33 × 6 | 일치 |
| [S4_risk_and_calibration_risk_coverage.csv](../20261203T233924KST/source_data/S4_risk_and_calibration_risk_coverage.csv) | 24 × 5 | 일치 |

### S5

**Source.** E06 per-target interventions, intervention_summary.

A 902 controlled segments with Gaussian noise at 5 SNRs and equal-power speech at 4 overlap fractions. Each applied to the same original target, intervals resample meetings.

The original source remains the target during synthetic overlap. This score cannot award or require a second active speaker.

[Original PDF](../20261203T233924KST/supplementary/S5_noise_and_overlap.pdf) · [Original script](../20261203T233924KST/code/plot_S5.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [S5_noise_and_overlap_interventions.csv](../20261203T233924KST/source_data/S5_noise_and_overlap_interventions.csv) | 20 × 16 | 일치 |

### S6

**Source.** E14 endpoint raw timing, endpoint_metrics, replay_checks and equal_budget_fixed_mixtures.

B 616 across 34 meetings, 3 balanced warm iterations. Mean per-target median waveform-to-decision latency, actual requested channels and fixed-ID SAE.

Uses known endpoints. New 3,324-segment real-detector census and repeated timing sample are separate. Detector runtime, hardware energy and service queuing are outside both.

[Original PDF](../20261203T233924KST/supplementary/S6_measured_routing_cost.pdf) · [Original script](../20261203T233924KST/code/plot_S6.py) · 0 changed pixels at 120 dpi.

| 정확한 원천 파일 | 행 × 열 | 다시 계산한 값 |
|---|---:|---|
| [S6_measured_routing_cost_endpoint_metrics.csv](../20261203T233924KST/source_data/S6_measured_routing_cost_endpoint_metrics.csv) | 5 × 29 | 일치 |
| [S6_measured_routing_cost_equal_budget_fixed_mixtures.csv](../20261203T233924KST/source_data/S6_measured_routing_cost_equal_budget_fixed_mixtures.csv) | 4 × 16 | 일치 |
| [S6_measured_routing_cost_replay_checks.csv](../20261203T233924KST/source_data/S6_measured_routing_cost_replay_checks.csv) | 4 × 4 | 일치 |

## 관련 저장소와 검증 범위

재현에 실제 사용한 로컬 자산은 이 저장소의 독립 L/S/V 코드, `common/{data_adapters,evaluation,statistics,visualization}`, E00–E14의 실행 기록, `../baseline/.artifacts`의 DiariZen·MIRD·LibriSpeech, `../../ami-test-data`, `../../ICSI` 및 원 UMA 재생 기록이다. WOLF·LOCATA·UMA 하드웨어의 입력·좌표·동기화·신원 정보 가용성은 E08/E13 인벤토리와 대조했다. ICSI는 음성 분석에만 포함했고 AMI 445개 중 전 채널 경로가 있는 것은 2회의 55개다. 실제 독립 인물 이동 16채널 일반화는 미검증이다. 위 경로와 무관한 저장소 내 다른 프로젝트는 이 감사의 대상 밖이다.

[상세 데이터·경계 규약](../../../reports/overnight/20261203T233924KST/DATASET_AND_PROTOCOL.md) · [기존 코드와 환경](../../../runs/20261203T233924KST/environment)
