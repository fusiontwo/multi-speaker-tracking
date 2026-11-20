# Strong baseline / failure characterization

**기존 약한 baseline의 누락 상당수는 더 강한 diarization으로 줄었다. 남은 실패는 곧바로 missing acoustic speech라고 부를 수 없다.**

## 데이터와 지표

Level C: ICSI Bns001, Bro007, Btr001, Bed016 각각 120–180초와 480–540초. 4회의, 8×60초, 총 480초, 완전히 포함된 reference utterance 245개. 회의 ID와 시작 시각을 ASR 결과 관찰 전에 고정했다. 기존 419개 발화 windows와 겹치지 않는다. 다만 speaker-independent 또는 room-independent가 아니며 모델 사전학습/diarization 학습 corpus와의 중복을 완전히 배제하지 못했다. 이후 controller cross-fit 분석에 사용했으므로 이 windows를 새 controller의 최종 held-out test로 다시 쓸 수 없다.

Reference utterance는 ICSI 전사 segment의 완전 포함 구간이다. Activity event는 화자 무관 시간 활동; speaker candidate는 예측 diarization ID; matched transcript는 scorer에서 activity Hungarian mapping과 word time ±0.1초에 따라 일대일 할당한 단어열이다. Activity coverage <50%를 segmentation miss 진단으로 사용한다. Empty matched transcript는 이 매칭에서 단어가 0개인 경우로, VAD miss나 capture failure와 동일하지 않다. Success는 normalized utterance WER ≤0.2. Recovered는 baseline 실패→성공; harmed는 baseline 성공→실패; net은 둘의 차이다. 새 화자 오탐은 별도 inventory metric이 필요하다.

cpWER는 speaker별 concatenation과 최소 permutation으로 계산하고 unmatched stream insertions도 포함한다. 경계에 걸친 reference의 전체 transcript를 짧은 crop의 정답으로 사용하는 오류를 피하려고 lexical UEM에서 경계 segment 및 이를 가로지르는 완전 발화를 재귀적으로 제외했다. 따라서 cpWER는 **203개 reference, 1,027 words**이고 utterance 진단의 245와 분모가 다르다. UEM은 평가기에만 제공했다. 공식 CHiME score라고 주장하지 않는다. DER/JER는 10 ms grid, collar 0, overlap 포함. 실제 SA-WER와 transcript-matching 진단을 혼동하지 않는다.

## EXP-04 — 고정 모델 비교

가설: 강한 overlap-aware system에서도 실패가 남는다. 고정: 동일 4개 table mic, GSS 20+1 iterations / 10 s context / WPE off, Whisper large-v3-turbo beam5, 동일 UEM. 변경: 기존 Silero–ECAPA 단일 label diarization vs 공개 DiariZen WavLM large s80 md-v2 powerset/VBx. DiariZen batch만 4로 줄였고 threshold를 evaluation data에 맞추지 않았다. 0.2초 미만 예측 segment는 두 pipeline 모두 제외했으므로 short-utterance 실패의 대안 설명이다.

| system | n | segmentation_miss | empty | success | cpwer | cpwer_words | lexical_reference_count | seconds | mean_der |
|---|---|---|---|---|---|---|---|---|---|
| legacy | 245 | 79 | 135 | 27 | 0.66602 | 1027 | 203 | 50.68233 | 0.58556 |
| strong | 245 | 5 | 43 | 78 | 0.38754 | 1027 | 203 | 88.36263 | 0.24866 |

빈 전사 감소의 meeting-cluster bootstrap 95% 구간(strong−legacy)은 [-0.6782608695652175, -0.21862348178137653]이다. 독립 cluster는 4개뿐이므로 확정적 일반화나 유의성 남용은 피한다. Speaker inventory 및 speaker-window WER 원자료는 `results/baselines/*`, [speaker_errors.csv](../results/speaker_errors.csv)에 있다. 작은 word count의 speaker WER는 100%를 넘을 수 있다.

이 baseline은 최신 공개 overlap-aware 구성의 실제 실행이며, 모든 CHiME-8/TS-SEP/PATSE 최고 시스템의 재현이나 2026 SOTA 인증은 아니다. ICSI 입력은 4채널이며 UMA의 16채널 실험과 구별한다. DiCoW의 별도 공통 구간 평가 결과는 아래 추가 절에 기록한다.

## EXP-05 — 오류 근거와 Oracle 분해

| intervention | success_with_keep |
|---|---|
| baseline | 78 |
| gt_timing_fixed_ch0 | 99 |
| gt_timing_channel_oracle | 115 |
| gt_timing_pred_activity_identity_oracle | 101 |
| gt_timing_gt_activity | 100 |
| finite_action_oracle | 117 |

모든 행은 원래 결과를 유지하는 keep을 포함한다. 고정 ch0 + GT timing도 실제 timing은 oracle이다. Predicted activity GSS 행은 scorer-matched speaker identity까지 사용하므로 pure timing ablation이 아니다. GT activity GSS와 channel oracle은 서로 다른 비중첩 intervention이며 차이를 인과적 additive 효과로 더하면 안 된다. Finite action oracle의 117−78=39개 추가 성공은 최대 이 bank의 진단 headroom이다. 실제 후보 discovery/정책 성능이 아니다.

실패 근거 분류: {'nonempty_recognition_or_attribution_error_ambiguous': 123, 'recognized_at_WER_le_0.2': 78, 'empty_with_detected_activity_ambiguous_inventory_attribution_separation_ASR': 41, 'segmentation_activity_miss_observed_other_causes_possible': 3}. 분류는 success를 먼저 판정하므로 activity miss 5개 중 일부가 recognition success일 수 있다. Physical capture failure는 이 데이터로 판정하지 않았다. 빈 전사의 speaker inventory miss, attribution, separation, ASR 원인이 분리되지 않으면 ambiguous로 남겼다. 단순 insertion count를 음향적 hallucination의 확정 판정으로 사용하지 않았다.

정답 발화별 모든 후보 transcript/cost는 `results/oracles/`, 발화별 실패·GT 개입은 [oracle_decomposition.csv](../results/oracle_decomposition.csv)에 저장했다. 정답은 scorer 및 명시적인 oracle intervention에만 사용했다. Deployable action bank는 예측 segment로 다시 실행했다.

![Baseline failure](../plots/strong_baseline_failure.png)
![Speaker errors](../plots/per_speaker_error.png)
![Oracle decomposition](../plots/oracle_decomposition.png)

Novelty implication: 기존 419개 발화의 큰 oracle gap으로 새 알고리즘을 정당화하는 주장은 채택하지 않는다. 남은 실패가 있어서 연구 필요성을 검토할 수 있으나, 해결되지 않은 새 문제인지 판단하려면 더 강한 target-conditioned baseline과 새 회의·화자·방의 평가가 필요하다.

## DiCoW: 유효한 공통 구간 cpWER 대조

공개 BUT-FIT/DiCoW_v3_3_large를 실제 실행했다. 첫 attention-based word alignment는 비단조 시각 및 segment 밖으로 몰린 token 시각을 보여 **utterance missing-rate 계산을 기각**했다. 원래 실패 출력과 로그는 `results/dicow`, `results/dicow_v2`, `logs/dicow*`에 보존했다. 임의로 단어 시각을 균등 배분하지 않았다.

대신 기존 lexical UEM의 완전한 내부 waveform 구간을 양쪽 모델에 동일하게 제공하고, 원래 고정 DiariZen 활동을 해당 구간에 clip하여 사용했다. Reference는 203 utterances / 1,027 words로 같고 per-reference timing은 decoder에 제공하지 않았다. GSS도 새 waveform에서 재실행했다. 원래 full 60 s 평가와 context가 다르므로 별도 표로 보고한다. DiCoW native text generation은 display timestamp 처리를 포함한 원 코드이며 attention alignment patch를 쓰지 않는다. Custom module import만 로컬 package 경로로 해결했다.

| method | cpwer | errors | n_words | seconds | references |
|---|---|---|---|---|---|
| lexical_gss | 0.38559 | 396 | 1027 | 67.84511 | 203 |
| lexical_dicow | 0.41772 | 429 | 1027 | 22.7759 | 203 |

DiCoW는 channel0 + greedy, GSS는 4ch + Whisper turbo beam5다. 강한 target-conditioned 대조에서 더 낮은 runtime과 더 높은 cpWER가 함께 나타났다. 공식 best recipe나 동일 compute 설정의 우열을 주장하지 않는다. 비용에는 동일 frozen diarization 시간이 포함되고 모델 load는 제외했다. [amended protocol](../experiments/lexical_eval_protocol.json).

## 실제 1/2/3-source pilot 실패

| variant | concurrent | reference_utterances | empty | success | cpwer | mean_predicted_inventory |
|---|---|---|---|---|---|---|
| measured_bank_normalized | 1 | 3 | 0 | 3 | 0.33333 | 1.66667 |
| measured_bank_normalized | 2 | 6 | 0 | 2 | 5.28571 | 5.33333 |
| measured_bank_normalized | 3 | 9 | 0 | 2 | 2.12 | 8.0 |
| strong16norm | 1 | 3 | 0 | 3 | 0.09524 | 1.0 |
| strong16norm | 2 | 6 | 0 | 3 | 0.40476 | 2.0 |
| strong16norm | 3 | 9 | 3 | 3 | 0.58667 | 2.0 |
| strong4norm | 1 | 3 | 0 | 3 | 0.04762 | 1.0 |
| strong4norm | 2 | 6 | 0 | 3 | 0.40476 | 2.0 |
| strong4norm | 3 | 9 | 3 | 3 | 0.61333 | 2.0 |

강한 16채널 baseline은 3-source 조건에서 평균 2개 inventory를 출력했고 9 reference 중 3개가 empty였다. 시간 activity miss는 0이므로 이 경우는 단순 temporal VAD miss로 분류할 수 없다. 짧고 강하게 겹치는 발화, 짧은 embedding context, playback coloration 등이 대안 설명이다. USB device↔angle이 미측정이므로 이를 36° pair의 실패라고 하지 않는다. 같은 세 화자의 반복을 독립 18명 표본으로 취급하지 않는다.

![Actual subset concurrency](../plots/concurrency_vs_empty.png)
