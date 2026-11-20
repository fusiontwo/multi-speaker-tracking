# Joint spatial–neural control — executed screening result

**이 action bank와 학습 정책에서는 joint controller의 우월성을 입증하지 못했다.** 이를 새로운 co-optimization algorithm의 성공으로 보고하지 않는다.

## EXP-08/09/10 — 실제 실행 조건

Level C ICSI 4회의/8분, strong baseline이 출력한 204개 predicted segments. GT 시간으로 crop하지 않았다. Spatial axis: highest-energy raw channel 1개, highest-energy 2개를 고르는 GSS, static all4 GSS. Neural axis: 같은 Whisper large-v3-turbo beam1 또는 beam5. 이는 좁은 decoding-control screen이며 큰/작은 서로 다른 ASR, TSE, re-segmentation, 16채널의 전체 action space가 아니다. Energy selection은 target-specific SNR이 아니므로 interferer를 고를 수 있다.

All4+beam5는 기존 baseline과 동일해 keep이 0 추가 비용으로 우선한다. 나머지 5개 action은 실제 재실행하고 waveform/ASR 비용을 기록했다. 예측 feature는 segment duration, ASR logprob/no-speech, word density, predicted overlap, energy statistics뿐이다. 각 action이 전체 scene transcript를 바꿨을 때의 marginal recovery/harm은 **평가기에서만** 계산하여 training labels로 썼다.

Policy: StandardScaler + Ridge(alpha=10), leave-one-meeting-out 4fold. 목적 label은 recovered−2×harmed. B1은 spatial만, B2는 beam만, B3는 개별 spatial effect와 AI effect의 합, B4는 spatial–AI pair별 value 직접 추정이다. 같은 features와 folds를 사용했다. B3_independent는 개별 효과의 합을 예산 scheduler에서 비교하는 factorized baseline이다. 더 엄격한 B3_separate_choice도 실행했다: spatial axis와 AI axis 각각에서 먼저 최대 이득 행동을 독립 선택한 뒤 결합하며, scheduler는 그 조합을 바꾸지 않는다. B4는 interaction을 표현할 수 있지만 model capacity 차이가 남는다. 이 단순 회귀를 새 알고리즘이라 주장하지 않는다.

## +100% 추가 baseline runtime cap 결과

| policy | recovered | harmed | net | cpwer | cost_seconds | budget_valid |
|---|---|---|---|---|---|---|
| B0_keep | 0 | 0 | 0 | 0.38754 | 0.0 | True |
| B1_array_only | 0 | 2 | -2 | 0.39533 | 7.25476 | True |
| B2_AI_only | 0 | 0 | 0 | 0.37877 | 18.4792 | True |
| B3_independent | 0 | 2 | -2 | 0.39727 | 18.99391 | True |
| B4_joint | 1 | 3 | -2 | 0.38754 | 21.51353 | True |
| Random | 7 | 14 | -7 | 0.4333 | 20.76847 | True |
| Confidence | 6 | 16 | -10 | 0.4333 | 16.38763 | True |
| B5_oracle_marginal | 11 | 0 | 11 | 0.37098 | 1.99217 | True |
| B4_confidence_accept | 1 | 2 | -1 | 0.38754 | 21.51359 | True |
| B3_separate_choice | 0 | 2 | -2 | 0.38851 | 22.62711 | True |

전체 0/+10/+25/+50/+100%는 [control_comparison.csv](../results/control_comparison.csv), 선택 행동과 추정/실제 비용은 [control_traces.json](../results/control_traces.json)에 있다. 비교는 동일 upper budget cap이며 양의 predicted value가 없으면 남은 예산을 쓰지 않는다. 따라서 실제 spent가 같다는 뜻은 아니다. B5는 GT로 local marginal utility를 알고 고르는 **heuristic oracle**이며 action 상호작용을 고려한 exact budgeted optimum/upper bound가 아니다. 앞 보고서의 GT-timed 117 oracle과 분모 및 정보 조건이 다르다.

정책은 test action의 future runtime으로 rank하지 않고 train meetings의 보수적 cost profile을 사용한다. 선택 후 실제 action runtime을 합산하여 meeting별 cap 위반을 검증했다. 위반 row는 `budget_valid=false`로 표시하고 fixed-budget 비교에서 제외한다. 전체 action bank 생성 비용은 oracle label 구축의 offline 비용이며 deployment overhead로 숨겨 넣거나 0으로 간주하지 않는다. 배포 trace에는 feature/policy time과 선택한 spatial/ASR runtime을 포함한다. 이 정책에는 LLM이 없으므로 LLM 비용은 0이며, 별도 LLM 실험이 무료라는 뜻은 아니다. B4_confidence_accept에는 추가 confidence 비교 비용을 포함한다.

이것은 **실제로 측정한 action runtime의 trace replay**다. Live scheduler wall-clock, enqueue/network delay, online p95/p99, CUDA allocator peak 통합 측정은 아니다. CSV의 p95/p99는 selected action runtime 분포다. CPU/GPU 주요 inference는 순차 실행했지만 clock state/caching 변동이 남는다. CUDA kernel FLOPs와 GPU energy를 동일 비용 단위로 검증한 것은 아니다.

## EXP-11/12/13의 해석

Joint policy와 random/confidence의 harmed utterances가 실제로 발생했다. 현 단계에서는 acceptance와 abstention이 우선 연구 대상이다. B4_confidence_accept는 같은 ASR의 logprob이 낮아지지 않고 no-speech probability가 높아지지 않을 때만 교체한다. 추가 비용을 이미 사용한 뒤 기각하므로 비용을 회수하지 않는다. +100%에서 1건 복구/2건 손상으로 순이득은 −1이었다. 이는 같은 모델의 confidence 대조이며 독립 음향 검증이 아니다. 독립 acoustic verifier, READ와의 직접 비교, LLM verifier, false-speaker rejection은 아직 실행되지 않았다. 기존 speaker ID만 처리하므로 이 bank의 new-speaker additions=0은 구조상 결과이며 unknown-speaker 안전성을 검증하지 않는다.

Budget sweep은 수행했으나 작은 bank/4회 cross-fit으로 의미 있는 개선을 입증하지 못했다. Worst-speaker WER는 CSV에 진단값으로 저장했지만 worst-speaker allocation policy나 rare/late-speaker controlled experiments는 실행하지 않았다. 평균과 최악 성능 중 어느 것을 우선할지 새 모델 학습을 하기 전에 유효한 recovery utility가 필요하다.

![Budget versus recovery](../plots/budget_vs_recovery.png)
![Recovery versus damage](../plots/recovery_vs_damage.png)

Alternative explanations: 4회의 학습 표본 부족, confidence calibration 실패, source/segment 간 utility 상호작용, coarse five-action bank, beam search가 지배적 AI 차이를 만들지 못함, energy selection의 interferer bias. 이 결과로 모든 joint control을 불가능하다고 결론내릴 수 없지만 **현재 구현의 novelty/성능 개선 주장은 기각**한다.

## Utility prediction 진단과 비교 범위

Out-of-fold 1,020 candidate-action pairs 중 benefit-positive 20개, harm-positive 70개였다. 실제 benefit 예측 AUROC는 0.522, negative utility를 통한 harm AUROC는 0.599였다. Action들이 같은 segment를 공유하므로 1,020개 독립 표본으로 유의성을 계산하지 않는다. Benefit/harm을 따로 calibration한 모델도, uncertainty-aware causal estimator도 아니다. [utility_predictions.csv](../results/utility_predictions.csv)

![Independent and joint control](../plots/independent_vs_joint.png)
![Average and worst speaker-window error](../plots/average_vs_worst.png)
![Oracle information ladder](../plots/oracle_vs_deployable.png)

Worst-speaker 그래프는 진단이며 별도 fairness controller의 성능이 아니다. Known geometry vs unknown geometry의 동일 정책 일반화 실험은 없어 그 그래프를 만들지 않았다.
