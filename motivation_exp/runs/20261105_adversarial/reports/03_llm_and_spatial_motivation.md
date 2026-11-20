# Acoustic / LLM / spatial motivation experiments

**현재 screen에서 LLM이 작은 acoustic predictor보다 낫다는 근거가 없다.** 일반적인 LLM 전체의 무효성까지 입증한 것은 아니다.

## EXP-06/07 — 후보 진단 및 문맥 대조

4회의 8분을 고정 2초 tile 240개로 나누었다. Strong baseline에서 empty-matched reference의 midpoint가 들어간 tile은 34개(43개 utterance가 일부 tile에 함께 존재); activity coverage <50% target tile은 5개다. 이는 **matched-empty 진단 ranking**이며, raw acoustic speech 존재 label이나 새 speaker discovery benchmark가 아니다.

Acoustic inputs: baseline activity fraction, 4-channel Silero VAD union, unexplained union fraction, channel disagreement, log mean power. Residual은 waveform source subtraction residual이 아니라 **활동 union 차이**다. 따라서 결과를 16채널 phase/DOA spatial evidence의 검증으로 확대할 수 없다. LLM 입력은 예측 transcript/turn/time과 선택적 acoustic summaries뿐이고 GT text/timing/identity label은 입력하지 않았다. 문맥은 15초 이전부터 해당 tile에 겹치는 predicted segment까지다. 전체 segment가 tile 이후까지 이어질 수 있어 offline analysis이며 online latency 주장이 아니다.

Acoustic learned predictor는 StandardScaler + balanced logistic regression C=1, leave-one-meeting-out 4fold. LLM은 로컬 next-token YES/NO conditional likelihood로 re-listen priority를 점수화한다. 이 점수는 calibrated probability가 아니며 transcript를 생성하지 않는다. 실행 모델별 prompt, token, time은 `results/llm*`에 보존한다. Qwen2.5-3B-Instruct는 로컬에서 이미 보유한 공개 checkpoint로 실행했으며 최신 최강 LLM의 대리물이 아니다. 추가 Qwen3 결과는 실행 완료된 경우에만 표에 들어간다.

| method | retrospective_recall_at_fp_budget | auc |
|---|---|---|
| acoustic_residual | 0.02941 | 0.60972 |
| vad_union | 0.0 | 0.62657 |
| channel_disagreement | 0.0 | 0.41376 |
| simple_fusion | 0.0 | 0.3992 |
| llm_context_only | 0.08824 | 0.57753 |
| llm_acoustic_context | 0.17647 | 0.65148 |
| llm_shuffled_context | 0.23529 | 0.69596 |
| llm_wrong_context | 0.14706 | 0.58195 |
| llm_hallucinated_context | 0.02941 | 0.47287 |
| llm_qwen25_3b_context_only | 0.05882 | 0.63057 |
| llm_qwen25_3b_acoustic_context | 0.20588 | 0.65591 |
| llm_qwen25_3b_shuffled_context | 0.17647 | 0.62928 |
| llm_qwen25_3b_wrong_context | 0.08824 | 0.48215 |
| llm_qwen25_3b_hallucinated_context | 0.02941 | 0.40577 |
| acoustic_learned_LOMO | 0.26471 | 0.73301 |

공정한 동일 false-alarm cap 비교는 **retrospective ROC operating point**다. Test label을 threshold 선택에 사용한 이 숫자를 deployable operating performance로 보고하지 않는다. 학습 회의에서만 threshold를 정한 방법의 실제 held-out false-alarm/recall은 [candidate_calibrated_thresholds.csv](../results/candidate_calibrated_thresholds.csv)에 별도로 있다. Learned predictor의 deployed threshold에는 nested calibration이 추가로 필요해 해당 주장을 하지 않았다.

Negative controls: 같은 문맥의 utterance text shuffle, 다른 회의 문맥, 가짜 acknowledgement 삽입을 실제 실행했다. Natural silence와 short-utterance가 포함되어 있지만 human-labelled “semantically plausible silence” 또는 새 hallucinated audio corpus를 구축한 것은 아니다. 모델의 정답률과 semantics gap만으로 음성 존재를 판단할 수 없다. False discoveries는 이 screen에서는 false positive **tile**이며 false speaker births가 아니다. Incremental recovered utterances는 ranking만으로 측정되지 않는다.

추론 비용 원자료: [candidate_inference_cost.json](../results/candidate_inference_cost.json). 모든 4-channel VAD 비용은 약 9.024초. LLM branch는 acoustic feature 비용과 자신의 inference 비용을 모두 내야 한다. Tokenization과 GPU synchronization을 포함했다. 문자열·chat-template 생성 시간은 별도 계측하지 않아 이 LLM timing은 전체 end-to-end 비용의 하한이며, one-time load는 metadata에 별도 기록했다. 무료 로컬 inference만 사용했다.

![Candidate recall](../plots/candidate_recall_comparison.png)
![False discovery vs recall](../plots/candidate_false_discovery_recall.png)

## EXP-02/08 — nominal 공간 모델 screen

Level A: 제조사 nominal 4×4 42 mm microphones, z=0, source radius 30 cm, 두 source의 각도차 36/72/108/144/180°. 동일 5 source pairs를 모든 각도에 사용했다(25 mixtures). Headset excerpt는 완전 무잡음 clean speech가 아니며 residual leakage 가능성을 보존했다. 동일 RMS source, exact 1/r spherical propagation, fractional delay, 낮은 additive Gaussian noise, **반사·잔향 없음**. 입력과 평가 reference는 target microphone-0 image다.

Single channel, far-DAS16, near-DAS16, near-DAS4 corners, target와 interferer 모두 정답 steering을 쓰는 oracle LCMV16을 실제 실행했다. 마지막 방법을 deployable MVDR나 learned separation으로 부르지 않는다. Target-reference WER에서 interferer의 단어는 오류다; speaker-attributed full-conversation WER가 아니다. 이 실험에서 near-field 알고리즘의 실제 UMA 우위를 확정할 수 없다.

![Nominal separation](../plots/nominal_angular_separation.png)
![Nominal ASR](../plots/nominal_angle_vs_asr.png)

EXP-08의 실제 회의 채널 제어는 다음 보고서의 raw energy1 / GSS energy2 / static GSS4 action bank다. UMA static16 vs dynamicK의 강한 physical speech baseline 결과와는 구별한다. 새 speaker가 알려지지 않은 상태의 extraction은 이 bank에서 실행하지 않았다.

Novelty implication: 소규모 predictor를 넘는 LLM 고유 이득은 미확인이다. 공간 필터링 자체의 이득과 동적 제어가 정적 강한 baseline을 이기는지는 별개의 가설이다. 실제 각도 mapping이 없는 상태에서 DOA error 그래프를 만들지 않았다.

## 두 로컬 LLM을 실행한 뒤의 판단

Qwen3-4B와 Qwen2.5-3B-Instruct 각각 240 tiles ×5 context conditions를 완료했다. 1 false tile/min의 retrospective recall은 acoustic learned predictor 9/34, Qwen3 acoustic+context 6/34, Qwen2.5 acoustic+context 7/34였다. Qwen3 shuffled text는 8/34로 올바른 문맥보다 높았다. 이 screen에서 대화 의미 추론의 고유 이득을 지지하지 않는다. 다만 4회의/34 positive tile, 고정 prompt, 작은 두 text LLM이므로 대형 ALM/다른 문맥 정책까지 일반적으로 기각할 근거는 없다. 현재 시스템의 **LLM 필수성 및 핵심 기여 주장**을 채택하지 않는다.

Acoustic+LLM branch별 local scoring time: {'llm_acoustic_context': 13.944, 'llm_qwen25_3b_acoustic_context': 10.845}. 이 시간에 acoustic feature/VAD 비용을 더해야 한다. 가벼운 predictor의 prediction time은 {'empty_matched_target': 0.0005645429992000572, 'timing_miss_target': 0.0005230650058365427}초이며 학습 시간 및 baseline transcription 비용은 별도로 구별했다. 실제 fixed-budget recovery gain은 이 ranking만으로 주장하지 않는다.

![LLM marginal score versus cost](../plots/llm_incremental_vs_cost.png)

## Measured-response bank의 부정 결과

단독 probe의 첫 두 steady markers로 10개 spatial response eigenvectors를 만들고, regularized inverse bank(고정 regularization .01, 500–5800 Hz)를 구성했다. 실제 replay에 대해 **10개 위치를 모두 스캔**하여 active devices와 speaker mapping을 inference에 주지 않았다. 이는 static calibrated-position bank이며 DOA 직접 추정, dynamic selection, 새 알고리즘이 아니다.

Level B 3-source 조건에서 normalized bank의 cpWER는 2.12(212%)였다. 실제 active source보다 많은 location streams에 transcript가 생겨 insertion/crosstalk가 컸다. Normalization 이전의 all-empty 결과도 보존했다. GT speaker-device mapping으로 정답 위치만 선택한 oracle은 전체 18 reference 중 9개 성공했지만, 이는 deployable 발견 성능과 다르다. 실제 target image reference를 측정하지 않아 이 물리 데이터에 SI-SDR을 계산하지 않았다.

**공간 response가 다르다는 사실만으로 유용한 새 발화 발견이 성립하지 않는다.** Raw signal 지지, false-location rejection, speaker attribution이 필요하다. Known calibrated geometry 밖의 일반화는 아직 검증하지 않았다.

![Replay spatial methods](../plots/replay_spatial_comparison.png)
