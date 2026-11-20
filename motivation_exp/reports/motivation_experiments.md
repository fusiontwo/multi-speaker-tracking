# Motivation experiments — 실제 실행된 exploratory screen

## 1. Research Questions

H1 화자별 실패 집중, H2 추가 처리로 복구 가능, H3 같은 예산의 선택적 처리 우위를 각각 검증한다. 높은 평균 정확도에서의 불균형은 이번 baseline의 평균 오류가 충분히 낮지 않아 입증하지 못했다. Level A/B/C 결과를 분리한다.

## 2. Experimental Setup

Level C: ICSI 4개 실제 회의, 8×120초, **419발화 / 2,966 reference words**, 구간당 3–9명. 원본 10명 회의 Buw001의 일부도 포함되지만 10명 모두가 해당 120초 안에서 발화하지는 않는다. 모든 구간 exploratory. 4회의 room은 동일 ICSI 환경이므로 4개의 독립 room으로 세지 않는다.

Level A: 10명의 annotation상 isolated headset 발화를 조합, 2/4/6/8/10명 × 2 seeds × 2 overlap parameters = 20 scenes, 3,000 signal-processing rows, prespecified 96 ASR evaluations. 자연 문맥은 보존되지 않는다. seed 29와 image-source reflections가 결합되어 room 효과를 분리할 수 없다.

Level B: 매우 가까운 원형 배치, 16ch 실제 캡처. 동일-WAV individual/concurrent 대조 및 10-source sequential replay 두 mapping. 상시 10-stream replay는 validity 실패. synthetic isolated replay를 자연 10명 회의로 주장하지 않는다.

평가 규칙·Oracle 경계·matching·bootstrap은 [metric_protocol](metric_protocol.md), 소스 실행 방법은 [README](../README.md). 관찰되지 않은 STOI/PESQ, 온라인 end-to-end latency, 실제 ADC clock gain 등을 채워 넣지 않았다.

## 3. Baselines

실행: raw table mic + Silero/ECAPA spectral diarization + Whisper; 4-table-mic cACGMM GSS(20+1 iterations, ±10s context) + 같은 ASR; WPE+GSS를 사용한 2×2 oracle intervention; mic K=1/2/4/8/12/16 fixed/random/energy/oracle-SNR subset + oracle-geometry delay-and-sum; 동일 모델 local re-decoding; predicted candidates에서 max-energy raw-channel fallback; conditional budget Oracle.

초기 AHC pilot은 과도한 speaker fragmentation을 보여 정식 결과에서 제외하고 `results/pilot_ahc/`에 보존했다. 이후 SpeechBrain 공식 spectral clustering을 고정 설정으로 사용했다. 이 선택도 exploratory이므로 test 성능으로 주장하지 않는다. 표준 구성요소를 실행했지만 전체 2026 SOTA DASR의 재현은 아니다.

Scene-macro cpWER raw **61.03%**, GSS **57.32%**. Paired 차이 **-3.72%**, scene bootstrap 95% CI [-8.41%, +0.87%]. CI가 0을 포함하므로 이 작은 표본에서 GSS의 평균 우위를 확정하지 않는다. cpWER는 unmatched hypothesis streams의 insertions까지 포함한다.

## 4. Failure Characterization

VAD miss **74/419**, matching 후 empty transcript **158/419**. 두 개는 다른 사건이다. Speaker attribution·separation·ASR 원인을 관찰만으로 강제 분리하지 않고 ambiguous category를 남겼다. DER/JER/estimated-speaker count는 `results/scenes.csv`, speaker별 word 수·WER는 `results/speakers.csv`에 있다.

| duration | utterances | vad_recall | empty_transcript |
|---|---|---|---|
| (0.0, 0.5] | 73 | 0.6164 | 0.7671 |
| (0.5, 1.0] | 83 | 0.8795 | 0.4940 |
| (1.0, 2.0] | 106 | 0.8679 | 0.3208 |
| (2.0, 5.0] | 130 | 0.8769 | 0.2000 |
| (5.0, 100.0] | 27 | 0.7778 | 0.0370 |

짧은 발화는 이 표본에서 누락이 많지만 발화량·overlap·위치·speaker가 통제된 causal 효과는 아니다. `plots/01_speaker_count_missed.png`는 자연 데이터의 관찰 strata이며 controlled speaker-count scaling이 아니다. [화자 분포](../plots/02_speaker_wer.png), [overlap](../plots/03_overlap_missed.png), [오류 taxonomy](../plots/07_failure_types.png), [평균/최악](../plots/11_average_worst.png).

## 5. Dynamic Microphone Processing Analysis

Level A scalar digital gain×2의 SI-SDR 변화 최대 1.05e-09 dB: 수치 정밀도 수준. 독립적인 spatial recovery 수단으로 scalar gain을 주장할 근거가 없다. 96개 ASR subset은 K별 16개 발화로 작고 nested samples다. `results/synthetic.csv`에서 K=1 평균 WER 0.410714, K≥2는 0.285714로 동일했다. 이 결과만으로 모든 환경의 channel selection이 불필요하다고 결론내리지 않는다.

Signal quality는 K·subset에 따라 변하지만 ASR 이득과 동일하지 않다. Selection runtime과 DS runtime을 따로 기록했다. 실제 GCC-aligned sequential replay 결과는 `results/physical_actions.csv`에 있는 경우에만 보고한다. Spatial identifiability는 동일 위치/작은 각도에서의 oracle-geometry DS sanity check로 `results/spatial_limits.csv`에 저장했다. 실제 UMA 보드 좌표·room을 검증한 한계 실험은 아니다.

**이 결론의 반례도 보존했다.** 실제 ICSI의 분산된 4개 table microphones에서는 같은 oracle interval 기준 fixed ch0/1/2/3 성공수가 179/178/168/187이고, 발화별 oracle channel 선택은 229/419이다. 즉 평가 데이터에서 사후 선택한 best fixed channel 대비도 42발화 headroom이 있다. Compact UMA simulation의 작은 K headroom을 분산 microphone 환경까지 일반화해서는 안 된다. Oracle channel의 4회 ASR 탐색 비용은 무료가 아니다. `channel_oracle_summary.json`, `channel_confidence_rerank.csv`를 함께 본다.

Level B sequential replay는 20 source-device pairs, 420 실제 ASR actions를 측정했다. 단순 GCC-DS의 microphone count가 커질수록 ASR가 단조 개선되지 않았다. `physical_actions.csv`의 best channel은 test-set 사후 선택이며 deployable selector가 아니다. 이 조건은 overlap가 없어 multi-speaker spatial separation의 충분한 반증도 아니다.

**Source-only 대조:** 10개 재생 원본을 직접 ASR에 넣은 평균 WER는 23.72%, 성공 6/10이다. Synthetic ASR subset의 두 원본 평균 WER는 28.57%로 K≥2 결과와 같다. 따라서 flat-K 결과는 추가 microphone 이득을 식별하기에 충분히 어려운 acoustic screen이 아니었을 가능성이 크다. Source-only 결과는 측정된 비교점이며 이론적 성능 상한이 아니다. 실제 물리 데이터의 best fixed mic가 source-only보다 낮은 WER를 보이는 경우도 있다. 이 negative control은 “channel selection 불필요” 결론의 강도를 낮춘다.

## 6. Oracle Recovery Analysis

성공은 reference WER≤20%. O1은 실패한 정확한 구간만 알고 ch0 재인식, O2는 모든 정답 화자 활동으로 GSS, O3는 baseline을 포함한 유한 action 집합에서 정답 WER 최소 선택이다. O1/O2는 원래 성공한 발화를 유지한다. 개선 gap은 action family 차이도 포함하므로 순수 causal contribution으로 해석하지 않는다.

| condition | success | total |
|---|---|---|
| baseline_success | 99 | 419 |
| o1_success | 199 | 419 |
| o2_success | 210 | 419 |
| o3_success | 241 | 419 |

기존 실패 **320개** 중 O1/O2/O3 복구는 **100 / 111 / 142개**. O3는 empty transcript 158개 중 **67개**를 성공으로 바꾼다. 실패 기준 recovery CI는 `results/summary.json`에 별도 저장했다.

조건을 더 맞춘 비교: oracle interval ch0 ASR 성공 **179/419**, oracle speaker GSS 성공 **196/419**. GSS가 성공으로 바꾼 36개와 실패로 바꾼 19개를 모두 보존했다. 단순 평균 +17개만 보여 주면 손상을 숨긴다.

동일한 WPE+GSS+ASR backend의 2×2 실험 결과(완료 파일 기준):

| cell | cpwer | der |
|---|---|---|
| oracle_both | 0.2573 | 0.0003 |
| oracle_speaker | 0.3980 | 0.2622 |
| oracle_vad | 0.4612 | 0.2178 |
| pred_pred | 0.5773 | 0.4501 |

`oracle_vad`는 union 활동만 제공하고 speaker 추정은 유지한다. `oracle_speaker`는 정답 speaker intervals를 predicted VAD와 교차시킨다. `oracle_both`는 둘 다 제공한다. VAD oracle의 효과가 scene마다 달라 segmentation이 embedding clustering을 바꾸는 상호작용을 고려해야 한다. [Oracle plot](../plots/09_oracle_recovery.png), [factorial](../plots/15_oracle_factorial.png).

8 scenes의 paired reduction bootstrap은 `factorial_paired_ci.csv`에 있다. Speaker 정보를 고치는 개입의 평균 cpWER 감소는 약 17.93 percentage points, scene-bootstrap 95% CI 약 [10.18, 25.62] pp였다. VAD만 고치는 평균 감소의 CI는 0을 포함한다. 이는 현재 baseline의 speaker 정보 개선을 우선 검증할 근거지만, 최신 overlap-aware 모델에도 동일하다는 증거는 아니다.

## 7. Budget-Aware Processing Analysis

전체 action table 구축에 추가로 측정한 inference는 **316.41초**이다. 이것을 실제 정책이 무료로 얻는 정보로 간주하지 않는다. O4는 발화당 가장 저렴한 성공 action을 선택하고 비용순 정렬하는 binary-recovery 최적해이며, 무제한 O3와 다른 조건이다.

`results/budget.csv`: oracle candidates/GT speaker GSS 조건에서 uniform-order, random, confidence, oracle-overlap, out-of-fold failure/recoverability predictors, budget Oracle를 비교. 선택한 policy를 실제 deployed discovery라고 주장하지 않는다. [조건부 budget plot](../plots/10_compute_recovery.png).

`results/deployable_budget.csv`: **GT 없는 predicted segments**만 대상으로 confidence/energy/random/chronological 순서로 raw fallback을 실행한다. 실제 측정한 action time trace로 deadline까지 완료된 작업만 반영하고 미완료 비용도 기록한다. 학습된 action controller가 아니라 한 가지 fallback에 대한 negative control이다. 다음 표의 recovered/harmed는 scene당 평균이며 random은 30 seeds다.

| ratio | policy | cpwer | recovered | harmed |
|---|---|---|---|---|
| 1.0000 | chronological | 0.5732 | 0.0000 | 0.0000 |
| 1.0000 | low_confidence | 0.5732 | 0.0000 | 0.0000 |
| 1.0000 | low_energy | 0.5732 | 0.0000 | 0.0000 |
| 1.0000 | random | 0.5732 | 0.0000 | 0.0000 |
| 1.1000 | chronological | 0.5712 | 1.3750 | 0.8750 |
| 1.1000 | low_confidence | 0.5700 | 0.8750 | 0.6250 |
| 1.1000 | low_energy | 0.5814 | 1.1250 | 1.2500 |
| 1.1000 | random | 0.5763 | 0.7208 | 0.6833 |
| 1.2500 | chronological | 0.5812 | 1.8750 | 1.6250 |
| 1.2500 | low_confidence | 0.5824 | 1.8750 | 1.6250 |
| 1.2500 | low_energy | 0.5815 | 1.8750 | 1.6250 |
| 1.2500 | random | 0.5823 | 1.8083 | 1.6000 |
| 1.5000 | chronological | 0.5821 | 1.8750 | 1.6250 |
| 1.5000 | low_confidence | 0.5821 | 1.8750 | 1.6250 |
| 1.5000 | low_energy | 0.5821 | 1.8750 | 1.6250 |
| 1.5000 | random | 0.5821 | 1.8750 | 1.6250 |

모든 candidate에 fallback하면 전체 **15개 복구 / 13개 손상**이다. 저예산에서 confidence가 항상 chronological/random을 이긴다는 증거는 없다. 따라서 H3 일반 가설을 지지한다고 할 수 없다.

Feature logistic model, leave-one-meeting-out, hyperparameter search 없음: failure-risk AUC 0.676, recoverability AUC 0.724, harm AUC 0.411. Confidence만 사용한 risk/recoverability AUC는 0.692/0.579. 회의 간 같은 화자가 재등장할 수 있고 oracle 후보라는 한계가 있다. 좋은 failure ranking을 좋은 benefit ranking으로 간주할 수 없다.

## 8. Negative Results

1. 10개 USB 출력이 보인다는 사실만으로 10개 독립 음원이 실제 재생되지 않았다. 동일 WAV 대조를 통과하기 전 관련 speech 누락 결과는 폐기해야 한다.
2. GSS는 19개 성공 발화를 손상시켰다. 전체 raw fallback도 복구와 손상이 대부분 상쇄됐다.
3. 이 표본에서 K≥2의 제한된 synthetic ASR 점수는 동일했다. 복잡한 dynamic selection 학습을 시작할 근거가 부족하다.
4. 작은 feature model의 harm AUC는 0.5 미만이다. 손상 방지 가능성을 입증하지 못했다.
5. full-system 평균 cpWER가 높고 strong overlap-aware diarizer를 실행하지 않아 “평균은 이미 좋지만 minority만 심각하다”는 H1의 강한 형태를 입증하지 못했다.

6. 매우 짧게 잘라 재인식한 일부 입력에서 숫자 반복 등 비현실적으로 긴 transcript가 생성됐다. 이 현상은 채널 차이의 평균 WER를 크게 왜곡할 수 있다. 원본 출력과 bounded-decoding 후속 대조를 `decoder_control.json`에 보존하고, success rate와 원래 WER를 모두 남긴다. Acoustic recovery 효과와 decoder instability를 구별해야 한다.

156개 ≤1초 발화에 동일 ch0 입력과 bounded decoding(no-repeat 3-gram, max 32 tokens)만 적용한 추가 대조에서는 성공수가 57→58, 손상 0이었다. 최고 WER는 111→9로 줄어 극단값은 크게 완화됐지만 binary recovery headroom 대부분을 설명하지 못했다. 이 설정은 오류를 보고 추가한 탐색 대조이며 final-test 성능이 아니다.

## 9. Key Observations

Oracle timing/speaker 정보를 주면 분명한 empirical headroom이 있으나, 현재 deployable candidate set에서의 단순 fallback은 매우 제한적이다. 이 둘을 섞으면 recovery controller의 가치를 과장하게 된다. Short turns, missing candidates, attribution, enhancement harm을 분리하는 다음 실험이 channel policy 학습보다 우선이다.

## 10. Research Opportunities

세 후보의 prior work·algorithmic requirement·risk는 [novelty_discovery](novelty_discovery.md)에 정리한다. 기존 기술 조합이나 장비 calibration 자체를 새 알고리즘으로 포장하지 않는다.

## 11. Limitations and Threats to Validity

4 meetings, 8 windows, 독립 화자·room 반복 부족. Current clips는 model/config debugging에 사용하여 final test로 재사용 불가. Approximate English normalization, 경계 발화 제외, reference speaker matching, 단어 timestamp 오차. GSS no-WPE baseline과 WPE factorial은 별도 비교. 녹음·CPU 작업과 GPU 실행이 함께 있었으며 단회 latency는 wall-clock jitter가 있다. 일부 초기 kernel compilation/모델 cache 비용이 첫 action에 포함될 수 있다. Resource monitor는 GPU utilization/VRAM sampling이지 GPU kernel-time 계측이 아니다. SI-SDR는 simulated microphone-domain reference에만 사용했다. 현실 synthetic/replay는 원래 문맥을 잃는다.

## 12. Recommended Next Research Direction

**최종 연구 방향 확정은 보류한다.** 현재 가장 먼저 검증할 문제는 “시스템이 후보로 생성하지 못한 짧은/누락 화자 발화를 찾아, 복구 이득과 손상을 함께 예측할 수 있는가”이다. TS-SEP 또는 강한 overlap-aware diarization+GSS baseline을 새 held-out meetings에 고정 적용하고, 후보 discovery만 교체한 paired 실험으로 원래 headroom이 남는지 확인한다. 이 결과에 따라 Open-Speaker Discovery(C)와 Failure-Aware Reprocessing(B)를 선택한다. 독립적인 dynamic microphone selection(A)을 우선 과제로 확정할 근거는 없다.
