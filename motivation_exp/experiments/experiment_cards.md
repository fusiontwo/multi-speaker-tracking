# 실행 실험별 10항목 기록

모두 exploratory screening이며 각 Result의 scope를 넘는 주장은 하지 않는다.


## HW-MATCHED

1. **Hypothesis:** OS에서 보이는 10개 출력은 실제로도 독립적으로 재생된다
2. **Experimental variables:** 동일 WAV/device, 1 stream 대 10 streams
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** normalized matched-filter detection
6. **Result:** 개별 10/10, 동시 3/10; results/audit/playback_matched.json
7. **Interpretation:** 장치 인식만으로 replay validity를 보장할 수 없음
8. **Alternative explanation:** bandwidth/driver/power/firmware/신호 왜곡 원인 미분리
9. **Novelty implication:** 실험 인프라 수정; 새 speech algorithm 기여 아님
10. **Next experiment:** USB root controller 분산 후 같은 paired 대조


## EXP-A01

1. **Hypothesis:** 참여자가 늘면 누락이 증가한다
2. **Experimental variables:** natural active speaker count 3–9; synthetic 2/4/6/8/10
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** empty transcript, synthetic signal metrics
6. **Result:** 자연 strata 그래프와 20 synthetic scenes 실행; causal count-vs-miss는 미완료; plots/01_speaker_count_missed.png
7. **Interpretation:** speaker 수 자체 효과는 확정 불가
8. **Alternative explanation:** overlap, voice, turn duration 공변
9. **Novelty implication:** scaling claim 보류
10. **Next experiment:** 같은 voice pool/overlap를 고정한 repeated scenes


## EXP-A02

1. **Hypothesis:** 화자별 실패가 불균형하다
2. **Experimental variables:** speaker identity, speaking support
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** cpWER-matched speaker WER, diagnostic empty rate
6. **Result:** 17 unique speakers; support/CI CSV 저장; results/speaker_reliability.csv
7. **Interpretation:** 불균형 관찰; 높은 평균 성능에서의 병목은 미입증
8. **Alternative explanation:** speaker와 room/길이/overlap confounding
9. **Novelty implication:** fairness 후보는 잠정
10. **Next experiment:** speaker-disjoint/controlled speaking-time replication


## EXP-A03

1. **Hypothesis:** 짧은 발화가 더 누락된다
2. **Experimental variables:** duration bins
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** VAD detection, empty transcript
6. **Result:** ≤0.5s 73개 중 detection 61.64%, empty 76.71%; plots/04_duration_detection.png
7. **Interpretation:** 짧은 발화의 높은 누락률 관찰
8. **Alternative explanation:** candidate 최소 0.2s와 clustering window 영향
9. **Novelty implication:** short-candidate discovery 검증 가치
10. **Next experiment:** 최소길이/segmentation ablation


## EXP-A08

1. **Hypothesis:** 오류 단계를 분해할 수 있다
2. **Experimental variables:** VAD coverage, speaker match, ASR results
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** stage diagnostics
6. **Result:** 74 VAD miss, 158 empty; ambiguous 원인 보존; results/utterances.csv
7. **Interpretation:** 모든 오류의 causal taxonomy 완성 아님
8. **Alternative explanation:** matching/timestamp 오류가 실제 acoustic miss처럼 보일 수 있음
9. **Novelty implication:** 단계별 oracle 필요
10. **Next experiment:** independent forced alignment/manual audit subset


## EXP-B01

1. **Hypothesis:** 채널 수/선택이 정확도와 비용을 바꾼다
2. **Experimental variables:** K=1/2/4/8/12/16; fixed/random/energy/oracle
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** SI-SDR, WER, selection/processing time
6. **Result:** 3000 signal rows; 96 synthetic ASR + 420 physical ASR actions; results/synthetic.csv
7. **Interpretation:** ASR가 K에 단조 증가하지 않음
8. **Alternative explanation:** 쉬운 isolated scenes, oracle steering, waveform interpolation
9. **Novelty implication:** dynamic selection 단독 근거 불충분
10. **Next experiment:** strong 16ch neural/GSS baseline와 valid overlap replay


## EXP-B03

1. **Hypothesis:** digital gain만으로 spatial recovery가 된다
2. **Experimental variables:** scalar gain×2, DS
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** SI-SDR
6. **Result:** scalar gain SI-SDR 변화 ~1e-9 dB; results/synthetic.csv
7. **Interpretation:** gain 자체는 SNR 분리 수단 아님
8. **Alternative explanation:** clipping/quantization 시 다른 결과 가능
9. **Novelty implication:** gain과 spatial filtering 구별
10. **Next experiment:** nonuniform weights + clipping controlled test


## EXP-B06

1. **Hypothesis:** 채널을 늘리면 같은 방향도 분리된다
2. **Experimental variables:** angles 0..180°, K, two seeds
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** output SIR, SI-SDR
6. **Result:** 84 free-field angle/K evaluations 저장; results/spatial_limits.csv
7. **Interpretation:** co-located control의 공간 정보 한계
8. **Alternative explanation:** DS만 사용; 실제 reverberant source diversity와 다름
9. **Novelty implication:** physical identifiability 확인용, 신규성 아님
10. **Next experiment:** measured geometry/RIR와 MVDR/TSE comparison


## EXP-C01

1. **Hypothesis:** 정확한 실패 시각만 알면 복구된다
2. **Experimental variables:** reference interval vs predicted candidate
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** success, recovery
6. **Result:** 100/320 baseline failures recovered by local ch0 oracle timing; results/utterances.csv
7. **Interpretation:** location headroom 존재
8. **Alternative explanation:** segmentation과 decoding context도 바뀜
9. **Novelty implication:** failure localization 후보
10. **Next experiment:** strong overlap-aware baseline에서 replication


## EXP-C02

1. **Hypothesis:** 발화별 channel Oracle가 fixed channel을 이긴다
2. **Experimental variables:** 4 table channels, same intervals
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** success and all decoding costs
6. **Result:** fixed best 187/419; Oracle 229/419; confidence rerank 187/419; results/channel_oracle_summary.json
7. **Interpretation:** distributed channels에 headroom 있음, 단순 confidence는 못 실현
8. **Alternative explanation:** 4×ASR 탐색과 짧은 구간 decoding instability
9. **Novelty implication:** compact-array negative result를 일반화 금지
10. **Next experiment:** utility prediction under matched compute


## EXP-C03

1. **Hypothesis:** VAD와 speaker 오류가 다른 headroom을 갖는다
2. **Experimental variables:** 2×2 oracle factors, same WPE+GSS+ASR
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** cpWER, DER, cost
6. **Result:** 32 measured cells; mean cpWER 57.73/46.12/39.80/25.73%; results/factorial.csv
7. **Interpretation:** speaker 정보 개입과 joint 개입의 큰 gap
8. **Alternative explanation:** GT segmentation이 clustering과 분리 모두 바꿈
9. **Novelty implication:** speaker/candidate bottleneck 우선 반증
10. **Next experiment:** strong overlap-aware model + held-out sessions


## EXP-C04

1. **Hypothesis:** 추가 처리 종류마다 복구가 다르다
2. **Experimental variables:** local channels, oracle speaker GSS, bounded decoding
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** success, harm, WER, runtime
6. **Result:** 2095 oracle action evaluations; bounded short decoder control 추가; results/actions.csv
7. **Interpretation:** extra enhancement가 항상 이롭지 않음
8. **Alternative explanation:** 잘린 context 및 ASR 반복이 acoustic gain처럼 보임
9. **Novelty implication:** action selection 필요성은 조건부
10. **Next experiment:** stronger ASR / TSE 포함 action set 확장


## EXP-D01

1. **Hypothesis:** selective processing이 uniform을 이긴다
2. **Experimental variables:** chronological/random/confidence/energy
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** same deadline cpWER, recovered/harmed
6. **Result:** predicted-candidate all fallback 15 recovery/13 harm; results/deployable_budget.csv
7. **Interpretation:** H3 일반 우위 입증 실패
8. **Alternative explanation:** action set이 raw fallback 하나뿐
9. **Novelty implication:** controller 복잡화 전 candidate/action headroom 확인
10. **Next experiment:** 다양한 reference-free actions 비교


## EXP-D03

1. **Hypothesis:** failure risk와 recoverability 순위가 같다
2. **Experimental variables:** confidence vs feature logistic, meeting holdout
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** AUC, AP, budget net gain
6. **Result:** confidence risk AUC .692, recoverability .579; learned recoverability .724; results/recoverability_prediction_metrics.json
7. **Interpretation:** risk score를 benefit score로 대체 불가
8. **Alternative explanation:** 4 meetings, recurring speakers, oracle candidates
9. **Novelty implication:** utility-aware selector 잠정 후보
10. **Next experiment:** speaker/room-disjoint validation + calibration


## EXP-D04

1. **Hypothesis:** 추가 budget이 순복구를 단조 개선한다
2. **Experimental variables:** 100/110/125/150/200% etc.
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** net recovery, deadline spend
6. **Result:** conditional/deployable trace replay CSV 저장; results/budget.csv
7. **Interpretation:** damage가 있어 budget 증가가 이익 보장하지 않음
8. **Alternative explanation:** single-run wall-time jitter
9. **Novelty implication:** budget-aware acceptance 필요 가능성
10. **Next experiment:** repeated runtime + live online execution


## EXP-E02

1. **Hypothesis:** enhancement는 발화 성공을 해치지 않는다
2. **Experimental variables:** local ch0 vs oracle speaker GSS
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** paired success gains/harms
6. **Result:** 36 recovered, 19 harmed; results/actions.csv
7. **Interpretation:** 가설 반박
8. **Alternative explanation:** reference interval clipping/decoder instability
9. **Novelty implication:** harm-aware acceptance가 미해결인지 검토
10. **Next experiment:** manual listening and bounded-decoder control


## EXP-E04

1. **Hypothesis:** 단순 features로 recoverability/harm을 예측한다
2. **Experimental variables:** logprob/no-speech/duration/predicted word count
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** leave-one-meeting-out AUC/AP
6. **Result:** recoverability .724, harm .411; results/recoverability_predictions.csv
7. **Interpretation:** benefit 예측 단서는 있으나 harm 예측 실패
8. **Alternative explanation:** oracle candidate set, small positive count
9. **Novelty implication:** 복잡한 RL/DNN 정당화 안 됨
10. **Next experiment:** calibrated uncertainty and held-out rooms


## EXP-A04

1. **Hypothesis:** overlap가 발화 누락과 연관된다
2. **Experimental variables:** MRT overlap bins; Level A overlap 0/.65 parameter
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** empty rate, SI-SDR, ASR
6. **Result:** 관찰 strata와 synthetic overlap comparisons 저장; plots/03_overlap_missed.png
7. **Interpretation:** association을 causal speaker miss로 해석하지 않음
8. **Alternative explanation:** 길이와 speaker identity 공변
9. **Novelty implication:** overlap-aware 강한 baseline 필요
10. **Next experiment:** same-source fixed-overlap paired tests


## EXP-B02

1. **Hypothesis:** 화자별 최선 채널이 다르다
2. **Experimental variables:** speaker/utterance/channel, physical mapping rotation
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** WER, fixed/oracle success
6. **Result:** 4-channel Oracle 229 vs best fixed 187; per-speaker action rows 저장; results/actions.csv
7. **Interpretation:** 유한 channel headroom; compact-array 단독 근거 약함
8. **Alternative explanation:** ties와 source-only errors; argmin tie bias
9. **Novelty implication:** distributed/compact 배열 구분
10. **Next experiment:** held-out speaker-conditioned quality selector


## EXP-B05

1. **Hypothesis:** overlap에서 energy selection이 충분하다
2. **Experimental variables:** fixed/random/energy/oracle-SNR subsets
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** microphone-domain SI-SDR
6. **Result:** 20 scenes의 subset/overlap 결과 저장; results/synthetic.csv
7. **Interpretation:** target-independent energy는 target quality와 다름
8. **Alternative explanation:** oracle steering이 실제 policy보다 유리
9. **Novelty implication:** selection 학습 전 full-channel과 비교
10. **Next experiment:** non-oracle DOA and neural separation


## EXP-C05

1. **Hypothesis:** 실패 유형마다 복구율이 다르다
2. **Experimental variables:** vad_miss/ambiguous attribution/lexical groups
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** recovery per diagnostic type
6. **Result:** 각 reference row에 type과 O1/O2/O3 gain 보존; results/recovery_by_failure_type.csv
7. **Interpretation:** 원인 확정 없이 group association만 해석
8. **Alternative explanation:** taxonomy 자체의 ambiguity
9. **Novelty implication:** causal diagnosis 추가 필요
10. **Next experiment:** forced-alignment/manual audit


## EXP-C06

1. **Hypothesis:** 추가 compute가 recoveries를 증가시킨다
2. **Experimental variables:** finite action costs and budgets
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** binary recovery Pareto, p50/p95/p99 action time
6. **Result:** measured action trace와 conditional exact Oracle 저장; results/action_latency.csv
7. **Interpretation:** finite action-set upper bound
8. **Alternative explanation:** single-run jitter, warm kernels, offline GT candidates
9. **Novelty implication:** 실제 gain/cost estimator 미입증
10. **Next experiment:** repeated timing and broader actions


## EXP-E03

1. **Hypothesis:** 채널 감소는 큰 실제 compute 감소다
2. **Experimental variables:** K, selection cost, DS vs ASR
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** wall time and RTF
6. **Result:** selection과 processing/ASR 시간 분리 저장; results/synthetic.csv
7. **Interpretation:** 채널 수와 총 연산량을 등치할 수 없음
8. **Alternative explanation:** DS implementation은 전체 scene을 처리하는 microbenchmark
9. **Novelty implication:** downstream scheduling도 비교해야 함
10. **Next experiment:** profile strong full16 frontend end-to-end


## EXP-E07

1. **Hypothesis:** upstream 오류가 downstream으로 전파된다
2. **Experimental variables:** VAD×speaker oracle factorial
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** DER, cpWER, interaction
6. **Result:** 32 WPE+GSS+ASR cells 실행; results/factorial.csv
7. **Interpretation:** speaker와 segmentation의 상호작용 관찰
8. **Alternative explanation:** oracle segment shape 자체가 embedding/ASR context를 변경
9. **Novelty implication:** joint candidate refinement 검증 가치
10. **Next experiment:** fix embeddings vs fix masks independent interventions


## EXP-E08

1. **Hypothesis:** confidence가 오류/복구를 잘 대변한다
2. **Experimental variables:** token logprob proxy, cross-fitted risk/benefit/harm models
3. **Controlled variables:** 동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조
4. **Baselines:** experiment report §3 및 해당 evidence의 조건별 baseline
5. **Metrics:** AUC/AP/Brier
6. **Result:** risk와 benefit 순위 차이, harm AUC .411; results/recoverability_prediction_metrics.json
7. **Interpretation:** confidence는 calibrated recovery utility가 아님
8. **Alternative explanation:** 4회의 small sample, oracle candidates
9. **Novelty implication:** uncertainty calibration은 후보
10. **Next experiment:** reliability curves on final speaker-disjoint test
