# Novelty discovery — 잠정 후보, 신규성 확정 아님

## 1. 기존 연구가 이미 해결한 문제

DABse의 target-SNR channel selection + MVDR, PickNet의 framewise microphone switching, TS-SEP의 speaker-conditioned joint diarization/separation, CHiME/GSS의 guided extraction, PATSE의 DOA-conditioned target streams, MC-LExt의 enrollment conditioning, SIMA의 selective ASR invocation, 2026 multi-step TSE의 iterative candidate selection이 존재한다. Enhancement가 ASR를 해칠 수 있다는 사실도 2024 processing-distortion 연구에 선행한다. 정확한 1차 링크·연도·가용성은 [literature_review](literature_review.md). 이들을 단순 연결하는 것은 engineering contribution이다.

## 2. 실험에서 실제 관찰한 현상

- 419개 자연 회의 발화 중 VAD miss 74, matched transcript empty 158. [짧은 발화](../plots/04_duration_detection.png)와 [speaker별 분포](../plots/02_speaker_wer.png)는 aggregate WER만으로 숨겨지는 오류를 보여 준다. 하지만 낮은 전체 WER에서 minority degradation만 남는 bottleneck은 입증하지 않았다.
- 유한 action Oracle는 baseline 실패 320개 중 142개를 성공으로 복구했다. [Oracle](../plots/09_oracle_recovery.png). 이 headroom은 GT timing/speaker/action에 조건화되어 있다.
- 같은 oracle timing에서 GSS가 36개 성공 복구, 19개 성공 손상. [방법 비교](../plots/08_recovery_methods.png). 모든 추가 처리가 이익이라는 가설은 반박됐다.
- Predicted candidates에서 모든 raw fallback을 적용하면 15개 복구, 13개 손상. [deployable budget](../plots/14_deployable_budget.png). GT 후보 upper bound와 현 시스템에 실제 추가 가능한 recovery 이득은 크게 다르다.
- Confidence의 failure AUC 0.692와 recoverability AUC 0.579가 다르다. 소규모 feature predictor의 recoverability AUC 0.724는 후속검증할 단서지만, harm AUC 0.411는 실패다.
- 동일 source waveform의 개별/동시 재생에서 10/10 대 3/10 출력만 검출. 이것은 우선 해결할 실험 validity 문제이며 speech model의 missed-speaker 현상으로 해석하면 안 된다.

## 3. 새로운 연구 문제 후보

### 후보 N1 — 미등록 발화 후보 생성과 검증을 함께 하는 복구

- **Problem definition:** diarization/ASR가 출력하지 않은 시간·화자 후보를 residual spatial evidence로 생성하고, 추가 연산 후 음성·화자·어휘 evidence가 일관될 때만 채택한다. 시스템에 존재하지 않는 speaker ID를 입력으로 요구하지 않아야 한다.
- **Why it matters:** existing-candidate reprocessing은 완전히 빠진 candidate에 자원을 줄 수 없다.
- **Closest prior work:** TS-SEP, GSS refinement, PATSE, MC-LExt, open-set diarization. 앞 네 논문은 확인했지만 open-set 전체 최신 문헌의 중복 위험은 추가 검토가 필요하다.
- **Difference:** candidate birth/death, 검증과 reject, resource budget을 공동 정의하는지 입증해야 한다. 단순 DOA scan 또는 speaker-conditioned separation은 차별점이 아니다.
- **Evidence:** VAD/empty 후보 누락과 Oracle 대비 deployable fallback의 작은 이득. 다만 residual 기반 discovery 자체는 구현·입증하지 않았다. `factorial.csv`의 GT activity/identity 개입을 다음 실험 설계에 사용한다.
- **Expected technical contribution:** calibrated open-speaker hypothesis process와 optional extraction을 결합한 알고리즘.
- **Required innovation:** 기존 speaker의 residual leakage와 새 speaker 증거를 구별하는 검정, speaker identity 유지, abstention 및 latency-bound candidate queue.
- **Evaluation:** 강한 overlap-aware baseline, unseen speakers/rooms, rare/late/short/overlap별 recall와 false candidate rate, recovered utterances와 hallucination, 같은 총 compute. 최종 test는 새로 고정한다.
- **Risk:** 강한 TS-SEP/diarizer가 headroom을 없애거나 residual이 noise/leakage일 수 있다. 현재 근거는 특정 pipeline에 한정된다.

### 후보 N2 — 복구 이득과 손상을 함께 예측하는 행동 선택

- **Problem definition:** failure probability가 아니라 action별 expected improvement, damage probability, compute cost를 추정해 raw 유지/GSS/update/재인식을 선택한다.
- **Why it matters:** 실패 위험과 복구 가능성은 다른 순위이며 enhancement 손상을 방지해야 한다.
- **Closest prior work:** SIMA(2025), training-free multi-step TSE(2026), processing-distortion/OA(2024), CHiME multi-pass refinement.
- **Difference:** multi-speaker omission·speaker confusion·ASR error의 action utility와 cost를 함께 예측하고, 검증 가능한 “do no additional processing” 결정을 포함해야 한다. Confidence routing이나 iterative TSE만으로는 새롭지 않다.
- **Evidence:** 36 gains/19 harms, confidence risk/recoverability AUC 차이, feature predictor 개선 단서. 그러나 실제 GT-free fallback의 순이득은 2개에 불과해 H3 지지 근거는 약하다.
- **Expected technical contribution:** cost-conditioned counterfactual utility estimator와 uncertainty-aware action acceptance.
- **Required innovation:** success-only label이 아닌 paired action outcome 학습, calibration, room shift에서 손상 확률 제어. DNN/RL가 필요하다는 증거는 없다.
- **Evaluation:** out-of-meeting 및 out-of-speaker/room split, action budget별 net recovery, damaged utterances, expected calibration error, random/confidence/SNR/uniform 및 exact finite-action Oracle.
- **Risk:** 신뢰 가능한 harm prediction이 현재 실패했고, generic selective prediction/decision theory와의 중복 가능성이 크다. novelty 차별 검증 전에는 algorithm claim을 하지 않는다.

### 후보 N3 — 소수 발화 화자의 불확실성을 반영한 compute 배분

- **Problem definition:** 매우 적게 발화한 화자의 추정 WER를 확정값으로 사용하지 않고, 위험·복구 가능성의 불확실성을 반영해 worst-speaker objective와 global accuracy를 예산 내에서 조정한다.
- **Why it matters:** 짧은 응답 몇 개만 놓치면 화자가 완전히 사라질 수 있지만, noisy history를 무조건 우선하면 자원을 낭비한다.
- **Closest prior work:** PATSE의 activity imbalance 동기, TS-SEP, SIMA, fairness-aware scheduling/ASR literature. 마지막 분야의 최신 exhaustive survey는 미완료다.
- **Difference:** 화자별 history를 쓰는 정도가 아니라 low-support risk calibration, possible speaker births, finite-budget max-min objective의 실질적 algorithmic 기여를 입증해야 한다.
- **Evidence:** speaker WER 분포와 짧은 발화별 누락 차이. 현재 worst-speaker allocator는 실행하지 않았으므로 우수성 증거는 없다.
- **Expected technical contribution:** uncertainty-aware constrained allocation, 또는 speaker coverage regret bound가 있는 online policy.
- **Required innovation:** GT speaker 오류 이력을 쓰지 않는 deployable risk estimate, rare-speaker uncertainty 처리, latency 제약.
- **Evaluation:** speaking-time imbalance를 통제한 paired scene, speaker-device crossover, macro/micro/worst/bottom-decile metrics와 speaker support 및 CI.
- **Risk:** 불균형 대부분이 음량·overlap·짧은 길이로 설명될 수 있고, algorithm이 fairness 이름만 붙인 heuristic에 그칠 수 있다.

## 4. Novelty 우선순위

| 후보 | 중요성 | 기술 난도 | 현 실행 가능성 | 선행연구 중복 위험 | 현재 판단 |
|---|---|---|---|---|---|
| N1 후보 discovery/verification | 높음 | 높음 | 중간: 강한 diarizer 추가 필요 | 높음: PATSE/TS-SEP/open-set | 우선 반증할 문제 |
| N2 이득·손상-aware action 선택 | 중상 | 중상 | 높음: paired action table 확보 | 높음: SIMA/multi-step TSE | N1 이후 또는 조건부 대안 |
| N3 uncertainty/fairness allocation | 잠정 | 높음 | 중간 | 미검증 영역 큼 | 후순위 |

Calibration, replay scheduler, dataset loader, 기존 모델 연결은 필요한 engineering이다. 신규 알고리즘과 구별한다. Dynamic channel selection 단독 후보는 작은 ASR headroom과 강한 선행연구 때문에 현재 우선순위가 낮다.

단, “channel selection이 일반적으로 무의미하다”는 결론은 반박됐다. ICSI 4 table channels의 oracle 선택은 best fixed 187개 대비 229개 성공을 냈다. Compact array와 distributed microphones, source quality와 decode stability를 분리해야 한다. 현재 우선순위는 UMA의 제한된 근거와 novelty 중복 위험을 반영한 것이며 channel oracle gain을 부정하는 판단이 아니다.

추가 source-only ASR control에서 synthetic K≥2 결과가 사용한 원본 두 발화의 28.57% WER와 일치했다. 이는 flat-K screen의 변별력이 부족했다는 대안 설명을 지지한다. 이 자료로 dynamic selection을 기각하지 않는다. Physical 10-source 원본 평균 WER도 23.72%여서 현재 소규모 replay가 순수 공간 처리 효과에 충분히 민감한지 재설계해야 한다.

## 5. 단 하나의 최우선 방향

**연구 방향 확정은 보류하며, 최우선 결정 실험은 N1의 headroom을 강한 overlap-aware baseline에서 반증하는 것이다.** 이유는 GT timing/identity/action을 주었을 때의 개선이 predicted-candidate fallback보다 크기 때문이다. 그 차이가 약한 diarizer나 matching artifact 때문이면 N1을 기각한다. 이 조건을 통과할 때만 Open-Speaker Discovery and Recovery를 연구 방향으로 선택한다. 통과하지 못하지만 다양한 action의 net benefit이 남으면 N2로 전환한다.

## Final Research Review

**Q1 Dynamic Microphone Selection의 2026 연구 가치:** standalone novelty는 입증되지 않았다. DABse/PickNet/새 MC-TSE와의 차이를 넘어야 한다. 현재 작은 ASR screen은 K≥2에서 추가 이득을 보이지 않는다.

실제 분산 ICSI channels에서는 유한 channel Oracle headroom이 있으므로 조건부 연구 가치는 남는다. 다만 per-utterance GT selection과 4×ASR 비용을 고려하지 않은 주장은 성립하지 않는다.

**Q2 구체적 실패 상황:** 이 pipeline/표본에서는 짧은 발화와 speaker/segment 누락. Short≤0.5s의 VAD recall과 empty rate는 experiment report 참조. Overlap association은 있으나 cause와 speaker count 효과를 분리하지 못했다.

**Q3 가장 효과적인 개입:** finite-action GT upper bound는 크지만 deployable intervention 최선은 확정할 수 없다. 동일 WPE backend의 factorial이 timing/identity headroom을 정량화한다.

**Q4 가장 큰 Oracle gap:** `summary.json`의 baseline→O1/O2/O3와 `factorial.csv`를 구별해 비교한다. Matching 기반 성공수에서는 baseline→perfect localization이 100개 복구를 제공했고, all-action upper bound는 142개다. 순수 speaker identification의 인과 기여를 11개 차이만으로 단정하지 않는다.

**Q5 예산 제약이 드러낸 한계:** missing candidate는 기존 candidate queue에서 선택될 수 없다. 비용을 추가해도 raw fallback의 복구/손상이 상쇄된다. 실패 점수와 이득 점수의 순위도 다르다.

**Q6 기여 위치:** 현재 증거는 channel subset 자체보다 candidate/failure detection과 recovery acceptance를 먼저 검증하도록 한다. Scheduling의 우위는 아직 입증되지 않았다.

**Q7 가장 가까운 논문 대비 알고리즘:** N1의 residual hypothesis generation + 검증/기각 + budgeted recovery가 후보이나, PATSE/TS-SEP/open-set와의 미해결 차별 검증이 남는다. 아직 우리가 제안해 입증한 새 알고리즘은 없다.

**Q8 일반화:** 현재 ICSI real meetings와 UMA replay를 구별해 확보했지만 동일 정책의 cross-room generalization은 평가하지 않았다. 새로운 room/array, speaker-disjoint sessions, 실제 사람 대화, 정확한 source-device rotation 검증이 필요하다.

요청한 “Existing multi-speaker speech systems fail to …” 문장은 분야 전체로 일반화할 근거가 부족해 확정하지 않는다. 증거에 맞는 제한적 문장은 다음과 같다:

> The tested Silero–ECAPA–GSS–Whisper pipeline misses some short conversational utterances and speaker-attributed transcripts in the sampled ICSI windows. Oracle timing, speaker activity, and finite action selection reveal recoverable errors, while simple reprocessing of predicted candidates yields limited net gains. This motivates testing a mechanism for discovering missing candidates and accepting recovery actions only when expected benefit exceeds damage and cost; its novelty remains unverified.
