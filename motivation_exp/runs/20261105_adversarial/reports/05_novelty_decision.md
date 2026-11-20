# Novelty decision and research review

**결론: 연구 신규성은 확정되지 않았다. 현재 joint controller와 LLM 필수성 주장은 실험으로 지지되지 않는다. 전체 요청의 모든 실험이 완료된 것은 아니다.** 접근 가능한 범위의 실제 실행과 실패 결과를 보존했고, 물리 조건 또는 필요한 후속 검증이 남은 항목은 manifest에 명시했다.

## 살아남은 사실과 기각한 주장

새 회의 4개/245발화에서 강한 overlap-aware diarization은 기존 시스템의 activity miss를 79→5, empty matched transcript를 135→43으로 줄였다. 따라서 약한 기존 baseline의 큰 실패율을 그대로 새로운 연구 문제의 근거로 쓰는 주장은 기각한다. 강한 시스템의 남은 empty는 timing/speaker/separation/ASR 원인이 섞여 있어 구분이 필요하다.

정답 timing/identity를 포함한 finite-action oracle은 성공 78→117이었다. 그러나 predicted segments의 실제 joint policy는 +100% cap에서 1건 복구/3건 손상이고, marginal-action oracle은 11건 복구/0손상이었다. 두 oracle은 정보 조건이 다르다. 현재 joint Ridge 정책의 성능 개선/algorithmic novelty 주장은 기각한다. AI-only는 같은 bank에서 cpWER가 더 낮았으므로 joint superiority를 주장할 근거가 없다.

두 로컬 LLM의 acoustic-context recall은 작은 acoustic predictor보다 낮았고 shuffled 문맥이 올바른 문맥보다 높아지는 대조도 있었다. 현재 prompt/model 범위에서 LLM을 핵심 구성으로 채택하지 않는다. 모든 LLM 또는 audio-language model의 가능성을 부정하는 결론은 아니다.

실제 UMA subset 3-source replay에서는 강한 16채널 baseline에서도 3명 중 2명 inventory와 empty 3/9가 남았다. 그러나 static measured filter bank는 false location transcripts를 늘렸다. Spatially distinct signal과 deployable missed-speaker recovery는 다른 증거다. 16채널이 4채널보다 계속 우수하다는 결과도 없었다.

## Q1–Q10 직접 답변

| 질문 | 현재 답변과 한계 |
|---|---|
| Q1 실제 30cm UMA 공간 분리 능력? | 채널 response 차이와 같은 session 내 반복성은 측정했다. Probe의 USB classification 20/20은 code/device/room confounded다. 실제 speech에서 검증된 separation/ASR 우위는 확정하지 못했다. Nominal spherical 모델 결과를 실측으로 사용하지 않는다. |
| Q2 36° 화자는 언제 누락? | USB↔angle mapping 미측정으로 36° 조건의 결론은 없다. 검증된 3-device subset에서 짧은 강한 3-source overlap에 inventory undercount/empty가 발생했다. 10-source는 gate 실패로 실행하지 않았다. |
| Q3 16채널로 새 누락 발화 발견? | 고정 calibrated-location bank를 모두 스캔했지만 false transcripts가 커졌다. 같은 false-discovery budget에서 강한 baseline을 넘는 새 speaker/utterance discovery는 미입증이다. ICSI 4ch VAD ranking을 16ch spatial discovery라고 하지 않는다. |
| Q4 LLM 추가 가치? | 두 작은 로컬 text LLM screen에서 acoustic learned predictor를 넘지 못했다. 문맥-only 및 shuffled/wrong/hallucinated context 대조도 핵심 가치 주장을 지지하지 않았다. Recovery action 선택 효과는 별도 미검증이다. |
| Q5 동적 공간 제어 ASR 이득? | ICSI energy-based channel/GSS action 정책은 baseline보다 순복구가 나빴다. Physical static16/static4도 일관된 16ch 이득이 없다. 더 강한 target-aware controller까지 기각한 것은 아니다. |
| Q6 Joint가 독립/Array-only/AI-only보다 우수? | 현재 동일 cap 비교에서는 아니다. Joint net −2, independent net −2, AI-only net 0 (+100%). 새로운 공동 알고리즘 기여 주장 기각. |
| Q7 복구/손상 예측 가능? | 현재 모델의 out-of-fold benefit AUROC 0.522, harm proxy AUROC 0.599. 실용적인 안전 선택을 입증하지 못했다. Oracle-deployable gap이 남는다. |
| Q8 동일 예산에서 선택적 복구 효율? | 0/10/25/50/100% measured-runtime cap의 restricted trace screen을 실행했지만 이 joint 정책의 의미 있는 net gain은 미입증이다. Live latency/memory 전체 scheduler 검증도 남는다. |
| Q9 다른 geometry/room에서도 유효? | 아니다. Level A/B/C를 각각 실행했으나 동일 학습 정책의 cross-geometry/cross-room transfer를 검증한 것은 아니다. Public meeting을 썼다는 사실만으로 일반화가 성립하지 않는다. |
| Q10 실제 새로운 알고리즘 기여? | 아직 없다. 기존 방식 조합과 단순 회귀 정책은 engineering integration이다. Literature 및 현재 negative controls를 넘어서는 algorithmic contribution을 확정할 수 없다. |

## 연구 방향 결정

- **Direction A:** 검증 과제로만 유지. PATSE/TS-SEP/strong DASR 대비 같은 false-discovery budget에서 unknown-speaker 후보를 새롭게 만드는지 먼저 측정해야 한다. 현재 static response bank의 오탐을 통제하지 못했다.
- **Direction B:** 현재 구현은 기각. 다음 구현 후보는 원래 정답을 손상시키는 후보를 식별하고 abstain하는 action-value/acceptance 모델이다. 그러나 READ, multi-step TSE, cost-aware microphone selection 등과의 직접 대조 없이 새로운 알고리즘이라고 부르지 않는다.
- **Direction C:** 현재 핵심 기여에서 제외. Acoustic predictor를 넘는 검증된 marginal value가 생길 때만 복귀한다.
- **Direction D:** 확장 보류. 먼저 실제 deployable net recovery를 확보해야 한다. 현재 speaker-window error 진단은 fairness scheduler의 성과가 아니다.

가장 먼저 할 일은 큰 모델 학습이 아니라 **강한 baseline에 남은 inventory/attribution 실패를 독립 증거로 분리하고, recovery acceptance가 손상을 줄이는지 검증하는 것**이다. 이를 위해 새 meeting/speaker split과 충분한 표본이 필요하다. 과거 또는 이번 exploratory windows를 final test로 재사용하지 않는다.

## 세 종류의 novelty

| 구분 | 판정 |
|---|---|
| Problem Novelty | Missed/rare speakers는 Beyond DER와 PATSE 등에서 이미 명시적으로 다룬다. 원 문제의 최초 발견은 주장할 수 없다. 특정한 failure-conditioned budgeted recovery 문제의 차별성은 아직 확인 필요. |
| Algorithmic Novelty | 미확정. 구현된 channel selection, GSS, Ridge utility, LLM ranking, confidence gate는 기존 구성요소 및 단순 baseline이다. |
| System Novelty | 미확정. 로컬 실행과 audit/reproducibility는 구축했지만 동일 예산에서 강한 baseline보다 우수한 recovery system은 입증하지 못했다. |

## Final Research Claim

요청한 “Existing multi-speaker speech systems fail to … Our proposed … improving … under a fixed compute budget compared with …” 문장은 **완성할 수 없다**. 제한된 실패와 oracle recoverability는 측정했지만 proposed joint mechanism의 고정 예산 개선이 성립하지 않는다. 그 빈칸을 근거 없는 주장으로 채우지 않는다.

현재 가능한 진술은 다음 범위다: “On four exploratory ICSI meetings, a stronger overlap-aware front end substantially reduced diagnostic omissions. A finite oracle retained recovery headroom, but the tested deployable joint policy failed to convert it into positive net recovery under the measured runtime caps.” 이것은 novelty claim이 아니라 negative experimental finding이다.

## 완료되지 않은 필수 조건

10-source 동시 재생, actual acoustic-center/microphone channel geometry, measured DOA/DRR, 36° controlled physical comparisons, TS-SEP/PATSE/CHiME best recipe 직접 평가, 독립 acoustic verifier, speaker/room-held-out final data, live long-duration drift/latency, uncertainty-aware fairness scheduling, cross-geometry transfer가 남았다. 실패한 하드웨어 gate와 없는 측정값을 채워 넣지 않았고, 값이 없는 필수 그래프는 생성하지 않았다. 각 상태는 [experiment manifest](../experiments/experiment_manifest.csv)에 있다.
