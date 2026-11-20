# Reproduction and scope

실행 루트는 `/home/yereum/proj/multi-speaker/motivation_exp`이고 run은 `runs/20261105_adversarial`이다. 기존 보고서 5개의 SHA-256을 최초 audit과 종료 시 비교한다. 부모 Git HEAD는 원래 checkout의 식별자이며 새 run 전체가 commit되었다는 뜻이 아니다. 새 source는 별도 hash로 고정한다.

## 환경

원래 `.venv` + `source env.sh`는 faster-whisper, Silero, ECAPA, CuPy GSS 실행에 사용했다. Run-local `.venv`는 public DiariZen/DiCoW/LLM용이다. 원래 환경은 변경하지 않았다. Run-local Transformers는 Qwen2.5 screen 때 4.51.3, DiCoW/Qwen3 때 4.55.0이었다. Torch는 기존 CUDA 13 지원 build를 재사용했다. 공식 DiariZen의 구 torchaudio API에 대한 loader compatibility는 `src/diarizen_compat.py`에 국한된다. DiCoW의 word alignment 실패와 유효한 native-text cpWER 대조를 구별한다.

다운로드는 공개 checkpoint만 사용했고 유료 API·외부 GPU·대규모 학습은 사용하지 않았다. Ridge/logistic 4-fold fit만 소규모 CPU 학습이다. 실행한 모델/버전/소스 commit과 다운로드 etag는 `results/audit/reproducibility.json`, 환경 설치/실패 로그는 `logs/`에 있다.

## 데이터 생성과 모델 실행 순서

1. `audit.py`, `hardware_gate.py`, `analyze_hardware.py`, `hardware_pair_controls.py`, `hardware_tone_control.py`, `analyze_tones.py`, `calibration_diagnostics.py`.
2. `prepare_meetings.py`, run-local `run_diarizen.py` (`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`), original-env `run_baselines.py`, `run_oracles_and_candidates.py`.
3. `prepare_candidates.py`, run-local `run_llm.py`. 기본 출력 `results/llm`은 Qwen3-4B. Qwen2.5는 `RESEARCH_LLM_MODEL`과 `RESEARCH_LLM_OUT=llm_qwen25_3b`를 설정해 실행했다.
4. Original-env `spatial_screen.py`, `run_spatial_asr.py`, `run_action_table.py`, `evaluate_controls.py`.
5. `replay_three.py` v2를 실제 재생해 9개 gate 통과 뒤 run-local `run_diarizen.py`에 `RESEARCH_SCENES=replay_three_v2_scenes.json`, `RESEARCH_DIAR_OUT=replay_diarizen`을 설정했다. 이어 original-env `run_replay_baselines.py`, `run_measured_bank.py`, `aggregate_replay.py`를 실행했다.
6. Full-window DiCoW attention alignment 시도는 실패 기록이다. 평가에는 `prepare_lexical_eval.py`, original-env `run_lexical_gss.py`, run-local `run_dicow_text.py`, original-env `score_lexical.py`의 native text 결과를 사용한다.

Hardware 스크립트는 실제 소리를 재생하고 mixer를 일시 설정한다. **현재 device 경로 재열거와 물리 상태 확인 없이 과거 card 번호로 재생하지 않는다.** v1 및 interrupted 녹음을 성공 데이터로 복사하지 않는다. 모든 GUI/USB 장치 이동은 사용자의 물리 작업이 필요하다.

## 저장된 결과로 보고서만 재생성

아래는 hardware와 model inference를 다시 실행하지 않는다. 원래 프로젝트 루트에서 실행한다.

```bash
source env.sh
.venv/bin/python runs/20261105_adversarial/src/aggregate_baselines.py
.venv/bin/python runs/20261105_adversarial/src/aggregate_replay.py
.venv/bin/python runs/20261105_adversarial/src/score_lexical.py
.venv/bin/python runs/20261105_adversarial/src/evaluate_candidates.py
.venv/bin/python runs/20261105_adversarial/src/additional_plots.py
python runs/20261105_adversarial/src/write_literature_review.py
.venv/bin/python runs/20261105_adversarial/src/write_reports.py
.venv/bin/python runs/20261105_adversarial/src/finalize_reports.py
.venv/bin/python runs/20261105_adversarial/tests/test_scientific_contracts.py
python runs/20261105_adversarial/src/reproducibility.py
```

`evaluate_controls.py`도 inference bank를 재사용하지만 작은 회귀 fit/prediction 시간을 다시 측정하므로 original timing trace를 엄밀히 보존할 때는 재실행하지 않는다. 현재 CSV/JSON trace는 저장되어 있다. `finalize_reports.py`는 append하므로 항상 직전에 `write_reports.py`를 실행하여 중복 추가를 피한다.

## 지표와 통계의 한계

ICSI controller/LLM 검증은 4 meetings뿐이다. Utterances, action pairs, tiles와 반복 device rotations를 독립 표본으로 과대 계산하지 않는다. Baseline paired bootstrap은 meeting cluster를 resample했으며 작은 cluster 수의 불확실성이 남는다. Utility AUROC와 tile ROC는 exploratory estimates다. 고정 false-alarm ROC의 retrospective threshold와 train-meeting calibrated deployment threshold를 분리했다.

`control_comparison.csv`의 `budget_valid=false`는 fixed-budget 결론에서 제외한다. Random +10% 조건은 measured meeting cap을 초과했다. Joint model의 양의 value가 적으면 예산을 전부 쓰지 않는다. +100%라는 표시는 실제 정확히 두 배를 썼다는 뜻이 아니다. 비용 표는 각 방법의 실행 trace이며 inference-free oracle의 실제 시스템 비용을 뜻하지 않는다.

## 필수 그림 대응

| 요청 번호 | 실제 산출물 / 상태 |
|---|---|
| 1 geometry/response | `geometry_and_responses.png`; nominal geometry와 실제 RMS를 명시적으로 분리 |
| 2 angle/DOA error | 미생성: measured microphone/USB-angle mapping 없음 |
| 3 angular separation/ASR | `nominal_angular_separation.png`, `nominal_angle_vs_asr.png`; Level A only |
| 4 concurrent/miss | `concurrency_vs_empty.png`; Level B 1/2/3 subset only |
| 5 speaker errors | `per_speaker_error.png`; ICSI speaker-window |
| 6 strong baseline/miss | `strong_baseline_failure.png` |
| 7 acoustic/LLM/fusion | `candidate_recall_comparison.png`; diagnostic tiles |
| 8 false discovery/recall | `candidate_false_discovery_recall.png`; false tiles/min |
| 9 static/dynamic processing | `replay_spatial_comparison.png`는 static physical methods, `budget_vs_recovery.png`의 B1은 dynamic ICSI channel-policy; full16-vs-dynamicUMA paired plot은 미생성 |
| 10 independent/joint | `independent_vs_joint.png` |
| 11 benefit/harm | `recovery_vs_damage.png` |
| 12 LLM increment/cost | `llm_incremental_vs_cost.png`; recall, not recovered utterances |
| 13 budget/net recovery | `budget_vs_recovery.png` |
| 14 average/worst | `average_vs_worst.png`; diagnostic, not fairness-policy experiment |
| 15 oracle/deployable | `oracle_vs_deployable.png`; information-condition differences explicit |
| 16 known/unknown geometry | 미생성: 동일 정책의 paired transfer 미실행 |

값이 없는 그래프를 placeholder 또는 simulation 값으로 대신 만들지 않았다.
