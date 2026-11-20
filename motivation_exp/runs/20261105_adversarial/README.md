# Adversarial novelty verification run — 2026-11-05

실제 실행한 실험과 negative findings를 보존한 연구 run이다. 전체 연구 완료/신규성 확보를 주장하지 않는다.

- [00 환경·기하·USB gate](reports/00_environment_and_geometry_audit.md)
- [01 선행연구 적대적 검토](reports/01_adversarial_literature_review.md)
- [02 강한 baseline 및 실패 원인](reports/02_failure_characterization.md)
- [03 LLM·공간 motivation](reports/03_llm_and_spatial_motivation.md)
- [04 공동 제어와 비용 결과](reports/04_joint_optimization_results.md)
- [05 신규성 판정 및 Q1–Q10](reports/05_novelty_decision.md)
- [전체 상태 manifest](experiments/experiment_manifest.csv)
- [실험별 가설·변수·실패·대안](experiments/experiment_cards.json)

기존 소스/보고서/결과는 덮어쓰지 않았다. 모든 추가 코드와 출력은 이 run 아래에 있다. 10-source 물리 overlap은 gate 실패로 생성하지 않았고, 3-device subset만 별도 검증 후 재생했다. `src/replay_three_v1.py` 및 interrupted/alignment-failed artifacts는 실패 증거로 보존했으며 유효한 성능 표에서 제외했다.

Python 환경: 기존 모델 pipeline은 프로젝트 `.venv`와 `source env.sh`; DiariZen/DiCoW/LLM은 run-local `.venv`. 실행 순서와 환경은 `reports/06_reproduction.md` 및 `results/audit/reproducibility.json`에 있다. Hardware 재실행은 최신 USB 재열거와 위치 확인 후 별도 수행해야 한다. 분석 스크립트는 저장된 raw 결과로 재생성할 수 있다.
