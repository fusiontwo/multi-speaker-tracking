# OBS4 실시간 다중 마이크 화자 복구

**V15 구현 전용 작업** · [모듈 연결 재검토](docs/v15_review/connections.md) · [상태와 미검증 항목](STATUS.md) · [소스 대응표와 설계](docs/implementation_v15.md) · [실행 잠금과 후속 명령](docs/run_v15.md) · [설정](configs/implementation.json)

V15는 실행 잠금 상태다. 아래는 기존 버전의 실험 기록이다.

[V12–V14 실험 결과](reports/risk_extension.md) · [독립 검산](v14/recheck/README.md) · [재현 방법](v12/README.md) · [수치 및 통계](results/figure_data/obs4_risk)

OV30 9개 녹음에서 V14는 고정 A 대비 DER이 0.0566%p 낮았다. 단순 결합이 더 강했고 실제 회의에서는 선택 효과가 재현되지 않았다. 저장 자료는 `bash scripts/risk.sh verify`로 검증한다.

현재 상태는 **부분 실증 및 반증**이다. GPU 재개 후 AISHELL-4 전체 채점과 75회의 학습 확장, V9–V11 검증을 수행했다. 실제 회의에서 적응 선택의 일관된 우월성은 입증되지 않았다. 그림은 생성하지 않았다.

- [최근 결과와 평가 한계](reports/extension.md) · [설계 및 실행 명령](v11/README.md) · [독립 검산](v11/audit/README.md) · [원시 수치와 통계](results/figure_data/obs4_extend)
- 저장된 추가 산출물은 `bash scripts/extension.sh verify`로 검사한다. 기존 처리 단계의 명령은 아래와 같다.

- [연구 결과와 한계](reports/final_research_report.md) · [E0–E5 수치](reports/E0_E5_results.md) · [소거 실험과 신뢰구간](reports/ablation_results.md) · [엄격한 두 번째 화자 ID](reports/strict_second_id.md)
- [환경](reports/environment_audit.md) · [데이터](reports/dataset_inventory.md) · [분할 검사](reports/split_verification.md) · [베이스라인](reports/baseline_audit.md) · [PhaseCoder](reports/phasecoder.md) · [Nemotron](reports/nemotron.md)
- [구조](reports/model_architecture.md) · [학습](reports/training_protocol.md) · [평가](reports/evaluation_protocol.md) · [정답과 추론 분리](reports/oracle_online_separation.md) · [독립 검증](reports/independent_verification.md) · [하드웨어](reports/hardware_feasibility.md)
- [연구 검토](docs/literature_review.md) · [가장 가까운 연구](docs/closest_prior_work.md) · [차별성](docs/novelty_matrix.md) · [반론](docs/adversarial_novelty_review.md) · [변경 이력](docs/novelty_revision_history.md) · [eHALT](docs/difference_from_ehalt.md)
- [인터페이스](docs/module_interfaces.md) · [aDSP](docs/tasks_adsp.md) · [인턴](docs/tasks_intern.md) · [그림 규정](reports/figure_guideline_audit.md) · [수치 준비](reports/figure_plan.md)

## 검산 및 재실행

모든 명령은 /home/yereum/proj/multi-speaker/own/observation/obs4 에서 실행한다. 원본 모델과 오디오 경로는 로컬 기존 환경에 의존한다. archive 파일시스템은 읽기 전용으로 연결되어 있어야 한다. env.sh는 통계용 Python을 선택하고 CUDA를 숨긴다. models/nemo.sh는 별도 NeMo 환경을 사용한다.

```bash
cd /home/yereum/proj/multi-speaker/own/observation/obs4
export THREADS=1
source env.sh
bash scripts/reproduce.sh verify
sha256sum -c logs/before_rescore.sha256
python tests/repeat.py
```

verify는 보관 결과를 읽는다. repeat는 experiments/repeat_experts에 후속 모델만 재학습한다. 다음 명령은 해당 단계의 결과 파일을 갱신한다. score는 저장된 예측으로 지표와 문서를 재작성한다. report.py만 실행하면 지표로부터 표와 CSV만 다시 만든다.

```bash
bash scripts/reproduce.sh score
python evaluation/report.py
bash scripts/reproduce.sh train replica1
```

train은 experiments/replica1 아래로 원본 캐시를 연결하고 공간 CNN부터 모든 복구기와 선택기를 새로 학습한다. 같은 이름으로 다시 실행하면 공간·복구기 마지막 epoch부터 계속한다. 정책은 새로 학습한다. 기존 점수는 원래 동결 모델 기준이다. 새 모델을 평가하려면 새 실험 디렉터리에서 새 dev 조건과 모델 해시를 먼저 동결해야 한다. 훈련 데이터 및 백본 캐시의 재구성은 다음 순서다. 입력 경로가 바뀌면 동결 해시를 확인하기 전 원본 평가와 섞지 않는다.

```bash
bash scripts/reproduce.sh prepare
python -m models.phase_shards
python inference/confirm.py phase
python inference/stress.py phase
models/nemo.sh inference/stress.py ac
python inference/physical.py N11/A3
python -m models.nemo_n11_ref
python inference/actions_cache.py
```

공간 및 음향 원본 캐시를 처음부터 재구축하는 경우 다음 명령이 추가로 필요하다. 아래 명령은 당시 GPU 경로의 기록이다. 자동 실행 대상에서 제외했다. GPU 보류 중에는 실행하지 않는다. 사용된 원본 가중치 대조와 probe 실행 명령은 각 백본 보고서에 있다.

```bash
NEMO_GPU=0 models/nemo.sh -m models.nemo_eval --buffer 0.32
NEMO_GPU=0 models/nemo.sh -m models.nemo_n11
NEMO_GPU=0 models/nemo.sh inference/acoustic.py synth train dev
NEMO_GPU=0 models/nemo.sh inference/confirm.py nemo
NEMO_GPU=0 models/nemo.sh inference/arrays.py n01 train dev test
```

동결 백본과 학습 결과가 있을 때 CPU로 구간별 평가와 재생을 수행한다. prefix·middle·ali는 완료 배치를 건너뛴다. replay는 N01, N11과 confirm을 다시 계산하고 다른 확장 캐시를 검사한다. hardware는 호스트 시간 측정 로그를 갱신한다.

```bash
bash scripts/reproduce.sh prefix
bash scripts/reproduce.sh middle
bash scripts/reproduce.sh ali
python evaluation/n01.py
bash scripts/reproduce.sh replay
bash scripts/reproduce.sh score
bash scripts/reproduce.sh hardware
```

AISHELL-4 전체 20회의 추론은 [기존 중단 기록](logs/gpu_handoff.md) 이후 재시도에서 완료됐다. [독립 채점](v9/independent/aishell.md)과 [재시도 로그](logs/acoustic_full_retry.log)를 보존했다. scripts/score_full.sh는 전체 음향 캐시가 없으면 중단한다. 부분 데이터를 전체 결과로 대체하지 않는다. 전체 test를 시작하지 않아도 보관된 수치와 CPU 구간 평가는 검증할 수 있다.
