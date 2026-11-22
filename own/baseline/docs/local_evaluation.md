# 네 데이터셋 로컬 평가

[현재 모델별 판정](../results/observations/reproduction_status_ko.md) · [28개 모델·데이터셋 조합](../results/tables/local_baseline_dataset_status.csv) · [7개 모델의 수식·코드 명세](specs/) · [데이터셋과 분할](datasets.md)

## 재실행

프로젝트 최상위에서 아래 명령을 실행한다. 학습된 체크포인트와 원본 파일을 재사용한다. 원 자료는 읽기 전용 입력이다.

```bash
.venv-gpu/bin/python -m experiments.local_failure_census
.venv/bin/python -m experiments.local_failure_strata
.venv/bin/python -m experiments.local_failure_figure
.venv/bin/python -m scripts.validate_local_census
.venv/bin/python -m scripts.local_closeout
```

`local_failure_census`는 기존 가중치와 기록이 일치하는 208개 녹음의 예측을 재사용한다. 나머지 녹음에 고정한 TA를 적용하며 문턱값은 존재·활동 0.5, 발화 누락 0.05다. 전체 녹음에서 화자 ID를 매칭한 뒤 중첩을 포함해 collar 0초로 NIST md-eval과 오차 시간을 대조한다. 결과의 각 녹음 디렉터리에 점수, 실제 입력 또는 기존 예측의 해시, 압축된 발화 기록이 있다. 발표용 시험 집계와 가중치 선택·학습 자료의 진단은 분리한다. 기존 독립 모델 실행 명령은 각 `baselines/<model>/README.md`에 있다.

NOTSOFAR 주최 측 Whisper의 체크포인트 준비·고정 코호트 추론·원 채점은 [현재 직렬 작업 설정](../configs/serial_experiments.json)에 명령 그대로 들어 있다. `scripts.local_asr_score_ready`는 이미 저장된 전사부터 동일한 채점기로 처리한다. 전체 집계는 80회의 두 장치의 완료 기록을 대조한 뒤 생성한다. 대표 ArrayDPS 재실행 명령은 아래와 같다. 첫 명령은 이전에 검출된 누락 발화가 있는 실제 4초 구간을 고정한다. 두 번째 명령은 같은 구간의 원 채널과 공식 400단계 처리 결과를 채점한다.

```bash
.venv/bin/python -m experiments.arraydps_local_notsofar register
.venv/bin/python -m experiments.arraydps_local_notsofar evaluate
```

독립 검증은 `bash baselines/<model>/test.sh`로 실행한다. [7종별 테스트 로그](../results/logs/local_baseline_tests/summary.json), [전체 CPU·GPU 환경 회귀검사](../results/logs/serial_experiments/local_scope_regressions.json), [코드·환경 고정 기록](../results/logs/reproducibility.json)을 보존한다. `.venv-gpu`는 PyTorch/CUDA 환경이다. CPU에서 새 녹음을 채점할 때에도 같은 PyTorch 빌드를 사용한다. 공식 JAX 환경은 `.venv-phasecoder`, 논문별 ASR은 해당 실험이 기록한 Kaldi 또는 Whisper 환경이다.

## 결과 읽기

- [발화·화자·조건별 분포와 95% 구간](../results/tables/local_failure_strata.csv)의 `unit`은 발화 또는 녹음 내 고유 화자다. `miss`는 올바른 ID의 활동이 정답 발화 길이의 5% 미만, `confusion`은 가설 수는 충분하지만 올바른 ID에 배분되지 않은 시간이 있는 발화다. `never`는 화자 단위 정답 활동과 매핑된 출력이 전혀 겹치지 않은 경우다. 한 발화에서 누락과 혼동이 함께 발생할 수 있다.
- [원자료·영문 캡션·그림 생성 코드](../results/observations/local_figure_index.json)에는 연구 보고서의 여섯 그림을 수록했다. [참고 Figure 검토](figure_design.md)에서 확인한 범례·축·글꼴·다중 패널 구성을 반영했다.
- [비용](../results/tables/local_baseline_metrics.csv)은 각 행이 명시한 범위에서만 해석한다. 연산자별 FLOPs에는 계측기가 지원하지 않는 연산이 있고, 같은 녹음의 시간을 여러 발화에 반복해서 더하면 안 된다. [연산자별 실측 범위](../results/tables/native_model_operation_counts.csv)
- 프로젝트의 판정 기준과 모델별 제약은 [로컬 설정](../configs/local_closeout.json)에 있다. 이전 공개 벤치마크와 학습 경로는 재현 연구 기록으로 보존했다. [이전 원 논문 검토](../results/observations/paper_reproduction_status_ko.md) · [중단한 작업과 이유](../results/logs/local_scope_queue_review.json)

## NOTSOFAR 복구 재검산

원래 Plaza SC 화자 ID에 고정한 동일한 80회의·19,331발화가 기준이다. 초기 미포착 10,268발화, 충분히 포착된 8,040발화, 중간 1,023발화를 유지한다. 5% 미만에서 50% 이상으로 올라가면 복구, 50% 이상에서 미만으로 내려가면 훼손으로 센다. 순복구는 이 두 건수의 차이다. 전체 50% 이상 포착 발화 수 변화에는 중간 구간에서 넘어온 발화도 더한다. 새 예측 구간과 해당 화자 정답이 전혀 겹치지 않은 경우는 별도의 이벤트로 집계한다. 한 발화에 여러 이벤트가 생길 수 있다.

```sh
.venv/bin/python -m experiments.notsofar_recovery_reaudit
.venv/bin/python -m experiments.notsofar_oracle_figure
.venv/bin/python -m scripts.local_closeout
```

[동일 발화별 결과](../results/recovery_oracle/notsofar_sc_array/reaudit/turns.csv.gz) · [행동별 순복구](../results/recovery_oracle/notsofar_sc_array/reaudit/actions.csv) · [고유·중복 패턴](../results/recovery_oracle/notsofar_sc_array/reaudit/exclusive_patterns.csv) · [추가 활동과 화자 정답 대조](../results/recovery_oracle/notsofar_sc_array/reaudit/added_activity.csv) · [경계시각 민감도 및 95% 구간](../results/recovery_oracle/notsofar_sc_array/reaudit/summary.json)

보고서와 Figure, 모델별 증거의 SHA256, 19,331개 발화 키의 유일성, 행동별 복구·훼손 및 두 시각 규칙, PhaseCoder의 저장 가중치 추론을 아래 명령으로 재확인할 수 있다.

```sh
.venv/bin/python -m scripts.validate_local_delivery
```

[검증 기록](../results/logs/local_delivery_validation.json) · [NOTSOFAR 160개 장치 파형·단어열 대조](../results/observations/local_native_score_validation.json)
