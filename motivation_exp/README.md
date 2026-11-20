# Failure-aware multi-speaker recovery: executable motivation screen

이번 디렉터리는 기존 저장소의 녹음/재생 코드를 import해서 사용하는 독립 실험 작업 공간이다. 결과를 정당화하기 위한 학습은 수행하지 않았다. 모든 현재 데이터는 **exploratory**이며 final test가 아니다.

핵심 문서:

- [환경 감사](reports/environment_audit.md)
- [실험 보고서](reports/motivation_experiments.md)
- [신규성 검토](reports/novelty_discovery.md)
- [평가 규칙](reports/metric_protocol.md)
- [1차 문헌 확인](reports/literature_review.md)
- [실험 manifest](experiments/experiment_manifest.csv)
- [시나리오 manifest](experiments/scenario_manifest.csv)

## 실행 환경

실제 사용한 Python은 `/home/yereum/miniconda3/envs/spatialnet/bin/python`에서 `--system-site-packages`로 만든 `.venv`다. 기존 환경을 수정하지 않고 새 패키지는 `.venv`에 설치했다. 따라서 `.venv`만 복사해도 독립적으로 실행되는 환경은 아니다. 전체 패키지 snapshot은 `requirements.lock.txt`, 환경·장비 원본 출력은 `results/audit/environment.json`, 모델/입력 SHA-256은 `results/audit/artifact_hashes.json`에 있다.

```bash
cd /home/yereum/proj/multi-speaker/motivation_exp
source env.sh
.venv/bin/python -m motivation.audit
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m motivation.icsi
.venv/bin/python -m motivation.real --stage baseline
.venv/bin/python -m motivation.real --stage recovery
.venv/bin/python -m motivation.synthetic --asr
.venv/bin/python -m motivation.deployable generate
.venv/bin/python -m motivation.deployable evaluate
.venv/bin/python -m motivation.predict
.venv/bin/python -m motivation.factorial
.venv/bin/python -m motivation.analyze
.venv/bin/python -m motivation.report
```

GPU 시간 측정의 간섭을 피하도록 GPU inference 명령은 순차 실행한다. ASR 시간에는 generator 소비를 포함한다. `monitor`로 resource trace를 추가할 수 있다:

```bash
.venv/bin/python -m motivation.monitor --output results/run_resources.json \
  .venv/bin/python -m motivation.factorial
```

큰 음원·모델은 git에서 제외하지만 로컬에 보존한다. 원본 ICSI 75회 회의·SPH·MRT archive는 `../ICSI`를 재사용한다. 모델은 `data/models/whisper-large-v3-turbo`와 `data/models/ecapa`에 확보했다. 모델 로드·다운로드는 정상 상태 처리 비용과 구분한다.

## 장비 검증과 실제 재생

아래 명령은 실제 스피커로 소리를 내고 UMA-16을 녹음한다. 기존 `uma_recorder`의 원본 저장·deinterleave·sample hash 검증을 재사용하고, 실행 전 input mixer 값을 저장했다가 `finally`에서 복원한다. Output mixer 값은 바꾸지 않는다. 중간 실패 원본과 로그도 보존한다.

```bash
.venv/bin/python -m motivation.hardware capture --seconds 10
.venv/bin/python -m motivation.hardware calibrate --seconds 65
.venv/bin/python -m motivation.hardware sequential
.venv/bin/python -m motivation.playback_scaling
.venv/bin/python -m motivation.playback_scaling --matched
.venv/bin/python -m motivation.physical replay --rotation 0
.venv/bin/python -m motivation.physical replay --rotation 3
.venv/bin/python -m motivation.physical evaluate
```

`physical replay`는 **한 번에 한 출력 스트림만 여는 순차 isolated replay**다. 정상 10인 자연 대화나 overlap 실험으로 주장하지 않는다. `playback_scaling --matched`는 동일 장치·동일 WAV의 개별/동시 출력 비교로 보정음 차이를 통제한다. 현재 부정적인 동시 재생 결과가 해결되기 전에는 10개 스트림을 상시 여는 speech scene을 유효한 실험으로 평가하지 않는다.

## 재현과 결과 의미

- 자연 회의: `data/icsi/scenes.json`, 실제 level C, 4회의 8개 120초 구간. 모든 reference timing과 source hash를 보존.
- 합성: `data/synthetic_scenes.json`, level A, 2/4/6/8/10명, 2 seeds, 2 overlap parameters. 실제 16채널 배열 배치가 아니라 명시적인 4×4/42 mm 모사 좌표.
- 물리: `results/physical_rotation*.json`, level B, 사용자 설명의 근접 원형 배치. 실제 거리·각도·방 RT60 미측정.
- 원시 transcript·word confidence·cost: `results/real/`, `results/deployable/`, `results/factorial/`.
- 정책과 예산 결과: `results/budget.csv`는 oracle candidate/action 조건, `results/deployable_budget.csv`는 predicted candidates에서 raw fallback하는 실제 가능한 정책의 trace replay. 이 두 결과를 합치지 않는다.
- 그래프는 `plots/*.png`와 `plots/*.pdf`. 측정하지 않은 온라인 latency/P95 end-to-end 수치를 만들지 않는다.

baseline/recovery/factorial/deployable은 파일이 있으면 재사용한다. **코드·모델·config를 바꾸고 재실행할 때는 해당 output 디렉터리를 다른 이름으로 보존한 뒤 새 run으로 시작해야 한다.** 현재 cache 자동 invalidation은 제공하지 않는다. `provenance.source_hashes`와 체크포인트 hash를 비교한다.

정확한 binary-budget Oracle, permutation/overlap DER, WER deletion, hypothesis 중복 배정 방지, gain 불변성, beamforming delay 부호를 검증하는 테스트가 포함된다. 새 알고리즘의 정확성/성능을 보증하는 test suite로 과장하지 않는다.
