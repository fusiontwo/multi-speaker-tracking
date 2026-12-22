# V15 실행 안내

작업 위치는 `/home/yereum/proj/multi-speaker/own/observation/obs4`이다. 기존 README의 재현 스크립트는 V15 잠금과 별개다. V15에는 스케줄러 등록이나 자동 실행이 없다.

## 구현 검사

CPU 전용 PyTorch 1.13.0+cpu 환경을 사용한다. 다른 환경에서 CUDA를 숨기는 것만으로 동일한 격리를 전제하지 않는다. 다음 명령의 환경변수는 검사 프로세스에만 적용한다. tests/unit/test_dsp_host.py는 /usr/bin/cc로 자체 C99 연산 파일을 임시 디렉터리에 빌드해 Python 기준과 대조하고 임시 파일을 지운다. SDK를 사용하지 않는다. tests/unit/test_local_sources.py는 기존 NeMo와 PhaseCoder 소스 트리에서 파이썬 구문만 읽는다.

```bash
env CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void JAX_PLATFORMS=cpu \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  ../../baseline/.artifacts/env/lseend/bin/python -B -W error::ResourceWarning -m unittest discover -s tests/unit
```

## 이후 명시적으로 실험이 허용된 경우에만 실행

아래 명령은 이번 작업에서 실행하지 않았다. 새 실험용으로 `configs/implementation.json`의 사본을 `configs/v15_authorized.json`에 만들고 사본에서만 `allow_experiments`를 true로 바꾼 뒤 사용한다. `--execute`도 필요하다. 원본 설정은 유지한다. `models/nemo.sh`가 NeMo 환경, 오프라인 경로와 GPU 가시성을 설정한다. 아래 장치 0은 예시다. 실행 전 모델·데이터 경로와 실험용 장치 번호를 확정한다. 훈련과 각 단계의 출력 디렉터리는 새 이름을 사용한다.

```bash
cfg=configs/v15_authorized.json
run=experiments/v15_run01
NEMO_GPU=0 models/nemo.sh -m v15.cli train --config "$cfg" --run "$run" --execute
NEMO_GPU=0 models/nemo.sh -m v15.cli suite --config "$cfg" --run "$run" --dataset synth --stage all --execute
NEMO_GPU=0 models/nemo.sh -m v15.cli suite --config "$cfg" --run "$run" --dataset n01 --stage all --execute
PYTHONPATH="$PWD" ../../baseline/.artifacts/env/lseend/bin/python tests/integration/audit_v15.py --config "$cfg" --execute "$run"
```

먼저 백본 경계만 확인하려면 별도 run에서 다음처럼 E0를 분리한다. E0와 E1은 학습된 신규 head 없이 가능하다. `infer`는 저장만 하고 `score`는 해당 단계의 완료 출력과 원래 설정을 요구한다. `suite`는 두 작업을 순서대로 수행한다. E5는 자동으로 정속 모드이고 `benchmark`는 지정 단계를 정속으로 수행해 채점한다. 정속은 파일 재생에 해당한다. 실시간 장치 캡처로 해석하지 않는다.

```bash
NEMO_GPU=0 models/nemo.sh -m v15.cli infer --config "$cfg" --run experiments/v15_e0 --dataset synth --stage E0 --execute
models/nemo.sh -m v15.cli score --config "$cfg" --run experiments/v15_e0 --dataset synth --stage E0 --execute
```

기본 train은 기존 `data/splits/synth_{train,dev,test}.jsonl`의 분할을 검사한 뒤 train/dev만 사용한다. 6개 MissNet과 Utility를 각각 저장하고 전체 학습이 끝나면 training_complete.json을 기록한다. training.json만 남은 중단된 학습 결과는 신규 head가 필요한 실행에서 거부한다. 학습 자료에 접근할 수 없거나 모델이 다르면 해당 경로를 확인해야 한다. 도중에 중단된 출력에는 완료 표시가 없으며 재시도할 때 새 run을 사용한다. 채점은 `<run>/<dataset>/<stage>[_paced]/scores.jsonl`에 회의·방법별로 남긴다. 채점과 사후 검산은 같은 설정, WAV 목록과 길이, 승인된 파형 해시, 원시 확률과 활동 대응을 검사한다. 명시한 이름의 단어 입력이 없으면 삭제 수는 계산하지 않는다. 긴 녹음의 다수 트랙 WAV와 debug JSON은 저장공간이 많이 필요하다.

## C99 대조 절차

`obs_reset`은 호출자 소유 상태를 초기화한다. `obs_step`은 한 프레임의 complex float32 [F,M]와 단위 방향 벡터 [K,F,M], 16비트 유효 채널 마스크를 받는다. row-major, 실수 뒤 허수, 마지막 축 연속이다. 참조는 0번, F≤161, 2≤M≤16, K≤36이다. 상태는 공분산 161×16×16×8 바이트와 int 두 개이며 ABI 패딩은 별도다. 버퍼 간 중첩은 허용하지 않는다. 결손 채널의 공분산 행·열과 쌍 특징은 0으로 초기화한다. 상태 내부에 입력 포인터를 보관하지 않는다. 정상 반환 0, 잘못된 인자 −1, 비유한 값 또는 크기 1e18 초과 입력 −2다. 방향 점수는 위상 정규화한 코히어런트 합의 평균 제곱이다.

아래 파일 내보내기와 check.c 실행은 향후 허가된 호스트 대조 전용이다. `export-device`는 golden.h와 golden.npz만 생성한다. SDK, 배포 및 장치 연결은 수행하지 않는다.

```bash
models/nemo.sh -m v15.cli export-device --config "$cfg" --run experiments/v15_vectors --execute
cc -std=c99 -Iexperiments/v15_vectors v15/dsp/spatial.c v15/dsp/check.c -lm -o experiments/v15_vectors/check
experiments/v15_vectors/check
```
