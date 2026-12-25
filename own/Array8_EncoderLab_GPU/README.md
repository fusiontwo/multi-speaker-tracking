# Array8 EncoderLab GPU

[실험 보고서](REPORT.md) · [논문 표와 그림](figures/README.md) · [고정 세션](study/manifest.json) · [채점 CSV](logs/three_models/analysis/) · [모델과 데이터 출처](licenses/SOURCES.md)

## 실행

프로젝트 루트에서 CUDA가 보이는 `ami-stream` 환경을 쓴다. 체크포인트는 [경로 설정](tools/paths.py)의 고정 리비전으로 확인하며 새 환경 설치는 [환경 파일](environment.yml)과 [설치 스크립트](setup_conda.sh)를 참고한다.

```bash
conda activate ami-stream
python main.py
python main.py --data libricss
python main.py --data mtsd --meeting 01_00007_pre
ARRAY8_UNPACED=1 python main.py --data locata
```

기본값은 MTSD 두 녹음이다. `--data`에 `mtsd`, `multi-talker-sd`, `ami`, `notsofar`, `libricss`, `locata`, `wolf`, `local`을 쓸 수 있다. `python main.py --help`로 확인한다. 로컬 입력은 `data/local/array.wav`와 채널 순서의 좌표 `data/local/xyz.csv`가 필요하다. WOLF 기본값은 wolf_4이며 중앙 8채널 원본은 `WOLF_ROOT` 또는 프로젝트 기준 `../../wolf-dataset`에서 찾는다. 좌석과 회전은 [근사값](data/wolf/wolf_4_seats.csv)이다. 나머지 로컬 데이터의 파일 배치는 [로더](preprocess/arrays.py)와 [단어 정답 로더](study/words.py)를 따른다.

- Spatial Model (PhaseCoder)은 다채널 사전학습 특징에 자체 VAD와 군집화를 적용한다.
- Acoustic Model (Nemotron)은 단일 채널 15층 특징에 자체 화자 할당을 적용한다. 화자 캐시는 사용하지 않는다.
- Context Model (Nemotron)은 단일 채널을 동일 체크포인트의 별도 스트림으로 처리한다. 기본 메모리와 공식 갱신 규칙을 유지하고 8개 활동 출력을 직접 S1–S8에 연결한다. 텍스트 입력은 없다.

세 경로가 같은 ASR 단어를 사용한다. 파일은 `logs/three_models/<세션>/` 아래의 `{spatial,acoustic,context}_log.csv`, `words.csv`, `activity.npz`, `times.npz`, `run.json`이다. 로그 이름은 [녹음 목록](logs/three_models/analysis/recordings.csv)의 log 열에서 찾는다. 원시 ID와 방출 격자 시각은 words.csv로 확인한다. 활동 행렬의 첫 축은 10 ms 프레임이다. 임베딩은 기본적으로 해시만 기록하며 `ARRAY8_SAVE_FEATURES=1`로 저장할 수 있다. 같은 세션 재실행 시 기존 묶음을 세션 내부 previous 디렉터리로 보관한다. 개별 실시간 실행으로 바뀐 자료를 논문용 비대기 실험에 섞으면 검증이 중단된다.

## WOLF 구간 평가

`wolf_4`는 추론 전용으로 보존한다. 표의 WOLF 행은 별도 세션 `wolf_6`의 수동 MLF 8개를 사용한다. 원본 `WOLF_ROOT/wolf_6/audio`와 `WOLF_ANNOTATION`(기본 `~/Downloads/Annotation.tar.gz`)이 필요하다.

```bash
bash study/run.sh wolf
```

기존 세션의 분석 CSV와 그림이 있는 경우 위 명령으로 WOLF를 다시 추론하고 표와 검수본을 갱신한다. 채점만 다시 하려면 `python -m study.mlf`를 실행한다. 추론 로그는 `logs/three_models/wolf_6_reference.log`와 같은 이름의 디렉터리에 저장한다. 기본 실행의 전체 RTTM 진단은 생략하고 보조 채점기가 10 ms 단위로 평가 구간을 잘라 [결과](logs/three_models/analysis/supplement_scores.csv)를 기록한다. 원본 주석·음성·대화 로그는 로컬에만 보관한다.

## 재현 명령

```bash
bash study/run.sh full
```

- `full`은 이전 실행 디렉터리를 archive/reruns에 보관하고 원음부터 다시 실행한다. 전체 입력, 모델, 이전 대조군, 충분한 로컬 공간 및 확장 WAV용 /dev/shm이 필요하다. `resume`은 완료되지 않은 세션부터 시작한다. 확장 11개도 같은 main.run을 사용한다. 실험은 대기만 끈 240 ms 스트리밍이다.
- `cached`는 저장된 새 실행을 검증하고 지표와 표·그림·검수본을 다시 만든다. 원음 검증과 외부 단어 주석을 포함해 로컬 경로가 필요하다. WOLF 입력 또는 대조 자료가 없으면 해당 세션을 생략한다.
- `public`은 보관된 기준 파일과 새 결과 중 WOLF를 제외한 기존 여섯 파일을 `public_analysis`와 `figures/public`에서 별도 재채점한다. 단어 주석이 없으면 해당 정렬과 사례를 생략한다. 이 모드는 추론 재실행이나 데이터 재배포를 뜻하지 않는다. 이전 결과 자료 자체가 없는 코드 전용 사본은 개별 추론부터 사용할 수 있다.
- 실행 환경은 `AMI_PYTHON`, 그림 환경은 `FIGURE_PYTHON`으로 바꿀 수 있다. 기본값은 ~/miniconda3/envs 아래 ami-stream과 invention-docs이다. 그림은 Matplotlib, PyMuPDF, Times New Roman 정체·굵은체와 LibreOffice를 사용한다. 폰트 위치는 `ARRAY8_TIMES`에서 Times.TTF와 Timesbd.TTF를 찾거나 시스템 폰트를 쓴다. [버전 기록](logs/three_models/environment.txt)을 참고한다.

[아카이브 설명](archive/README.md) · [변경 내역](CHANGES.md) · [단위 테스트](tests/)
