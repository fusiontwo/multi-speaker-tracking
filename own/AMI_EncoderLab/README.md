# AMI Encoder Lab

AMI 회의의 8채널 음성을 240 ms씩 읽고 레이어별 입력과 출력의 크기, 자료형, 실제 값을 표시합니다. CPU에서 실행하며 다음 청크를 미리 읽지 않습니다.

## 1. 설치와 첫 실행

Ubuntu x86-64에서 Conda를 설치한 뒤 프로젝트 폴더에서 실행합니다.

```bash
bash setup_conda.sh
conda activate ami-encoders
python main.py --encoder input --chunks 1
python main.py --encoder all --chunks 2
```

회의 ID를 생략하면 동봉한 24초 샘플을 사용합니다. 공간 가중치는 동봉했고, 설치할 때 화자 구분 가중치 약 397 MB를 `models/diarization/`에 받습니다. 기존 모델 파일 3개가 이 폴더에 있으면 재사용합니다. 입력과 공간 인코더만 볼 때는 `bash setup_conda.sh --deps-only`로 다운로드를 미룰 수 있습니다.

## 2. 회의 한 편 내려받기

```bash
python preprocess/download.py ES2002a
python main.py --meeting ES2002a --encoder all --start 66.96 --chunks 3
```

첫 명령은 AMI Array1의 WAV 8개를 프로젝트의 `data/ES2002a/audio/`에 저장합니다. 다른 회의는 두 명령에서 ID를 함께 바꾸세요. 전체 회의는 기본 0초부터 읽습니다. 동봉한 샘플의 기본 시작 시각은 원본 기준 66.96초입니다.

## 3. 레이어별로 살펴보기

| 파일 | 처리 내용 |
|---|---|
| [preprocess/input_data.py](preprocess/input_data.py) | 8채널 PCM → 채널당 3,840개 float32 샘플 |
| [encoder/spatial_encoder.py](encoder/spatial_encoder.py) | 8채널 크기·위상과 마이크 좌표 → 공간 표현 |
| [encoder/acoustic_encoder.py](encoder/acoustic_encoder.py) | 기준 마이크 → Log-Mel → Transformer 31개 → 음향 표현 |
| [encoder/context_encoder.py](encoder/context_encoder.py) | 과거 화자 캐시와 최근 프레임을 읽고 현재 예측으로 갱신 |

```bash
python main.py --encoder spatial --detail ops --match spatial.block01 --chunks 1 --pause
python main.py --encoder acoustic --match acoustic.logmel --chunks 1
python main.py --encoder context --chunks 2
```

`--pause`는 출력마다 Enter를 기다립니다. 기본값은 숫자 6개 미리보기이며 `--full`로 전체를 봅니다. `--save outputs/run1`을 지정할 때만 관찰한 텐서를 저장합니다.

문맥은 음향 모델의 화자 상태입니다. `all`은 공간과 음향·문맥 경로를 함께 관찰하며 화자별 음성 파형은 생성하지 않습니다. [모델과 데이터 출처](licenses/SOURCES.md)
