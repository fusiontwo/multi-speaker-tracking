# Array8 EncoderLab GPU

기존 `Array8_EncoderLab` 옆에 압축을 풀면 8채널 WAV와 Nemotron 가중치를 해시 검사 후 재사용합니다. 이전 ICSI 및 AMI 프로젝트의 가중치도 같은 상위 폴더에서 찾습니다. 새 CSV는 `logs/phase_only`에 기록합니다. 기존 `logs/<세션>`에는 GCC-PHAT을 사용한 기준 실험이 남아 있습니다.

```bash
cd Array8_EncoderLab_GPU
conda activate ami-stream
python main.py
```

## 데이터셋 선택

| 명령 | 처리할 녹음 |
|---|---|
| `python main.py --data wolf` | Idiap WOLF의 10인 그룹 녹음 `wolf_4` 전체, 14분 |
| `python main.py --data wolf --meeting wolf_1` | 다른 WOLF 녹음 한 건. 이 작업 공간에서는 `wolf_1`부터 `wolf_14`까지 선택 가능 |
| `python main.py --data mtsd` | 기존 Multi-Talker-SD 두 세션. 인자 생략 또는 `--data Multi-Talker-SD`도 동일 |
| `python main.py --data mtsd --meeting 01_00015_dis` | Multi-Talker-SD 토론 세션만 실행 |
| `python main.py --data ami` | AMI ES2004a Array1, 8채널 |
| `python main.py --data notsofar` | NOTSOFAR-1 MTG_32110 Rockfall 0, 7채널 |
| `python main.py --data libricss` | LibriCSS OV20 session 0, 7채널 |
| `python main.py --data locata` | LOCATA task 6 recording 1, DICIT 8채널 부분 배열 |
| `python main.py --data local` | 사용자 WAV와 마이크 좌표 사용 |

실행 기록은 `logs/phase_only/<데이터셋>_<실행 시각>.log`에 남기고 화자별 발화는 `logs/phase_only/<세션>/`의 세 CSV에 기록합니다. 예를 들어 `logs/phase_only/wolf_4/context_log.csv`에서 Context의 전사를 확인할 수 있습니다. 각 경로는 같은 영어 ASR 단어에 독립적으로 화자 ID를 붙입니다. 개별 화자 WAV는 생성하지 않습니다.

### 실험 재현

**v2 재검증**은 프로젝트 루트에서 `bash review/run.sh`로 실행합니다. [최신 결과](logs/review_v2/REPORT.md) · [입력 범위와 재현 방법](review/README.md) · [그림과 표](figures/README.md). 아래 명령 묶음은 기준 커밋의 과거 실험을 새로 실행하여 저장본을 바꾸므로 별도 작업 사본에서 사용하세요.

[기준 실험 보고서](logs/phase_only/REPORT.md)와 [피규어 설명](figures/README.md)을 참고하세요. 추가 코퍼스는 현재 작업 공간의 로컬 사본을 사용합니다. 코퍼스가 다른 위치에 있다면 `preprocess/arrays.py`의 경로를 확인하세요. 이미 준비한 WAV, RTTM, 메타데이터가 있으면 다시 변환하지 않습니다. RTTM이 없는 경우에는 추론 후 정답 평가를 건너뜁니다.

```bash
# ami-stream, GPU
python -m preprocess.arrays
for d in mtsd wolf ami notsofar libricss locata; do
  ARRAY8_UNPACED=1 python main.py --data "$d" || exit 1
done
mkdir -p logs/phase_only/controls
python -u -m tools.native_probe > logs/phase_only/controls/inference.log 2>&1
python -m tools.native_words
python -m tools.check_geometry
OPENBLAS_NUM_THREADS=1 python -m tools.analyze_phase
python -m tools.geometry_audit
python -m tools.verify_phase
python -m tools.validate_taps
python -m unittest discover -s tests -v
# 과거 그림 생성은 기준 커밋 c0a8f00009의 원래 디렉터리 구조에서만 실행
```

`main.py`는 실시간 대기를 기본으로 사용합니다. 환경변수 `ARRAY8_UNPACED=1`로 대기를 생략할 수 있습니다. `tools.native_probe`는 같은 파형에 대해 Nemotron 기본 스트리밍 캐시와 무캐시 단일 청크, PhaseCoder 좌표 순서 변경을 비교합니다. 시각화는 시스템의 Times New Roman 또는 `ARRAY8_TIMES`가 가리키는 폴더의 `Times.TTF`, `Timesbd.TTF`를 사용합니다. 이 저장소에 글꼴을 재배포하지 않습니다.

### Idiap WOLF 실녹음

[Idiap WOLF](https://www.idiap.ch/en/dataset/wolf)는 참가자들이 한자리에 모여 Werewolf 게임 규칙과 진행을 논의하는 대화를 녹음한 자료입니다. 기본 세션 `wolf_4`에는 개인 마이크 A–J와 별도 무선 마이크가 있습니다. 개인 마이크 수와 실제 발화자 수, 모델의 추정 ID 수는 서로 다를 수 있습니다.

- 추론에는 중앙 마이크 어레이의 `wolf_4_array1.wav`부터 `wolf_4_array8.wav`까지만 번호순으로 사용합니다. `preprocess/wolf.py`에서 원본 길이와 형식을 검사하고 48 kHz에서 16 kHz로 변환해 `data/wolf/wolf_4_array.wav`에 8채널 PCM16으로 저장합니다. 이후에는 이 파일을 재사용합니다.
- 전처리한 WAV가 없으면 기본적으로 프로젝트 기준 `../../wolf-dataset/<세션>/audio/`에서 원본을 찾습니다. 다른 위치에서는 `WOLF_ROOT`를 `wolf_4` 등의 세션 폴더가 들어 있는 상위 디렉터리로 설정합니다. [원본 배포처](https://zenodo.org/records/4633635)는 접근 승인이 필요합니다.
- Spatial에 쓰는 좌표는 채널 간 시간차를 토대로 반지름 10 cm의 등간격 원형으로 근사했습니다. 실측 좌표는 확인되지 않았습니다. 로컬 원본에는 검증된 화자 구간 RTTM이 없어 WOLF는 DER을 계산하지 않습니다. 추론에 정답 인원수를 지정하지 않습니다.
- [wolf_4 입력 검증 기록](data/wolf/wolf_4_info.json)에 원본과 변환 파일의 SHA-256, 채널 간 지연, 개인 마이크별 음성 검출 결과를 남겼습니다. 이 파일은 추론에서 읽지 않습니다.

#### wolf_4 좌석 배치

`python main.py --data wolf`는 [좌석 좌표 CSV](data/wolf/wolf_4_seats.csv)를 읽습니다. 제공된 배치도에서 마이크 어레이 중심을 원점으로 잡고 오른쪽을 +x, 위쪽을 +y로 정했습니다. 왼편 아래부터 A–C, 위쪽 왼편부터 D–G, 오른편 위부터 H–J입니다. 도면 단위로 기록한 좌표를 단위 벡터로 바꿔 수평 방향만 사용합니다. 무선 마이크와 카메라는 고정 좌석에서 제외했습니다.

`wolf_3`에서 추정한 어레이 방향을 참고해 도면을 180도 회전해 적용합니다. [방향 추정 근거](licenses/SOURCES.md#idiap-wolf)에 설명한 대로 배치도와 실제 음원의 각도 차이가 있을 수 있습니다. 좌석당 지연합 빔 하나를 만들고, 빔별 음성 확률 중 최댓값을 Spatial의 음성 활동 검출에 사용합니다. 마이크 좌표, ID 군집화, Acoustic, Context 및 ASR 설정은 그대로 유지합니다. S1 등의 ID가 특정 좌석을 가리키지는 않습니다.

## 장치 확인

기존 환경에서 Nemotron이 CUDA로 실행됐다면 추가 설치가 없습니다. 이 버전은 PyTorch CUDA만 사용하므로 기존 JAX의 CPU 설정은 무관합니다. 새 NVIDIA Linux x86-64 장비에서는 `bash setup_conda.sh`로 환경을 준비할 수 있습니다. 기존 환경을 자동으로 수정하지 않습니다.

CUDA가 없으면 다운로드 전에 종료합니다. 다음 명령으로도 확인할 수 있습니다.

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

마지막 값이 True여야 합니다. 시작 시 GPU 이름과 실제 텐서 장치가 출력됩니다. 첫 청크에서 화자 점수의 장치도 검사합니다. CUDA가 없거나 중간에 장치가 맞지 않으면 오류로 중단합니다.

- PhaseCoder의 STFT, 위치 인코딩 적용, Transformer 5층, 출력 헤드는 동일 가중치의 PyTorch 구현으로 실행합니다. 실행 경로에서는 JAX를 로드하지 않습니다.
- Nemotron 두 경로와 ASR, Mel 계산, 지연합 빔포밍, Silero의 16 kHz 신경망과 순환 상태, 화자 유사도와 중심 갱신, 단어별 화자 투표는 GPU 텐서로 계산합니다.
- 파일 읽기, 초기 고정 좌표와 인덱스 준비, 파이썬 조건 분기와 슬롯 번호 관리, 토큰을 문자열로 바꾸기, 로그, CSV 저장 및 종료 후 DER 계산에는 CPU를 씁니다. 일부 결정값과 출력 샘플을 읽을 때 장치 동기화가 있습니다. 청크 지연은 GPU 완료까지 포함합니다. 각 모듈의 시간은 호스트 호출 시간이며 GPU 커널 단독 측정치는 아닙니다.
- 모델과 가중치, 화자 등록 임계값, 240 ms 주기와 CSV 형식은 유지했습니다. FFT와 부동소수점 연산의 차이로 경계에 있는 판정은 달라질 수 있습니다. 실제 CUDA 성능은 실행한 장비의 로그에서 확인하세요.

## 기본 입력 Multi-Talker-SD와 결과

Multi-Talker-SD의 영어 원음 기반 **시뮬레이션** 두 회의입니다. 공개 데이터셋의 8채널 선형 어레이 녹음 파일을 그대로 받습니다. 별도 마이크 복제나 독립 음성 이어붙이기는 없습니다. 해당 세션에 제공되는 원형 어레이와는 별개입니다.

| 세션 | 파일 | 정답 RTTM의 고유 발화자 | 처리 시간 |
|---|---|---:|---:|
| 토론 | 01_00015_dis_array_2.wav | 12명 | 40분 14.16초 |
| 발표 | 01_00007_pre_array_2.wav | 12명 | 46분 01.68초 |

처음 실행하면 각 세션 시작 전에 해당 WAV를 `data/mtsd/`에 받습니다. 두 파일 합계 약 1.33 GB이며, 기존 Nemotron 가중치가 없으면 약 2.87 GB를 추가로 받습니다. 재실행 때는 해시를 검증합니다. 인터넷을 쓸 수 없는 경우 동일한 원본을 [배포 디렉터리](https://huggingface.co/datasets/yihao005/Multi-Talker-SD/tree/main/test/multichannel-wavs/noisy)에서 받아 같은 이름으로 위 폴더에 저장할 수 있습니다.

기본 입력은 16 kHz, 8채널 PCM16입니다. 새 240 ms 단위로 전진하며 마지막 240 ms 미만의 불완전한 청크는 제외합니다. 세션 사이에 모델 상태·ID를 초기화합니다. 두 세션의 ID를 연결하지 않습니다. 실제 처리 속도는 장비에 따라 다릅니다.

각각 `logs/phase_only/01_00015_dis/`, `logs/phase_only/01_00007_pre/` 안에 아래 파일이 생성됩니다.

- `spatial_log.csv`
- `acoustic_log.csv`
- `context_log.csv`

열은 **화자 ID, 발화내용**입니다. 마지막 단어가 계속 늘어날 수 있어 한 턴이 확정될 때 파일에 반영합니다. 긴 턴은 문장부호나 길이 기준으로 나뉠 수 있습니다. 재실행 전에 같은 세션의 이전 CSV를 previous_로 시작하는 폴더에 보관합니다. 실행 중 Ctrl+C를 누르면 현재까지의 단어를 기록하고 파일을 닫습니다.

## 설정

데이터셋과 세션은 위 명령으로 선택합니다. 그 외 설정은 `main.py` 상단에서 바꿀 수 있습니다.

- 선택한 녹음 전체를 처리하는 것이 기본값입니다. 앞 2분만 보려면 `LIMIT_SECONDS = 120`으로 바꿉니다.
- `REALTIME = False`는 대기 시간만 생략합니다. 이후 청크를 미리 사용하는 동작은 없습니다.
- `BRANCHES = ("spatial",)` 등으로 일부 경로만 실행할 수 있습니다. ASR은 항상 공유합니다.
- `--data local`을 사용하려면 `data/local/array.wav`에 16 kHz 8채널 PCM16/32 WAV, `data/local/xyz.csv`에 채널 순서대로 8행 3열의 마이크 좌표를 헤더 없이 미터 단위로 넣습니다. 중심 마이크의 위치 벡터는 반지름 0의 극한인 영벡터입니다. 사용자 데이터의 실제 화자 수는 별도 확인이 필요합니다.

## 변경 범위

- Spatial은 PhaseCoder 사전 학습 가중치와 원래 패치·위치 인코딩 연산 순서를 유지합니다. 7개 또는 8개 마이크 좌표를 쓰며 직전 10 ms와 현재 240 ms에서 256차원 벡터를 추출합니다. GCC-PHAT 연산을 제거했습니다. 특징 평가는 청크별 원본 벡터를 그대로 쓰며 전사 ID 생성 경로에만 최근 유효 청크 최대 4개의 정규화 평균을 적용합니다. Multi-Talker-SD는 선형 어레이의 11개 방향, WOLF는 `wolf_4`의 좌석 10개 방향 또는 그 외 세션의 수평면 12개 방향으로 지연합 빔을 만들고 각 빔에 Silero VAD를 독립 적용합니다. 32 ms 단위로 처리할 때 남은 샘플은 다음 청크로 이월합니다. 빔 수와 화자 수는 무관합니다.
- Acoustic은 마이크 1번에서 현재를 포함한 최대 1.44초를 Nemotron에 넣습니다. 31층과 활동 헤드를 모두 실행하고 새 24프레임의 활동만 꺼냅니다. 화자 비교에는 15층 토큰 평균을 사용하며 화자 캐시는 사용하지 않습니다.
- Context는 마이크 1번에서 별도 Nemotron 인스턴스의 화자 캐시와 FIFO를 유지합니다. 원래 출력은 8슬롯입니다. 캐시가 초기화되면 기존 중심과 비교하여 회의 전체 ID로 다시 연결합니다. 동일한 사람의 ID가 장시간 항상 보존된다는 보장은 없습니다.
- 세 경로 모두 회의별 전역 ID 저장 한도는 24개입니다. 참조 화자 수만큼 ID를 만들지 않습니다. Spatial과 Acoustic은 기존 중심과 다른 후보가 여러 번 일관되게 관측돼야 새 ID를 등록합니다. 이 두 경로는 청크당 주 화자 한 명을 고르므로 겹침과 짧은 맞장구를 놓칠 수 있습니다.
- 별도 학습은 하지 않습니다. 세 경로의 단어는 같은 Nemotron 영문 스트리밍 ASR에서 옵니다. 단어 조각이 처음 출력될 때 약 400 ms의 출력 지연을 가정해 과거 활동으로 화자를 배정합니다. 근거가 없으면 UNK입니다. 경로별 S1이 동일 인물을 뜻하지는 않습니다.

## 확인할 수치

매 1분 최근 ID별 단어 수와 UNK를 확인합니다. 한 ID에 집중되면 점검 문구가 출력됩니다. 실제 한 명의 긴 발화도 가능하므로 강제 분할하지 않습니다. 종료 시 발화 활동 ID 수, 단어를 받은 ID 수, 최다 ID 비율, 처리 지연을 출력합니다. Multi-Talker-SD는 DER과 오류 구성도 출력합니다. DER는 겹침을 포함한 10 ms 격자로 계산하고 경계 허용 오차를 두지 않습니다. 정답 RTTM은 추론 종료 후에만 읽습니다. 원문 대조용 텍스트가 없어 WER와 cpWER는 출력하지 않습니다.

첫 회의 초반은 개발용 진단에 사용했습니다. 전체 세션의 정확도나 실시간 처리 성능은 보장하지 않습니다. 출처와 배포 조건은 [SOURCES.md](licenses/SOURCES.md)를 참고하세요.
