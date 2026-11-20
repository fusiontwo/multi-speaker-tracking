# 다채널 음성 데이터셋 준비와 로딩

AMI에 더해 LibriCSS, NOTSOFAR, REALMAN, MCoRec의 설정·다운로드·manifest 준비·PyTorch
로더를 제공합니다. 원본 채널 순서와 샘플레이트를 보존하며 자동 정규화·리샘플링은 하지 않습니다.

| 데이터셋 | 설정 | 다운로드 범위와 상태 정책 | 로딩 |
|---|---|---|---|
| LibriCSS | `configs/libricss.yaml` | 공식 원본 60개 회의. 기존 로컬 원본이 있으면 재사용 | 7채널, session 0은 dev, 1–9는 test, train 없음 |
| NOTSOFAR | `configs/notsofar.yaml` | 현재 공개 회의 원본 train/dev1/eval-full, 약 87.52 GiB | 회의별 `mc_*` 장치의 ch0–ch6, 발화·단어 전사 |
| REALMAN | `configs/realman.yaml` | **사용자 요청으로 다운로드 비활성화**. 전체 배포 약 756.09 GiB | 32채널, 원래 샘플레이트, channel-0 direct-path 정답, 위치 CSV |
| MCoRec | `configs/mcorec.yaml` | 접근 승인 필요. train/dev/eval 원본 ZIP 6개와 README, 약 162.31 GiB | 카메라 음성 첫 채널, VTT, 화자별 대화 그룹 |

NOTSOFAR는 `240825.1_train`, `240825.1_dev1`, `240825.1_eval_full_with_GT`를 사용합니다.
공개 회의 데이터의 모든 원본 장치 파일을 내려받고, 로더는 7채널 장치를 선택합니다.
합성 학습 데이터, 구버전, baseline 모델은 이 다운로드 범위에 포함하지 않습니다.
MCoRec의 `processed/`는 원본에서 파생된 학습용 중복 자료여서 기본 다운로드에서 제외합니다.
두 데이터셋 모두 공식 분할을 유지하며, 새 train/dev/test를 임의로 만들지 않습니다.

## 공통 실행

```bash
conda activate own
cd /home/yereum/proj/multi-speaker/own
# 기존 환경에는 다운로드 의존성을 추가합니다.
python -m pip install 'huggingface-hub>=0.34,<2' 'gdown>=5,<6' 'rarfile>=4.2,<5'

python scripts/download_data.py --all --plan
python scripts/download_data.py --config configs/libricss.yaml --prepare
python scripts/download_data.py --config configs/notsofar.yaml --prepare
python scripts/download_data.py --config configs/mcorec.yaml --prepare

python scripts/prepare_data.py --config configs/notsofar.yaml
python scripts/check_data.py --config configs/notsofar.yaml
```

`--all`은 `download.enabled: true`인 데이터셋만 다운로드합니다. REALMAN을 나중에
다운로드하려면 충분한 공간을 확보한 뒤 YAML의 `enabled`를 직접 변경합니다.
MCoRec은 [공식 페이지](https://huggingface.co/datasets/MCoRecChallenge/MCoRec)에서 접근 승인을
받고 이 PC에서 `hf auth login` 또는 `HF_TOKEN` 환경변수를 설정해야 합니다. 토큰은
설정파일·로그에 저장하지 않습니다. `ffmpeg`는 MCoRec 음성 추출에 필요하고, REALMAN
RAR 압축 해제에는 `unrar`, `bsdtar` 또는 `7z` 중 `rarfile`이 지원하는 도구가 필요합니다.
`environment.yml`에는 FFmpeg와 libarchive를 포함했습니다.

`--prepare`는 다운로드 성공 후 manifest 준비와 실제 음성 창 검증을 자동으로 이어갑니다.
모든 단계가 완료되면 `data/<name>/setup_status.json`의 `status`가 `complete`가 됩니다.
다운로드만 완료된 상태와 로더까지 검증된 상태를 구분해 확인할 수 있습니다.

이 PC의 NOTSOFAR 다운로드는 `own-notsofar-download.service`라는 일회성 사용자
서비스로 실행합니다. 터미널/대화를 닫아도 계속되며, 재부팅 후에는 위 명령을 다시 실행합니다.

```bash
systemctl --user status own-notsofar-download.service
tail -f data/notsofar/download.log
cat data/notsofar/setup_status.json
```

같은 데이터셋에 다운로드 명령을 중복 실행하면 파일 잠금으로 거부합니다.
중단이 필요하면 `systemctl --user stop own-notsofar-download.service`를 사용합니다.

각 명령의 `--config` 경로는 명령 실행 위치 기준이고, YAML 내부 데이터 경로는
**그 YAML 파일의 디렉토리 기준**입니다. 설정을 바꿔 외장 Linux 저장소를 사용할 수 있습니다.

```text
data/
  libricss/     # raw/for_release, manifests, download_status.json
  notsofar/     # raw/benchmark-datasets, manifests, receipts, download_status.json
  realman/     # raw/train|val|test, manifests (현재 다운로드 비활성화)
  mcorec/      # raw/train|dev|eval, manifests, receipts, download_status.json
```

Hugging Face 소스는 YAML의 commit SHA로 고정합니다. 파일 목록·원본 크기는
`remote_inventory*.json*`, 완료한 파일/압축해제 내역은 `receipts/`, 실제 진행 상태는
`download_status.json`에 기록합니다. `planned`, `running`, `complete`, `blocked_access`,
`failed`를 구분합니다. 디스크 공간은 압축파일과 해제 후 크기를 각각 검사하고 기본 10 GiB를
남깁니다. HTTP 부분 파일은 `.part`로 이어받으며, 서버가 Range를 무시하면 처음부터 다시
씁니다. 저장 전에 공식 SHA-256 또는 Git blob digest를 확인합니다.

ZIP/RAR는 경로 이탈과 심볼릭 링크를 거부하고 각 파일을 검증하면서 해제합니다.
기본값 `keep_archives: false`는 해제 완료 receipt를 저장한 뒤 **해당 다운로드 압축파일만**
지웁니다. 재실행할 때 해제된 파일의 존재·크기를 확인해 중복 다운로드를 줄입니다.
이미 완료한 파일은 receipt의 크기·수정시각으로 확인하며, 외부에서 데이터를 수정했다면
해당 receipt를 제거해 원본 체크섬 검증을 다시 실행하세요.

LibriCSS는 로컬 원본을 발견하면 `own/data/libricss/raw/for_release`에 하드링크로 재사용합니다.
같은 디스크에서는 음성 용량을 중복 소비하지 않고, 기존 경로가 제거되어도 own의 파일은
남습니다. **하드링크된 원본 파일은 읽기 전용으로 취급**하고 변환 결과는 별도 경로에 쓰세요.

## 공통 Python API

```python
from src.dataloaders import MultichannelDataset, create_multichannel_dataloader

dataset = MultichannelDataset.from_config("configs/libricss.yaml", split="test")
sample = dataset[0]
print(sample["audio"].shape)       # [7, 80000]: 16 kHz, 5 seconds
print(sample["segments"])         # window-relative start/end and speaker
print(sample["metadata"])

loader = create_multichannel_dataloader("configs/libricss.yaml", split="test")
batch = next(iter(loader))
print(batch["audio"].shape)        # [B, C, T_max]
print(batch["audio_mask"].shape)   # [B, T_max], True = real samples
```

`channel_ids`는 물리 채널 번호이며, `dataset.channels: [0, 3, 6]`처럼 선택할 수 있습니다.
`sources`는 REALMAN의 실제 direct-path 정답이 있을 때 `[1,T]`이고, 배치에서는 `[B,1,T]`입니다.
LibriCSS의 playback reference, NOTSOFAR의 close-talk, MCoRec의 ego 음성을 자동으로
샘플 정렬된 분리 정답으로 취급하지 않으므로 이 데이터셋의 `sources`는 `None`입니다.
REALMAN 학습 원본에 잡음을 합성하는 augmentation은 이 로더가 자동 적용하지 않습니다.

발화·단어의 `start`/`end`는 현재 창의 시작을 기준으로 clipping한 초 단위입니다.
`start_sample`은 원본 녹음 기준입니다. `metadata`는 원본 녹음 기준이며 REALMAN의
`location.original` CSV 행과 10 Hz 위치 시퀀스, NOTSOFAR의 장치·회의 경로,
MCoRec의 `conversation_groups`와 원본 metadata 경로를 보존합니다.
전사 구간은 프레임별 VAD 정답과 같지 않습니다. 서로 다른 채널 구성/샘플레이트는
한 배치에 섞을 수 없습니다. MCoRec 영상 자체는 텐서로 디코딩하지 않고 파일 경로로 제공합니다.

```bash
python -m unittest discover -s tests -v
```

합성 WAV/FLAC·JSON·CSV·VTT fixture로 채널 순서, 겹침, 시간 clipping, native rate,
direct-path 정답, 공식 분할, padding, 체크섬, HTTP 이어받기, 압축 경로 검증을 테스트합니다.
`check_data.py`는 실제 준비된 각 분할의 처음/마지막 창을 디코딩합니다.

공식 배포처: [LibriCSS](https://github.com/chenzhuo1011/libri_css),
[NOTSOFAR](https://github.com/microsoft/NOTSOFAR1-Challenge),
[REALMAN](https://github.com/Audio-WestlakeU/RealMAN),
[MCoRec](https://huggingface.co/datasets/MCoRecChallenge/MCoRec).

## 기존 AMI 로더

AMI Meeting Corpus의 배열 녹음과 XML annotation을 준비하고, 필요한 시간 구간을
PyTorch 텐서로 읽습니다. Lhotse를 설치하거나 호출하지 않습니다.

## 환경과 실행

```bash
cd /home/yereum/proj/multi-speaker/own
conda env create -f environment.yml
conda activate own
python scripts/prepare_data.py
```

이미 `own` 환경이 있으면 `conda activate own`부터 실행합니다. 현재 환경은 데이터 로딩
검증용 CPU PyTorch를 사용합니다. GPU 학습을 추가할 때 해당 환경의 PyTorch 빌드를
선택하면 됩니다. 데이터 준비 명령은 로컬 파일만 읽으며 다운로드하지 않습니다.

실행 옵션 없이 `configs/ami.yaml`을 읽습니다. 설정 변경은 이 파일에서 합니다.
설정의 상대 경로는 **YAML 파일의 디렉터리** 기준입니다. 다른 디렉터리에서 실행해도
같은 파일을 읽습니다. `configs/ami.yaml`의 `data_dir`와 `annotations_dir`를 수정하면
다른 위치의 AMI도 사용할 수 있습니다.

현재 로컬 데이터 `ES2004a`는 공식 **test** 회의입니다. train/dev manifest가 비어 있는
것은 정상이며, 학습하려면 공식 train 회의를 추가해야 합니다. 회의를 임의로 다른
분할로 이동시키지 않습니다. `prepare_summary.json`에 분할별 누락 회의를 기록합니다.

## 코드 구조와 읽는 순서

```text
configs/ami.yaml
scripts/prepare_data.py
src/dataloaders/
  __init__.py
  ami/
    __init__.py
    prepare.py       # prepare_ami: validate WAVs, parse XML, split and save
    manifest.py      # Local data structures, JSONL serialization and validation
    splits.py        # MEETINGS / PARTITIONS from the original recipe
    dataset.py       # AMIDataset: read waveform windows on demand
    collate.py       # Pad audio and assemble batches
tests/test_ami.py
```

1. `prepare_data.py`는 설정을 읽고 `prepare_ami()`를 호출합니다.
2. `prepare.py`는 선택한 마이크 파일을 찾고 모든 채널의 길이·샘플레이트를 확인합니다.
   `prepare_audio_grouped()`가 같은 회의의 채널을 하나의 `Recording`에 묶습니다.
3. `parse_ami_annotations()`는 `meetings.xml`의 화자 매핑, `segments/`의 발화 구간,
   `words/`의 단어 타임스탬프를 연결합니다. 필요한 회의의 XML만 해석하며, annotation
   ZIP도 압축을 풀지 않고 읽을 수 있습니다.
4. `prepare_supervision_other()`는 배열 전체에 annotation을 연결하고,
   `fix_manifests()`와 `validate_recordings_and_supervisions()`가 시간·채널을 검사합니다.
   원본 녹음 밖의 annotation은 잘라내거나 제외하며 경고를 남깁니다.
5. `PARTITIONS`로 회의 단위 train/dev/test를 나누고 manifest를 저장합니다.
6. `AMIDataset.__init__()`는 manifest와 구간 인덱스만 읽습니다.
   `__getitem__()`이 호출될 때 각 채널의 동일한 샘플 구간을 읽습니다.
7. `collate_ami()`가 가변 길이 구간을 padding하고 유효 샘플 마스크를 만듭니다.

`Recording`은 녹음 파일의 경로·채널·길이 정보이고 `SupervisionSegment`는
화자·시간·전사 정보입니다. `AudioSource`의 source는 **마이크 입력 파일**이며,
화자별 분리 정답 음성을 의미하지 않습니다. `RecordingSet`/`SupervisionSet`은
ID 조회, 반복, 필터링, JSONL 저장·읽기를 지원하는 로컬 구현입니다. Lhotse의 전체
API를 복제한 것은 아니며 이 AMI 파이프라인에 필요한 연산을 구현했습니다.

## 설정과 채널 순서

- `mic: mdm`, `arrays: [Array1]`, `channels: [1, ..., 8]`: Array1 8채널.
- `arrays: [Array1, Array2]`: 두 배열의 선택 채널을 모두 읽습니다.
- `channels: [3, 5]`: 선택한 배열마다 물리 채널 3, 5만 사용합니다.
- `partition`: `full-corpus`, `scenario-only`, `full-corpus-asr` 중 비교 실험에 맞춰 고정합니다.
- `meeting_ids: null`: 로컬에서 발견한 모든 회의를 처리합니다. 목록을 지정하면 해당
  회의만 사용하며 요청한 회의가 없을 때 오류를 냅니다.
- `chunk_duration`은 음성 구간 길이, `chunk_shift`는 시작 간격(초)입니다.
  간격은 길이 이하여야 하며, 마지막을 덮은 뒤 불필요한 짧은 창을 더 만들지 않습니다.
- `dataset.drop_last`는 짧은 마지막 **음성 구간**, `loader.drop_last`는 작은 마지막
  **배치**를 버릴지 결정하는 서로 다른 설정입니다.
- `max_words_per_segment`는 annotation의 단어 수 제한입니다. 음성 구간 길이와
  관계없으며, 지정하면 문장부호가 없어도 제한을 적용합니다.

반환 채널 순서는 설정 목록의 나열 순서와 관계없이 **Array1 → Array2, 채널 번호 오름차순**입니다.
`channel_ids`는 Array1의 01–08이 0–7, Array2의 01–08이 8–15입니다. 일부 채널을
선택해도 물리적 ID를 유지합니다. `channel_names`와 WAV 경로도 함께 보존합니다.
채널 누락, 중복 파일, 길이 불일치, 16 kHz가 아닌 입력은 오류입니다. 채널 평균,
개별 정규화, 시간 정렬 보정, 리샘플링을 자동 적용하지 않습니다. 어레이의 실제
마이크 좌표는 별도로 정의해야 하며 이 로더가 좌표나 DOA 정답을 생성하지 않습니다.

`ihm`, `ihm-mix`, `sdm`, `mdm8-bf` 파일 준비도 지원하지만 기본값은 원본 배열 `mdm`입니다.
`mdm8-bf`는 빔포밍된 파일을 읽는 설정이며 원본 배열의 8채널이 아닙니다.

## Python에서 사용

`own/` 디렉터리에서:

```python
from src.dataloaders.ami import AMIDataset, create_dataloader

dataset = AMIDataset.from_config("configs/ami.yaml", split="test")
sample = dataset[0]
print(sample["audio"].shape)       # [8, 80000]: default 5-second window at 16 kHz
print(sample["channel_names"])
print(sample["segments"])

loader = create_dataloader("configs/ami.yaml", split="test")
for batch in loader:
    audio = batch["audio"]        # [B, 8, T_max], torch.float32
    mask = batch["audio_mask"]    # [B, T_max], real audio=True, padding=False
    lengths = batch["num_samples"]
    break
```

직접 `torch.utils.data.DataLoader`를 만들 때는 `collate_fn=collate_ami`를 전달합니다.
`num_workers`를 늘려 병렬로 읽을 수 있으며, 시간 순서가 필요한 추적 평가에서는
`shuffle: false`를 유지합니다. 한 배치의 샘플레이트와 채널 구성이 다르면 오류를 냅니다.
새 회의가 시작되면 `recording_id`를 보고 추적 상태를 초기화하세요.

샘플 필드:

| 필드 | 의미 |
|---|---|
| `audio` | 원래 진폭을 보존한 float32 `[C, T]` |
| `sample_rate` | 샘플레이트 |
| `recording_id`, `start_sample` | 원본 회의와 구간 시작 샘플 |
| `num_samples` | 실제 길이; 샘플 단계에서는 padding하지 않음 |
| `channel_ids`, `channel_names` | 텐서 채널 순서와 대응하는 물리 채널 |
| `speaker_ids` | 해당 회의의 안정적인 전역 화자 ID 목록 |
| `segments` | 구간과 겹치는 모든 화자의 annotation; 동시 발화 유지 |
| `sources` | `None`; clean separation target을 임의로 만들지 않음 |

manifest의 시간은 원본 회의 기준입니다. Dataset의 `segments`와 `words`에 들어가는
`start`/`end`는 **현재 구간 시작 기준 초 단위**이며 구간 경계로 잘립니다.
원본 시간은 `start_sample / sample_rate`를 더해 복원할 수 있습니다.
경계에서 잘린 단어도 겹치는 부분의 annotation으로 반환하므로, 반환 텍스트는 별도의
정밀 전사 평가 프로토콜을 대신하지 않습니다.

발화 구간은 단어 전사에 기반합니다. 중간 침묵이 포함될 수 있고, 웃음·기침 등
전사되지 않은 소리는 제외됩니다. 이를 프레임별 VAD 정답 또는 깨끗한 분리 파형
정답으로 해석하지 마세요. 화자 활동 학습을 추가할 때 라벨 정의를 먼저 정해야 합니다.

## 생성 파일

`data/manifests/ami/array1/`에 다음을 생성합니다.

```text
ami-mdm_recordings_train.jsonl.gz
ami-mdm_supervisions_train.jsonl.gz
ami-mdm_recordings_dev.jsonl.gz
ami-mdm_supervisions_dev.jsonl.gz
ami-mdm_recordings_test.jsonl.gz
ami-mdm_supervisions_test.jsonl.gz
prepare_summary.json
prepare_config.yaml
```

WAV 자체는 복사·변환하지 않습니다. manifest에는 로컬 절대 경로가 들어가므로,
데이터를 이동하면 설정을 수정하고 다시 준비하세요. 생성 파일은 Git에서 제외했습니다.

선택적으로 `src.dataloaders.ami.prepare.download_ami()`를 직접 호출하면 다운로드할
수 있습니다. 다운로드 함수는 별도이며 준비/학습 명령이 자동 실행하지 않습니다.
실제 원격 서버 다운로드는 로컬 데이터 테스트에 포함하지 않습니다.

## 테스트

```bash
conda activate own
cd /home/yereum/proj/multi-speaker/own
python -m unittest discover -s tests -v
python scripts/prepare_data.py
```

인공 WAV/XML로 채널 ID, 중첩 annotation과 단어 clipping, padding, 공식 분할,
ZIP 읽기, 구간별 파형 보존, 오류 처리, CLI를 검증합니다.

## 출처

AMI 분할 목록과 준비 흐름은 [Lhotse AMI recipe](https://github.com/lhotse-speech/lhotse/blob/master/lhotse/recipes/ami.py)
및 사용자가 제공한 해당 코드 스냅샷을 참고했습니다. 텍스트 정규화는
[Lhotse recipe utilities](https://github.com/lhotse-speech/lhotse/blob/master/lhotse/recipes/utils.py)를
참고했습니다. 자료구조·검증·로딩은 이 프로젝트의 로컬 구현입니다.
Apache-2.0 라이선스 사본은 `licenses/Lhotse-Apache-2.0.txt`에 있습니다.
