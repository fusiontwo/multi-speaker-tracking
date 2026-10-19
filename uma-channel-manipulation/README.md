# UMA16 — 코드로 채널을 선택하는 독립 녹음기

[config.py](config.py)의 채널별 `True` / `False`를 수정하고 **`umastart`**를 실행하면 됩니다. 마이크 스위치 설정, 입력 0 dB 적용, 녹음, 채널별 저장 및 검증까지 연결되어 있습니다. QasHCtl을 사용할 필요가 없습니다.

`uma-16-ubuntu`의 검증된 PCM 녹음·저장·백그라운드 제어 코드를 이 폴더로 가져와 모듈별로 분리했습니다. 다른 프로젝트의 Python 파일을 import하거나 실행하지 않습니다. 이 폴더만 복사해 설치할 수 있으며 상태·로그도 자체 `.uma/`에 보관합니다.

## 바로 사용하기

현재 PC에는 명령 5개를 설치했습니다. `config.py`를 저장한 다음 어느 폴더에서든 실행할 수 있습니다.

```bash
umadevices                      # 설정에서 선택한 번호와 현재 장치 상태 조회
umastart                        # 설정 적용 후 백그라운드 녹음 시작
umastatus                       # 녹음 상태·채널·경로·입력 레벨
umastop                         # 녹음 종료 → WAV 저장 → 모든 샘플 검증까지 대기
umaplay "세션 폴더"              # 첫 활성 채널을 추가 증폭 없이 재생
```

| 기존 명령 | 이 프로젝트의 명령 |
|---|---|
| `arrdevices` | `umadevices` |
| `arrstart` | `umastart` |
| `arrstatus` | `umastatus` |
| `arrstop` | `umastop` |
| `arrplay` | `umaplay` |

기본 녹음 형식은 **16 kHz · 16채널 raw · PCM32**입니다. `umastart`는 실제 입력을 받아 저장하기 시작한 뒤 성공을 알립니다. 터미널을 닫아도 녹음은 계속되며 `umastop`으로 마감합니다. 녹음이 끝나면 선택한 장치 설정은 그대로 유지되고 다음 `umastart`가 새 설정을 적용합니다.

## 채널 설정

`config.py`의 **1~16은 첨부 도식의 실제 마이크 번호**입니다. `True`인 번호만 켜고 해당 모노 파일을 저장합니다. 기본값은 안쪽 네 마이크 **3·5·12·14**입니다.

```text
  8 ── 7 ── 10 ── 9
  │    │     │    │
  6 ── 5 ── 12 ── 11
  │    │     │    │
  4 ── 3 ── 14 ── 13
  │    │     │    │
  2 ── 1 ── 16 ── 15
```

예를 들어 바깥 네 모서리 **2·8·9·15**로 바꾸려면 다음과 같이 지정합니다.

```python
CHANNEL_ENABLED = {
    1: False, 2: True,  3: False, 4: False,
    5: False, 6: False, 7: False, 8: True,
    9: True, 10: False, 11: False, 12: False,
    13: False, 14: False, 15: True, 16: False,
}
```

번호는 1~16을 모두 유지하고 값에는 `True` / `False`만 사용하세요. 빠진 번호, 중복 번호, `0`/`1`, 문자열 `"True"`, 전부 `False`인 설정은 시작 전에 오류로 표시합니다. 설정은 딕셔너리 리터럴로 읽으며 다른 Python 구문은 실행하지 않습니다.

**설정 파일 수정은 다음 녹음부터 적용됩니다.** 시작할 때 설정 내용을 고정해 백그라운드 프로세스에 전달하고, 원문·SHA-256·True/False 목록을 세션에 보관합니다. 현재 녹음 중 파일을 수정하거나 삭제해도 진행 중인 채널 선택은 바뀌지 않습니다. `umastop`, `umastatus`, `umaplay`는 현재 설정 파일의 유효성에 의존하지 않습니다.

`umadevices`는 조회만 합니다. 장치 설정을 실제로 적용하는 명령은 `umastart`와 전경 녹음 `record`입니다.

## 옵션

```bash
umastart --label meeting                   # 세션 이름에 라벨 추가
umastart --seconds 30                      # 30초 뒤 자동 종료·저장
umastart --rate 48000                      # 48 kHz
umastart UMA16v2                           # 장치 ID 지정
umastart 3                                # umadevices에 표시된 ALSA 카드 번호
umastart --card UMA16v2                    # --device도 같은 의미
umastart --output /원하는/저장/경로
umastart --config /경로/다른_설정.py         # 같은 형식의 별도 채널 설정
umadevices --config /경로/다른_설정.py
umastatus --json
umaplay "세션 폴더" --channel 12
umaplay "세션 폴더" --start 3 --seconds 5
umaplay "세션 폴더" --check                 # 소리 없이 파일·구간 검사
```

기본 `config.py`는 현재 작업 디렉터리가 아닌 **이 프로젝트 안의 파일**입니다. 상대 `--config` 및 `--output` 경로는 명령을 실행한 위치를 기준으로 해석합니다.

## 저장과 검증

기본 저장 경로는 기존 녹음기와 동일한 `~/MeetingRecordings_yereum/recordings/`입니다. 세션 이름이 겹치면 접미사를 붙여 새 폴더를 만들며 기존 녹음을 덮어쓰지 않습니다. 출력 경로만 같을 뿐 `arr*`와 `uma*`의 프로세스·상태·종료 명령은 독립적입니다.

기본 설정으로 녹음한 세션의 구성입니다.

```text
20261019_160000_meeting/
├── raw/
│   └── 20261019_160000_meeting_raw_16ch_16000Hz_PCM32.wav
├── multi-array/
│   ├── 20261019_160000_meeting_channel_03_16000Hz_PCM32.wav
│   ├── 20261019_160000_meeting_channel_05_16000Hz_PCM32.wav
│   ├── 20261019_160000_meeting_channel_12_16000Hz_PCM32.wav
│   └── 20261019_160000_meeting_channel_14_16000Hz_PCM32.wav
├── metadata.json
├── report.txt
└── capture.log
```

- raw는 장치가 전달한 16채널 전체를 보존합니다. 꺼진 입력의 소리를 별도로 복구해 두는 기능은 아닙니다.
- 모노 파일은 `True`인 번호만 저장하고, 번호를 1~N으로 다시 붙이지 않습니다.
- 샘플은 바이트 단위로 분리합니다. 입력/raw SHA-256과 raw/모노의 모든 샘플을 대조합니다.
- `metadata.json`의 `channel_config`에 설정 파일 경로·원문·해시·전체 True/False 목록, `active_channels`에 실제 저장 번호를 남깁니다. 설정 적용 전과 녹음 전후의 믹서 상태도 기록합니다.
- 입력은 마스터를 켜고 모든 채널과 마스터를 **0 dB**로 맞춥니다. 소프트웨어 증폭·정규화·AGC·채널 합산·리샘플링은 하지 않습니다.
- 단일 RIFF WAV 한도에서 자동 종료합니다. 약 16 kHz 69.9분, 48 kHz 23.3분이며 raw가 16채널이므로 활성 마이크 수와 무관합니다.

세션 재검증과 전경 실행도 가능합니다.

```bash
python3 uma.py verify "세션 폴더"
python3 uma.py record --seconds 10
python3 uma.py record --seconds 0          # Ctrl+C 또는 umastop으로 종료
python3 -m uma_recorder start              # umastart와 동일
```

## 실행 보호와 오류 확인

중복 `umastart`는 설정을 변경하기 전에 차단합니다. 프로젝트를 다른 위치로 복사해 동시에 실행하는 경우도 사용자별 장치 잠금을 공유합니다. 이미 다른 앱이 UMA16 입력을 열고 있으면 장치 스위치를 바꾸지 않고 중단합니다. 기존 `arrstart` 등 다른 녹음 앱과 동시에 시작하지 마세요.

설정 적용이 실패하면 이전 스위치·음량을 복원하고 장치 응답으로 확인합니다. 녹음 중 다른 앱에서 믹서를 바꾸면 입력 시작·종료 시 비교해 오류로 보고하며, 이미 받은 raw와 시작 시 선택한 모노 파일은 보존합니다. 믹서 변화를 연속 감시하는 방식은 아닙니다.

상태는 `umastatus`, 시작 실패 상세는 `.uma/recorder_process.log`, 녹음 이후 문제는 세션의 `metadata.json`과 `capture.log`에서 확인하세요. `umastop`은 WAV 저장·검증이 끝날 때까지 기다립니다.

## 설치와 코드 구성

Ubuntu, Python 3.10 이상과 `alsa-utils`만 필요합니다. pip 패키지와 QasHCtl은 필요하지 않습니다.

```bash
sudo apt install python3 alsa-utils
cd /경로/uma-channel-manipulation
bash install_commands.sh
```

설치기는 `~/.local/bin/uma*` 링크 5개만 등록하고 같은 이름의 다른 파일을 덮어쓰지 않습니다. PATH에 없다면 `export PATH="$HOME/.local/bin:$PATH"`를 셸 설정에 추가하세요. 설치 없이 `./umastart` 등으로도 실행할 수 있습니다.

| 파일 | 역할 |
|---|---|
| `config.py` | 사용자가 수정하는 16개 True/False 설정 |
| `uma.py`, `uma_recorder/cli.py` | 명령 파싱과 실행 연결 |
| `uma_recorder/config.py` | 설정 검증 및 세션 스냅샷 |
| `uma_recorder/alsa.py` | 장치 탐색·배타 제어·믹서 설정·실패 시 복원 |
| `uma_recorder/capture.py` | ALSA 입력 스트림 수신과 세션 마감 |
| `uma_recorder/audio.py` | 원본/모노 WAV·샘플 검증·레벨·재생 |
| `uma_recorder/control.py` | 백그라운드 실행·중복 차단·상태·정상 종료 |
| `uma_recorder/common.py` | 공통 상수와 원자적 JSON 저장 |
| `tests/` | 장치 없이 실행하는 회귀 테스트 |

```bash
python3 -m unittest discover -s tests -v
```

**51개 자동 테스트**로 기존 샘플 보존·생명주기 동작과 설정 검증, 1/16번 경계, 3·5·12·14번 분리, 설정 적용 실패와 복원, 사용 중인 장치 보호, 설정 스냅샷을 확인했습니다.

2026-10-19 실제 UMA16v2에서도 `/tmp`에서 설치된 명령을 실행해 **1·16번 → 기본 3·5·12·14번** 변경과 `umastart → umastatus → umastop → verify → umaplay --check`를 확인했습니다. 각 세션은 16 kHz에서 14,000 samples(0.875초)였고 raw/모노 전체 샘플과 입력/raw 해시가 일치했습니다. 녹음 중 설정 파일 변경 및 두 번째 시작 시도가 현재 채널을 바꾸지 않는 것도 확인했습니다. 로컬 결과는 `.uma/validation/results.json`에 있습니다. 이 실장 검증은 16 kHz의 짧은 녹음으로 수행했습니다.
