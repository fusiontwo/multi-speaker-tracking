# UMA16 우분투 녹음기 — arr 명령

Windows ZIP의 시작·종료·상태·재생 흐름과 세션/파일명 규칙을 적용했습니다. **녹음과 자체 재생 모두 추가 게인 0 dB(1배)**입니다. 기본값은 우분투에서 실제 확인한 **16 kHz / 16채널 / PCM32**입니다.

## 사용할 명령

이 PC에는 `~/.local/bin`에 아래 명령이 등록되어 있으므로 어느 폴더에서든 실행할 수 있습니다.

| 명령 | 동작 |
|---|---|
| `arrdevices` | 장치 번호·ID와 마스터/16개 입력의 0 dB·unmute 확인 |
| `arrstart` | 기본 16 kHz로 백그라운드 녹음 시작 |
| `arrstatus` | 녹음 상태, 수신 길이, 저장 경로, 최근 입력 레벨 확인 |
| `arrstop` | 녹음 종료 후 원본 1개 + 모노 16개 저장·검증까지 대기 |
| `arrplay "세션 폴더 또는 WAV 경로"` | CH1을 추가 증폭 없이 재생 |

```bash
arrdevices
arrstart
arrstatus
arrstop
```

`arrstart`는 실제 입력 샘플을 받고 저장한 뒤 시작 성공을 표시합니다. 터미널을 닫아도 백그라운드 녹음은 계속되며 다른 터미널에서 `arrstop`으로 끝낼 수 있습니다. `arrstop`의 **저장 완료** 메시지까지 기다리세요. 이미 녹음 또는 파일 분리·검증 중이면 두 번째 시작을 차단합니다. 컴퓨터 재부팅·로그아웃 시 프로세스 유지까지 보장하는 시스템 서비스는 아닙니다.

기본 녹음은 `arrstop`으로 종료하지만 **단일 WAV 크기 한도**에서 자동 마감합니다. 16 kHz에서 약 69.9분, 48 kHz에서 약 23.3분입니다. Windows처럼 파일을 여러 part로 회전시키지 않고, 요청한 **원본 1개 + 모노 16개** 구성을 유지합니다.

```bash
arrstart --label meeting          # 폴더·파일명에 설명 추가
arrstart --rate 48000             # 48 kHz
arrstart --seconds 30             # 30초 뒤 자동 종료·저장
arrstart UMA16v2                  # 장치 ID 지정
arrstart 3                       # arrdevices에 표시된 ALSA 카드 번호
arrstart --card UMA16v2           # --device도 같은 의미
arrstart --countdown 3            # 3초 후 시작
arrstart --output /home/yereum/recordings --label meeting
arrstatus --json                  # 자동화용 JSON
arrdevices --verbose             # USB 스트림·믹서 상세 정보
```

위 `arrstart` 예시는 하나를 선택해 실행합니다. 현재 PC에서 UMA16v2는 카드 3이지만 재연결 후 번호가 달라질 수 있습니다. Windows ASIO 번호가 아닌 **ALSA 카드 번호/ID**를 사용하세요. 기본값을 명시하려면 `arrstart --rate 16000 --seconds 0`입니다.

## 저장 경로와 파일명

기본 저장 경로는 현재 터미널의 폴더와 관계없이 다음과 같습니다.

```text
/home/yereum/MeetingRecordings_yereum/recordings/
```

Windows ZIP의 `C:\Users\SERA_Lab_Mini_PC\MeetingRecordings_yereum\recordings`에 대응하는 우분투 사용자 홈 경로입니다. 기존 프로젝트 내부 `uma-16-ubuntu/recordings`의 녹음은 이동하지 않습니다. `--output`으로 다른 위치를 지정할 수 있습니다.

ZIP과 동일하게 세션 폴더는 현지 시각 **`YYYYMMDD_HHMMSS`**로 만들고, `--label meeting`이면 `_meeting`을 붙입니다. 같은 이름이 이미 있으면 `_02`, `_03` 순으로 추가해 기존 녹음을 보존합니다. 파일명 전체에 해당 세션 폴더 이름을 동일하게 사용합니다.

예: 라벨 없이 16 kHz로 녹음한 세션

```text
recordings/
└── 20261017_010000/
    ├── raw/
    │   └── 20261017_010000_raw_16ch_16000Hz_PCM32.wav
    ├── multi-array/
    │   ├── 20261017_010000_channel_01_16000Hz_PCM32.wav
    │   ├── 20261017_010000_channel_02_16000Hz_PCM32.wav
    │   ├── ...
    │   └── 20261017_010000_channel_16_16000Hz_PCM32.wav
    ├── metadata.json
    ├── report.txt
    └── capture.log
```

48 kHz면 파일명에도 `48000Hz`가 들어갑니다. `raw`는 헤더가 있는 16채널 WAV **1개**, `multi-array`는 같은 샘플과 길이의 모노 WAV **16개**입니다. 마이크를 합산하거나 채널 순서를 바꾸지 않습니다. 증폭한 별도 `playback` 사본은 만들지 않습니다.

Windows 파일명은 `PCM24`였지만 이 버전은 실제 저장 형식에 맞게 **`PCM32`**를 사용합니다. 장치가 ALSA에 전달하는 S32_LE 바이트를 그대로 보존하기 위해서입니다. PCM32 저장이 마이크의 실제 유효 해상도가 32비트라는 뜻은 아닙니다. 이번 수정 이전에 생성한 파일을 자동 이동·개명하지 않으며, 남아 있는 이전 형식의 세션도 재생할 수 있습니다.

`metadata.json`에는 장치·입력 설정 전후·샘플 수·채널별 레벨·파일 경로·검증 결과가 들어갑니다. `report.txt`는 사람이 읽는 레벨 보고서이며 `capture.log`는 실제 ALSA 설정과 오류 로그입니다. `metadata.json`의 `files.multichannel`, `files.individual`, `files.wav_count`도 Windows 버전처럼 제공합니다.

## 재생과 검증

`arrstop` 또는 `arrstatus`가 알려준 실제 세션 경로를 사용하세요. 아래 날짜는 구조를 설명하기 위한 예입니다.

```bash
arrplay "/home/yereum/MeetingRecordings_yereum/recordings/20261017_010000"
arrplay "/경로/세션" --channel 8
arrplay "/경로/세션" --start 3 --seconds 5
arrplay "/경로/세션" --check          # 소리 없이 구간·레벨만 확인
arrplay "/경로/세션" --gain-db 0      # 이 버전은 0 dB만 허용

# 원본과 16개 모노 파일의 모든 샘플을 다시 검증
python3 /home/yereum/proj/multi-speaker/uma-16-ubuntu/uma16.py verify "/경로/세션"
```

`arrplay`는 선택한 채널의 **샘플값·비트 깊이를 그대로 유지**해 좌우에 복제합니다. 임시 스테레오 WAV는 재생 종료 후 삭제합니다. 자동 증폭·정규화가 없으며 `--gain-db`에는 0만 허용합니다. 재생 중 `Ctrl+C`로 중지합니다. 스테레오 입력 파일에서도 기본 CH1을 선택합니다.

시스템 출력 볼륨·스피커·헤드폰 설정은 현재 값을 유지합니다. `wpctl get-volume @DEFAULT_AUDIO_SINK@`로 기본 출력 볼륨을 확인할 수 있습니다. 시스템이나 외부 플레이어의 별도 음량 보정까지 이 코드가 통제하지는 않습니다. 16채널 원본을 일반 음악 플레이어에서 열면 채널 지원·다운믹스 때문에 결과가 달라질 수 있어 `arrplay`나 채널별 WAV로 확인하세요.

## 무증폭과 샘플 보존

- `hw:CARD=UMA16v2,DEV=0`로 직접 녹음합니다. [ALSA 공식 문서](https://www.alsa-project.org/alsa-doc/alsa-lib/pcm_plugins.html)에 따르면 `hw`는 변환 없이 커널 드라이버와 통신합니다. 녹음은 데스크톱 사운드 서버를 거치지 않습니다.
- `arecord`의 리샘플링·채널 변환·포맷 변환·소프트웨어 볼륨을 비활성화하고 `--fatal-errors`를 사용합니다. 오류·overrun을 성공한 녹음으로 처리하지 않습니다.
- 녹음 전후 마이크 16개와 마스터가 모두 0 dB·unmute인지 읽어 검사합니다. 이 장치에서 입력 100%는 0 dB입니다. 믹서를 자동 변경하지 않습니다.
- 받은 바이트를 그대로 PCM32 WAV에 쓰고, 채널 분리는 바이트 복사로 처리합니다. 저장 후 원본 PCM의 SHA-256을 입력 스트림과 비교하고 16개 모노 파일의 모든 샘플을 대조합니다.
- RMS·피크는 진단 계산일 뿐 오디오에 적용하지 않습니다. `arrstatus`의 입력 레벨은 약 1초마다 갱신하는 최근 블록의 측정값입니다. 전체 녹음의 레벨은 종료 후 보고서에 기록합니다. AGC·노이즈 제거·빔포밍도 하지 않습니다.

이 보장은 **USB/ALSA로 받은 신호에 코드가 추가 증폭을 하지 않는다**는 뜻입니다. 기기·펌웨어 내부의 고정 처리나 스피커 증폭까지 검증한 것은 아닙니다. 믹서 설정도 시작·종료 시점의 스냅샷이며 외부의 중간 변경을 연속 감시하지 않습니다. 실제 목소리 시험에서는 사용자가 0 dB 재생으로 들린다고 확인했습니다. dBFS 수치는 음압(dB SPL)이나 명료도 점수가 아닙니다.

## 설치 및 기존 Python 명령

이 PC에는 설치를 완료했습니다. 다른 우분투에서는 다음을 실행하세요. pip 패키지는 필요 없습니다.

```bash
sudo apt install python3 alsa-utils
cd /프로젝트/경로/uma-16-ubuntu
bash install_commands.sh
```

설치기는 `~/.local/bin/arr*` 링크를 만들며 이름이 같은 다른 파일을 덮어쓰지 않습니다. `~/.local/bin`이 PATH에 없다면 설치기가 안내하는 줄을 셸 설정에 추가하세요. 현재 PC의 `~/.profile`에는 이미 등록되어 있습니다. 기존 `rstart` 등 시스템 명령은 변경하지 않습니다. `pw-play`가 있으면 `--volume 1.0`으로 재생하고, 없으면 `aplay`를 사용합니다.

기존 Python 실행 방식도 유지합니다.

```bash
cd /home/yereum/proj/multi-speaker/uma-16-ubuntu
python3 uma16.py record                 # 카운트다운 3초 + 10초 녹음
python3 uma16.py record --seconds 0     # Ctrl+C까지 전경 녹음
python3 uma16.py start                 # arrstart와 동일
python3 uma16.py status                # arrstatus와 동일
python3 uma16.py stop                  # arrstop과 동일
```

전경 녹음도 같은 잠금을 사용하며 `Ctrl+C` 또는 다른 터미널의 `arrstop`으로 마감할 수 있습니다.

## 오류 처리와 테스트

녹음 종료 후 채널 분리·검증 중에도 잠금을 유지합니다. 갑자기 종료된 프로세스의 오래된 PID를 사용해 다른 프로세스를 종료하지 않습니다. 상태·제어 파일과 시작 로그는 프로젝트의 `.uma16/`에 있습니다.

장치 사용 중 오류가 나면 UMA16을 사용하는 다른 녹음 앱을 종료한 뒤 재시도하세요. 입력이 0 dB/unmute가 아니면 해당 설정과 수정 명령을 표시합니다. 오류 세션은 `metadata.json`의 `status: error`와 로그로 확인할 수 있습니다. 장치를 열기 전 실패한 경우에는 `arrstatus`와 `.uma16/recorder_process.log`를 확인하세요. `kill -9`·전원 차단은 정상 저장을 보장하지 못합니다.

디스크에는 원본과 채널별 WAV를 합쳐 약 두 배의 공간이 필요합니다. 공간이 부족하면 중단하며, 완전히 가득 차면 채널 분리까지 완료되지 않을 수 있습니다.

```bash
python3 -m unittest -v test_uma16.py test_uma16_control.py
```

샘플 보존·파일명 충돌·구간 재생·실패 상태·중복 실행·종료 후 검증 대기 등을 포함한 25개 테스트가 통과했습니다. 실제 장치에서도 16/48 kHz, 백그라운드 시작·상태·종료, 시간 지정 종료, 동시에 시작한 두 명령 중 하나만 성공하는 것을 확인했습니다.
