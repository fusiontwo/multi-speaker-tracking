# UMA16 우분투 녹음기 — arr 명령

Windows ZIP의 시작·종료·상태·재생 흐름과 세션/파일명 규칙을 적용했습니다. **녹음과 자체 재생 모두 추가 게인 0 dB(1배)**입니다. 기본값은 우분투에서 실제 확인한 **16 kHz / 16채널 / PCM32**입니다.

**2026-10-19: QasHctl에서 켠 채널만 모노 WAV로 저장하도록 수정했습니다.** raw는 USB에서 받은 **16채널 WAV 1개**로 보존합니다. CH02·CH04만 켜면 `multi-array/`에는 `channel_02`, `channel_04` 두 파일만 생기고, 전체 WAV 수는 3개입니다. 꺼진 채널을 자동으로 켜거나 채널 번호를 재배정하지 않습니다.

**채널 번호 통일:** 이 PC의 QasHCtl을 **1부터 표시하는 버전**으로 설치했습니다. 화면의 `Ch. 3` = 첨부 도식의 3번 = `channel_03.wav`입니다. 스위치·음량 화면과 도움말에 같은 번호를 사용합니다.

## 사용할 명령

이 PC에는 `~/.local/bin`에 아래 명령이 등록되어 있으므로 어느 폴더에서든 실행할 수 있습니다.

| 명령 | 동작 |
|---|---|
| `arrdevices` | 장치 번호·ID, 켜진 채널 목록과 해당 입력/마스터의 0 dB 확인 |
| `arrstart` | 기본 16 kHz로 백그라운드 녹음 시작 |
| `arrstatus` | 녹음 상태, 수신 길이, 저장 경로, 최근 입력 레벨 확인 |
| `arrstop` | 녹음 종료 후 원본 1개 + 켜진 채널 N개 저장·검증까지 대기 |
| `arrplay "세션 폴더 또는 WAV 경로"` | 세션의 첫 활성 채널을 추가 증폭 없이 재생; WAV 직접 지정은 CH1 |

```bash
arrdevices
arrstart
arrstatus
arrstop
```

`arrstart`는 실제 입력 샘플을 받고 저장한 뒤 시작 성공을 표시합니다. 터미널을 닫아도 백그라운드 녹음은 계속되며 다른 터미널에서 `arrstop`으로 끝낼 수 있습니다. `arrstop`의 **저장 완료** 메시지까지 기다리세요. 이미 녹음 또는 파일 분리·검증 중이면 두 번째 시작을 차단합니다. 컴퓨터 재부팅·로그아웃 시 프로세스 유지까지 보장하는 시스템 서비스는 아닙니다.

기본 녹음은 `arrstop`으로 종료하지만 **단일 WAV 크기 한도**에서 자동 마감합니다. 16 kHz에서 약 69.9분, 48 kHz에서 약 23.3분입니다. Windows처럼 파일을 여러 part로 회전시키지 않고 **원본 1개 + 활성 모노 N개** 구성을 유지합니다. raw가 항상 16채널이므로 일부 마이크를 꺼도 이 시간 한도는 같습니다.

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

예: 16개를 모두 켜고 라벨 없이 16 kHz로 녹음한 세션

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

48 kHz면 파일명에도 `48000Hz`가 들어갑니다. `raw`는 헤더가 있는 16채널 WAV **1개**, `multi-array`는 시작 시 켜진 마이크의 모노 WAV **N개**입니다. 모노는 raw의 해당 물리 채널과 샘플·길이가 같습니다. 마이크를 합산하거나 원래 채널 번호를 바꾸지 않습니다. 증폭한 별도 `playback` 사본은 만들지 않습니다.

Windows 파일명은 `PCM24`였지만 이 버전은 실제 저장 형식에 맞게 **`PCM32`**를 사용합니다. 장치가 ALSA에 전달하는 S32_LE 바이트를 그대로 보존하기 위해서입니다. PCM32 저장이 마이크의 실제 유효 해상도가 32비트라는 뜻은 아닙니다. 이번 수정 이전에 생성한 파일을 자동 이동·개명하지 않으며, 남아 있는 이전 형식의 세션도 재생할 수 있습니다.

`metadata.json`에는 장치·입력 설정 전후·샘플 수·채널별 레벨·파일 경로·검증 결과가 들어갑니다. `report.txt`는 사람이 읽는 레벨 보고서이며 `capture.log`는 실제 ALSA 설정과 오류 로그입니다. `metadata.json`의 `files.multichannel`, `files.individual`, `files.wav_count`도 Windows 버전처럼 제공합니다.

부분 채널 녹음은 다음 필드로 구분합니다.

- `channels: 16`: raw의 채널 수. 활성 채널 수와 다릅니다.
- `active_channels`: 시작 시 켜진 물리 번호 목록(1~16). 예: `[2, 8, 9, 15]`.
- `muted_channels`: 시작 시 꺼진 번호 목록.
- `files.channel_ids`: `files.channels` / `files.individual`의 각 모노 파일에 대응하는 원래 번호.
- `files.raw_channel_ids`: raw 열 순서 `[1, 2, ..., 16]`.
- `verification.all_saved_channels_bit_exact`: 저장한 모든 모노가 raw의 해당 채널과 일치하는지.
- `verification.all_16_channels_bit_exact`: 모노 16개를 모두 검증하면 `true`, 일부만 저장하면 `null`.

꺼진 마이크의 데이터가 raw에 별도로 복구 가능하게 남는 것은 아닙니다. 실제 CH02·CH04 시험에서 나머지 14개 raw 채널의 모든 샘플은 0이었습니다. 나중에 임의의 배치를 비교하려면 처음부터 16개를 모두 켜고 녹음해야 합니다.

## QasHctl에서 채널 선택 후 녹음

첨부한 마이크 도식의 번호를 그대로 사용합니다. 그림과 같은 방향에서 본 배치는 다음과 같습니다.

```text
  8 ── 7 ── 10 ── 9
  │    │     │    │
  6 ── 5 ── 12 ── 11
  │    │     │    │
  4 ── 3 ── 14 ── 13
  │    │     │    │
  2 ── 1 ── 16 ── 15
```

1. `qashctl` 또는 앱 메뉴의 **QasHCtl (channels 1-based)**를 엽니다. 오른쪽 `UMA16v2`를 선택하고 `Mic Capture Switch`를 엽니다.
2. `0` 열 아래 `Joined`를 해제합니다. 왼쪽 채널 행은 **`Ch. 1`~`Ch. 16`**이고 도식·파일명과 같습니다.
3. 사용할 채널만 켜고, `1` 열의 마스터 스위치는 켜 둡니다. 위쪽의 `0`·`1`은 채널 번호가 아닌 제어 그룹 번호입니다.
4. `Mic Capture Volume`에서 켜진 채널과 마스터를 0 dB로 둡니다. 꺼진 채널의 음량은 녹음 시작 조건에 영향을 주지 않습니다.
5. `arrdevices`로 저장할 번호를 확인하고 `arrstart`, `arrstatus`, `arrstop`을 평소처럼 실행합니다.

예를 들어 안쪽 네 마이크 **3·5·12·14**를 사용하려면 **`Ch. 3, Ch. 5, Ch. 12, Ch. 14`**를 켭니다. 결과는 raw 1개와 `channel_03`, `channel_05`, `channel_12`, `channel_14` 모노 4개입니다. 바깥 네 모서리 **2·8·9·15**도 화면에서 같은 번호를 켜면 됩니다.

`~/.local/bin/qashctl`과 앱 메뉴는 표시를 수정한 사용자용 실행 파일을 엽니다. 시스템 원본인 **`/usr/bin/qashctl`은 여전히 0부터 표시**하므로 직접 실행하면 도식 번호에서 1을 빼야 합니다. 기존에 열린 원본 창은 닫고 다시 여세요. 녹음기의 raw 열 순서와 기존 녹음 파일명은 바꾸지 않습니다.

스위치의 ALSA 상태로 선택하며, 소리가 작거나 무음이라는 이유로 채널을 제외하지 않습니다. 마스터가 꺼져 있거나 모든 마이크가 꺼져 있으면 녹음을 시작하지 않고 원인을 표시합니다. 켜진 입력의 0 dB 조건도 유지합니다.

설정 변경은 **`arrstart` 전에 마치고 `arrstop` 완료까지 유지**하세요. 카운트다운 전·실제 입력 직전·입력 종료 후 설정을 비교합니다. 변화가 발견되면 정상 완료로 표시하지 않고 `status: error`로 남기며, 이미 받은 raw와 시작 시 선택한 채널 파일은 보존합니다. 중간에 바꾸었다 원복하는 모든 변화를 감지하는 연속 모니터는 아닙니다.

## 재생과 검증

`arrstop` 또는 `arrstatus`가 알려준 실제 세션 경로를 사용하세요. 아래 날짜는 구조를 설명하기 위한 예입니다.

```bash
arrplay "/home/yereum/MeetingRecordings_yereum/recordings/20261017_010000"
arrplay "/경로/세션" --channel 8
arrplay "/경로/세션" --start 3 --seconds 5
arrplay "/경로/세션" --check          # 소리 없이 구간·레벨만 확인
arrplay "/경로/세션" --gain-db 0      # 이 버전은 0 dB만 허용

# 원본과 저장한 N개 모노 파일의 모든 샘플을 다시 검증 (기존 16개 세션도 지원)
python3 /home/yereum/proj/multi-speaker/uma-16-ubuntu/uma16.py verify "/경로/세션"
```

`arrplay`는 선택한 채널의 **샘플값·비트 깊이를 그대로 유지**해 좌우에 복제합니다. 세션 폴더를 지정하면 첫 활성 채널이 기본값입니다. 예를 들어 CH02·CH04 녹음에서는 CH02를 재생합니다. `--channel 4`처럼 물리 번호를 직접 지정할 수 있습니다. 임시 스테레오 WAV는 재생 종료 후 삭제합니다. 자동 증폭·정규화가 없으며 `--gain-db`에는 0만 허용합니다. 재생 중 `Ctrl+C`로 중지합니다. WAV 직접 지정 또는 활성 채널 정보가 없는 기존 세션은 CH1이 기본값입니다.

시스템 출력 볼륨·스피커·헤드폰 설정은 현재 값을 유지합니다. `wpctl get-volume @DEFAULT_AUDIO_SINK@`로 기본 출력 볼륨을 확인할 수 있습니다. 시스템이나 외부 플레이어의 별도 음량 보정까지 이 코드가 통제하지는 않습니다. 16채널 원본을 일반 음악 플레이어에서 열면 채널 지원·다운믹스 때문에 결과가 달라질 수 있어 `arrplay`나 채널별 WAV로 확인하세요.

## 무증폭과 샘플 보존

- `hw:CARD=UMA16v2,DEV=0`로 직접 녹음합니다. [ALSA 공식 문서](https://www.alsa-project.org/alsa-doc/alsa-lib/pcm_plugins.html)에 따르면 `hw`는 변환 없이 커널 드라이버와 통신합니다. 녹음은 데스크톱 사운드 서버를 거치지 않습니다.
- `arecord`의 리샘플링·채널 변환·포맷 변환·소프트웨어 볼륨을 비활성화하고 `--fatal-errors`를 사용합니다. 오류·overrun을 성공한 녹음으로 처리하지 않습니다.
- 시작 시 켜진 채널과 마스터가 0 dB인지 검사하고, 녹음 전후 전체 스위치·음량이 같은지 확인합니다. 이 장치에서 입력 100%는 0 dB입니다. 믹서를 자동 변경하지 않습니다.
- 받은 바이트를 그대로 PCM32 WAV에 쓰고, 채널 분리는 바이트 복사로 처리합니다. 저장 후 원본 PCM의 SHA-256을 입력 스트림과 비교하고 저장한 N개 모노 파일의 모든 샘플을 해당 raw 열과 대조합니다.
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

QasHCtl 번호 표시 수정은 다음 명령으로 재설치할 수 있습니다. Ubuntu 24.04의 기존 `qashctl`·`qastools-common` 및 `g++`, `make`, `patch`가 필요합니다. 설치기는 공식 QasTools 1.4.0 소스를 SHA-256으로 확인하고 `qashctl-channels-1based.patch`를 적용합니다. 빌드 의존성은 `.uma16/qashctl-numbering/`에 내려받아 풀며, 시스템 패키지를 변경하거나 관리자 권한을 요구하지 않습니다.

```bash
/usr/bin/python3 install_qashctl_numbering.py
```

수정본은 `~/.local/lib/uma16/qashctl`, 명령 링크는 `~/.local/bin/qashctl`, 앱 바로가기는 `~/.local/share/applications/qashctl.desktop`입니다. 원래 표시로 되돌리려면 뒤의 명령 링크와 앱 바로가기를 제거하고 `/usr/bin/qashctl`을 실행하세요.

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

장치 사용 중 오류가 나면 UMA16을 사용하는 다른 녹음 앱을 종료한 뒤 재시도하세요. 켜진 입력이 0 dB가 아니거나 마스터가 꺼져 있으면 해당 설정의 수정 위치를 표시합니다. 일부 채널만 꺼 둔 것은 오류가 아닙니다. 오류 세션은 `metadata.json`의 `status: error`와 로그로 확인할 수 있습니다. 장치를 열기 전 실패한 경우에는 `arrstatus`와 `.uma16/recorder_process.log`를 확인하세요. `kill -9`·전원 차단은 정상 저장을 보장하지 못합니다.

디스크에는 raw 크기의 약 `1 + N/16`배 공간이 필요합니다. 예를 들어 4개만 켜면 약 1.25배, 전부 켜면 약 2배입니다. 공간이 부족하면 중단하며, 완전히 가득 차면 채널 분리까지 완료되지 않을 수 있습니다.

```bash
python3 -m unittest -v test_uma16.py test_uma16_control.py
```

샘플 보존·파일명 충돌·구간 재생·실패 상태·중복 실행·종료 후 검증 대기 등에 더해 부분 채널 선택, CH16 단독 저장, 0인 활성 채널 보존, 잘못된 채널 매핑 검출, 설정 변경 시 오류 표시와 raw 보존까지 **35개 테스트**가 통과했습니다.

1부터 표시하는 QasHCtl의 `Ch. 1`~`Ch. 16`을 화면에서 확인했습니다. 실제 마이크 **3·5·12·14**를 켠 뒤 16 kHz에서 **16,000 samples, 1초**를 녹음해 `channel_03`, `channel_05`, `channel_12`, `channel_14`만 생성되고 raw와 모든 샘플이 일치함을 확인했습니다. 입력/raw SHA-256도 일치하고 입력 음량·마스터는 그대로입니다. 결과는 `.uma16/qashctl-numbering/validation_result.json`에 보관했으며 사용자의 이전 세션·`arrstatus` 마지막 녹음 기록은 유지했습니다.

2026-10-19 실제 장치의 QasHctl 설정(CH02·CH04 ON)을 변경하지 않고 `arrstart → arrstatus → arrstop`을 실행했습니다. 16 kHz에서 **34,015 samples, 2.1259375초**, raw 1개 + CH02·CH04 모노 2개만 생성됐고 입력/raw SHA-256과 raw/mono 모든 샘플이 일치했습니다. 종료 후 `verify` 재검증과 `arrplay --check`의 기본 CH02 선택도 확인했습니다. 증거는 `.uma16/validation_20261019/validation_result.json`입니다. 이번 검증의 마이크 스위치·음량은 변경하지 않았습니다.

기존 버전의 16/48 kHz 전체 채널, 백그라운드 시작·종료 및 중복 실행 실장 시험 기록도 유지됩니다. 이번 부분 채널 실장 시험은 16 kHz에서 수행했습니다. 48 kHz 부분 채널 실장 시험이나 장시간 무오류 동작까지 검증했다는 의미는 아닙니다.
