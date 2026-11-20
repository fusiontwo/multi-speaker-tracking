# 발표자 2명 + 청중 8명: 실제 질의응답 재생

그림의 **1·2번은 발표자, 3~10번은 청중**입니다. 영어로 진행된 실제 기업 설명회의 질문, 답변, 추가 질문을 원래 순서대로 재생합니다. 동일한 사람의 목소리는 항상 같은 스피커에서 나옵니다.

## 재생과 UMA-16 녹음을 함께 실행

본 실험 코드는 `record_conference.py`, 16채널 활성화 설정은 `uma_all_channels.py`에 저장했습니다.

```bash
# 최초 한 번: 모든 청중이 참여하는 약 20분 46초의 Q&A 묶음 준비 (짧은 겹말 포함)
python3 conference.py prepare --section qa20_interactive

# 1분 재생·녹음 → 자동 검증 통과 → 본 세션 전체 재생·녹음 → 저장·검증
python3 -u record_conference.py

# 1분 테스트만 실행할 경우
python3 -u record_conference.py --test-only
```

`qa20_interactive`는 문답 사이를 0.15초로 연결하고 6개 질문→답변 전환에 0.4초 겹말을 넣습니다. 원본 문장·화자·순서는 보존합니다. `qa20`도 원래 간격을 보존한 세션으로 남아 있습니다. 두 세션은 청중 8명 각각의 첫 질문·완결된 답변, 뒤쪽 질문에서 참조되는 Peter Benedict의 신제품 후속 문답, CEO 마무리 발언을 원래 순서로 보존합니다. 다른 문답은 턴 전체를 제외하며, 문장 중간을 잘라 20분에 맞추지 않습니다. 기본 40분 세션도 그대로 보관합니다.

기본 녹음은 **16 kHz, 16채널, PCM32, 입력 gain 0 dB**입니다. UMA-16의 16개 마이크 스위치를 모두 켜고 읽어 확인합니다. 녹음 실험에서는 재생 장치와 스트림 볼륨을 모두 100%로 통일하고 종료 후 장치 볼륨을 복원합니다. 스트림 볼륨은 `--volume`으로 조정할 수 있습니다. 먼저 녹음을 시작해 입력이 저장되는 것을 확인한 다음 재생하며, 마지막 음성 뒤 2초를 더 녹음합니다. 따라서 녹음 길이는 재생 길이보다 약간 깁니다.

테스트에서 녹음 오류·길이·채널 수·무음·클리핑·원본/채널별 샘플 일치를 확인합니다. 1분 시험은 10개 출력에서 각각 4초의 음성을 재생하고 발표자 두 명의 0.4초 겹말도 포함합니다. 16개 입력의 에너지 패턴과 각 출력의 발화를 따로 비교하여, 특정 스피커가 빠졌는데도 전체 음량만으로 통과하는 경우를 거릅니다. 본 녹음도 19개 발화 모두 수음 여부를 검사합니다. 테스트가 실패하면 본 녹음을 시작하지 않습니다. 이 패턴 검사는 대략적인 수음 확인이며, 샘플 단위 시각 정렬이나 장시간 클럭 드리프트 보정은 아닙니다. `--rate 48000`도 지원하지만 단일 4 GiB WAV 제한을 사전에 검사합니다.

실행마다 `recordings/<시각>_conference_16ch/`를 새로 만듭니다.

- `code/`: 실행 당시 재생·녹음 코드, 기존 UMA 녹음기 전체 Python 소스, 16채널 설정 사본
- `speaker_outputs.json`, `session.json`, `timeline.csv`, `transcript.txt`: 고정 스피커 배정과 원본/재생 시간표
- `run.json`: 실행 설정, 코드 SHA-256, 현재 상태, 재생·녹음 명령, 녹음 위치
- `test_60s/`, `main/`: 별도 녹음과 실행 로그, `validation.json`, `playback.jsonl`
- 각 녹음 폴더의 `raw/`: 원본 16채널 WAV, `multi-array/`: 물리 번호 1~16의 mono WAV, `playback/`: 청취용 stereo 평균
- 각 녹음 폴더의 `metadata.json`, `report.txt`, `capture.log`: 실제 입력 설정, 레벨, PCM 체크섬, ALSA 오류 검사

Ctrl+C는 재생을 중지하고 받은 녹음의 저장·검증을 기다립니다. 기존 파일을 덮어쓰거나 다른 녹음 프로그램을 종료하지 않습니다. 코드 사본 안에 녹음기의 실행 상태가 있으므로, 이 실험의 상태는 `run.json`으로 확인합니다. 별도로 설치한 `umastatus`의 과거 세션 표시와 다를 수 있습니다.

## 모델 평가용 GT

`export_ground_truth.py`가 실행 폴더의 `ground_truth/`에 출력 스피커별 정답 전사를 생성합니다. 녹음 시작 전 재생 시간 기준 GT를 만들고, 본 녹음 검증 후 녹음 기준 시각 추정치를 추가합니다. 이미 시작된 실행에도 다음 명령으로 생성·갱신할 수 있습니다.

```bash
python3 export_ground_truth.py recordings/<실행폴더>
```

- `GT.csv`, `utterances.jsonl`: 스피커 번호 1~10, 이름, 역할, 원문, 정규화 텍스트, 원본 발화 ID, USB 포트, 재생 시간
- `by_speaker/speaker_01.txt`~`speaker_10.txt`: 위치별 전체 대본. `.normalized.txt`와 발화별 `.jsonl`도 제공
- `reference_playback.stm`, `reference_playback.rttm`: 트랙 샘플 기준 전사 구간과 원본 RTTM의 세부 발화 활동 구간
- `GT_recording_estimated.csv`, `utterances_recording_estimated.jsonl`, `reference_recording_estimated.*`: 각 턴의 에너지 패턴을 실제 16채널 녹음과 맞춘 시각 추정치. 상관도·채택 여부·20 ms 해상도를 기록하며, 수동으로 검증된 음향 경계 GT는 아님
- `overlaps_playback_clips.csv`, `overlaps_playback_speech.csv`, `overlaps_recording_estimated.csv`: 동시 재생·주석상 동시 발화·녹음 시각 추정 기준 겹침 구간과 두 스피커 번호
- `*_clean.stm`: `<inaudible>`·`<crosstalk>` 태그가 있는 턴 전체를 제외한 평가용 파일. 모든 원문은 그대로 별도 보존
- `manifest.json`, `source_reference.nlp/.rttm`, `ATTRIBUTION.txt`: 출처, 해시, 정규화 규칙, 불확실한 턴 목록, 원본 주석

전사와 원본 화자 ID가 고정 버전 Earnings-21 주석과 일치하는지 검사합니다. ASR 결과와 비교할 때 동일한 `normalize()` 함수를 적용하세요. 분리 모델이 반환하는 출력 순서는 스피커 위치 번호와 다를 수 있으므로 화자 대응 또는 permutation-invariant 평가가 필요합니다. 출력 스피커 1~10과 UMA 마이크 입력 채널 1~16은 다른 번호 체계입니다.

## 바로 실행

현재 PC에는 기본 질의응답 세션을 `sessions/yeti_qa/`에 준비했습니다. 아래 명령은 이 폴더에서 실행합니다.

```bash
# 그림의 번호와 실제 스피커 위치 확인: 1번은 1회, 2번은 2회 ... 신호음
python3 conference.py identify

# 특정 위치만 다시 확인
python3 conference.py identify 8

# 배치가 끝나면 재생: 5초 카운트다운 + 트랙 시작 3초 뒤 첫 질문
python3 conference.py play

# 짧은 시험 재생 / 장치 자체 음량이 작거나 음소거일 때
python3 conference.py play --seconds 30 --speaker-volume 100 --volume 70
```

**Ctrl+C로 10대 모두 중지**합니다. `--speaker-volume`은 장치 볼륨과 음소거를 변경하며 종료 후에도 유지됩니다. 생략하면 기존 장치 설정을 사용합니다. `--volume`은 이번 재생 스트림에만 적용하며 기본값은 70입니다.

번호는 기존 `../play_10_speakers.py`와 같은 USB 물리 포트 정렬로 최초 배정합니다. `speaker_outputs.json`에 포트를 고정하므로 ALSA 카드 번호나 PipeWire 출력 이름이 바뀌어도 위치 배정은 유지합니다. USB 연결 포트 자체를 바꾸면 재확인이 필요합니다. 위치가 다르면 스피커를 이동하거나 JSON에서 해당 `output` 번호를 서로 교환하세요. 기존 배정 파일을 `bind`로 덮어쓰지는 않습니다.

현재 저장된 배정은 **발표자 1 → USB 목록 1번, 발표자 2 → 허브에 인쇄된 USB1 포트(시스템 목록 8번)**입니다. 허브 USB1의 연결을 해제했다가 다시 연결하여 실제 장치 경로 `pci-0000:0a:00.0-usb-0:4.4.3.2:1.0`을 확인했습니다. 청중 출력 8은 시스템 목록 10번, 청중 출력 10은 시스템 목록 2번입니다. 허브의 인쇄번호와 OS의 정렬 번호는 서로 다릅니다. `identify`는 저장된 **그림 번호** 기준으로 재생합니다.

## 새 환경에서 준비

Python 3.11+, NumPy, FFmpeg, `pactl`/`paplay`와 `aplay`가 필요합니다. 이 PC에는 이미 있습니다.

```bash
python3 -m pip install -r requirements.txt
sudo apt install ffmpeg pulseaudio-utils alsa-utils

python3 conference.py devices
python3 conference.py bind
python3 conference.py prepare --dry-run
python3 conference.py prepare
python3 conference.py play --check
```

`prepare`와 `play --check`는 소리를 내지 않습니다. `prepare`는 데이터셋 전체 대신 선택한 통화 한 건의 MP3 약 70 MB와 전사·RTTM만 받습니다. 원본 커밋과 SHA-256을 고정했습니다. 생성 파일이 있는 폴더에는 덮어쓰지 않으며, 새로 생성하려면 `--output sessions/new_take`를 지정합니다.

## 선정한 데이터와 배정

**Earnings-21, 파일 `4385388`: YETI 2020년 3분기 실적 설명회.** 공식 RTTM과 전사의 화자 전환 67개가 순서까지 일치하는 것을 확인했습니다. 그중 진행자와 IR 담당자를 제외하면 CEO·CFO 2명, 질문자 8명이 남습니다. 기본 세션은 **약 40분 29초, 53개 발화 턴**이며 CEO 마무리 발언까지 포함합니다. 같은 화자의 연속 문장과 중간 쉼은 하나의 턴으로 취급합니다.

| 그림 번호 | 역할 | 실제 화자 | 소속 |
|---|---|---|---|
| 1 | 발표자 | Matt Reintjes | YETI CEO |
| 2 | 발표자 | Paul Carbone | YETI CFO |
| 3 | 청중 | Peter Benedict | Baird |
| 4 | 청중 | Sharon Zackfia | William Blair |
| 5 | 청중 | Alexandra Walvis | Goldman Sachs |
| 6 | 청중 | Matt Koranda | ROTH Capital Partners |
| 7 | 청중 | Robby Ohmes | Bank of America Securities |
| 8 | 청중 | Camilo Lyon | BTIG |
| 9 | 청중 | Peter Keith | Piper Sandler |
| 10 | 청중 | Randy Konik | Jefferies |

청중은 **3 → 8 → 5 → 10 → 4 → 7 → 9 → 6** 순서로 질문합니다. 재고와 공급 문제, 신제품, 전자상거래, 해외 성장, 수익성, 배송비, 향후 계획 등 실제 질문에 두 발표자가 답합니다. 한 질문자의 추가 질문과 답변도 모두 유지하므로 앞선 답변을 참조하는 뒤쪽 질문의 문맥도 이어집니다.

발표 부분까지 포함하려면 다음을 실행합니다. 발표자들의 원래 발표 전체를 유지하므로 약 68분입니다.

```bash
python3 conference.py prepare --section full
python3 conference.py play sessions/yeti_full
```

자료를 비교해 이 세션을 선택했습니다.

- [Earnings-21 공식 데이터](https://github.com/revdotcom/speech-datasets/tree/main/earnings21): 실제 기업 설명회 음성, 화자 라벨 전사, RTTM이 있어 두 경영진과 여덟 질문자의 동일한 대화를 재현할 수 있습니다. [논문](https://arxiv.org/abs/2104.11348), [참가자 정보 확인에 사용한 ConEC](https://github.com/huangruizhe/ConEC/blob/main/earnings21/contexts/participant_names/4385388.names.txt).
- [ICSI](https://groups.inf.ed.ac.uk/ami/icsi/download/): 자연스러운 회의와 개인 마이크를 제공하지만, 로컬 전사 검사에서 10인이 발화하는 `Buw001`은 8인, `Bed016`은 6인만 개인 마이크 채널이 있어 이번 10개 위치 재생에 맞지 않았습니다.
- [CHIL](https://isl.iar.kit.edu/english/4918.php): 세미나 상황은 가깝지만 해당 공식 평가 자료의 interactive seminar는 3~8인입니다.

## 재생·시간표의 의미

- 원본 통화의 혼합 스테레오 MP3를 mono로 변환하고, RTTM에서 얻은 **화자 교대 경계**로 각 스피커 트랙에 배치합니다. 개별 단어 사이를 자르지 않습니다.
- 진행자 안내와 IR 소개를 제외합니다. 이 편집 지점만 0.7초로 연결하며, 남긴 질문·답변 사이의 원래 간격과 턴 안의 쉼은 보존합니다. 순서 섞기, 무관한 답변 연결, 합성 음성은 없습니다. `qa20_interactive`에서는 사용자의 요청대로 여섯 곳에 짧은 겹말을 추가합니다.
- **독립적으로 분리된 음원이 아닙니다.** 원본에서 겹쳐 말하거나 다른 화자의 소리가 섞인 부분은 해당 턴의 스피커로 함께 나갑니다. 깨끗한 중첩 발화의 정답 음원으로 해석하면 안 됩니다. 이 데이터는 질문·답변 내용과 공간적 화자 전환을 재현하는 용도입니다.
- 원본에는 긴 답변도 있습니다. 모든 질문자가 동시에 활발히 끼어드는 수업과 발화 밀도가 같지는 않습니다.
- 턴 경계에 최대 80 ms 여유를 두되 이웃 화자의 경계 중간을 넘지 않고, 5 ms fade를 적용합니다. 화자별 일정 gain으로 RMS -23 dBFS를 목표로 맞추며 peak -3 dBFS를 넘기지 않습니다. 원래 레벨을 유지하려면 `prepare --no-normalize`를 사용합니다.
- 재생 동안 해당 10개 PipeWire 출력을 일시 정지하고 ALSA `aplay`로 직접 재생합니다. 각 턴의 샘플을 추출해 예정 시각에 해당 출력만 엽니다. 턴이 끝나면 장치를 즉시 닫고, 세션 종료 시 PipeWire 출력을 다시 사용 가능하게 만듭니다. 유휴 출력의 무음 스트림을 10개 동시에 유지하지 않으며, 겹말 구간에는 두 출력이 동시에 재생됩니다. 이 환경에서 10개 상시 스트림의 일부 출력이 누락되고, PipeWire 발화별 재생에서도 일부 시작 약 3초가 누락되어 직접 ALSA 재생으로 바꿨습니다. 직접 재생의 10개 출력별 녹음 검사로 누락이 해소된 것을 확인했습니다. **독립 USB 스피커의 샘플 클럭 동기화는 보장하지 않습니다.** 장치 시작 지연과 편차가 있어 실제 녹음 시각은 별도로 추정합니다.
- 장치가 빠지거나 재생기가 실패하면 전체를 중지하며, 다른 출력으로 대체하거나 처음부터 자동 재시작하지 않습니다.

`sessions/yeti_qa/`에는 `speaker_01.wav`~`speaker_10.wav`, 원본/재생 시각과 전사를 담은 `timeline.csv`, 읽기용 `transcript.txt`, gain·체크섬·출처를 담은 `session.json`, `ATTRIBUTION.txt`가 생성됩니다. 재생할 때마다 별도의 `playback_*.jsonl` 로그가 남습니다.

무음은 Linux sparse WAV의 빈 영역으로 저장합니다. 10개 트랙의 논리적 크기는 약 2.3 GB이나 실제 디스크 사용량은 훨씬 작습니다. 다른 파일시스템으로 복사하면 무음 영역도 실제 용량을 차지할 수 있습니다.

UMA-16 녹음은 `record_conference.py`가 기존 녹음 프로그램을 호출해 함께 실행합니다. 스피커 10개는 **출력 위치**이고 UMA-16의 16채널은 **마이크 입력**입니다.

## 출처와 검증

원본: Rev.com Earnings-21, Del Rio et al., 2021. [공식 라이선스](https://github.com/revdotcom/speech-datasets/blob/main/earnings21/LICENSE.md)는 전사와 정렬용 텍스트에 **CC BY-SA 4.0**을 명시합니다. 음성에도 같은 라이선스가 적용된다고 가정하지 않았습니다. 파생 전사와 편집 방식의 출처는 세션의 `ATTRIBUTION.txt`에 기록합니다.

```bash
python3 -m unittest -v test_conference.py
python3 conference.py play --check
```

테스트는 실제 소리를 재생하지 않으며, 질문·답변 순서 보존, 출력별 WAV 샘플 분리, 무음, 파일 변조 감지, USB 포트 고정, 일부 재생기 시작 실패 시 전체 정리를 확인합니다.
