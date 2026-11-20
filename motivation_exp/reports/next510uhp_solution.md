# NEXT-510UHP 유지 조건의 재생 시스템 구현과 검증

기록일: 2026-11-05. 기존 허브·스피커·UMA-16과 원형 배치를 유지했다.
**현재 상태: UNRESOLVED.** 10대의 동적 순차 출력과 다른 가지의 2·3대
중첩은 검증했으나, 같은 가지의 중첩 및 원래 35분 대화 전체 재현은 미해결이다.
SUCCESS-A/B/C 또는 10화자 30분 물리 녹음 완료를 주장하지 않는다.

## 1. 기존 장비 및 실험 상태

기존 [원인 분석 보고서](usb_10speaker_root_cause_analysis.md), 실제 코드,
USB 경로·usbmon·음향 기록을 먼저 읽었다. 기존 파일은 보존했다.
개별 10/10, 허브 전체 동시 3/10, 컨트롤러 변경 후 3/10, 한 대 직결 시
4/10, 원래 연결 복귀 후 3/10은 **기존 실험**이다. 같은 조건을 다시
처음부터 반복하지 않았다. 기존 허브 교체 권고는 이번 작업의 해결책으로 채택하지 않는다.

사용자의 사무실 소음 요청 후 스피커 PCM을 100%(-0.94 dB)에서
25%(-21.47 dB)로 낮췄다. 제어값 차이는 -20.53 dB이며 측정 SPL이 아니다.
새 quiet 시험은 이 상태와 디지털 peak0.06을 사용했다. 높은 음량으로 자동
복원하지 않는다. [변경 전후 기록](../runs/next510uhp_solution/results/audit/quiet_office_volume.json).
사용자가 확인한 전원 표기는 `DC 5V`뿐이다. 어댑터 연결 여부·정격 전류·실제
전압 강하는 아직 확인되지 않았다. 전력 부족을 확정하지 않는다.
추가 확인 요청에 사용자는 `확인이 불가합니다`라고 답했다. 현재 확인할 수 없는
사항으로 남겨두며 같은 확인을 반복해서 요구하지 않는다.

## 2. NEXT-510UHP 내부 USB 구조

[실제 descriptor·sysfs·ALSA snapshot](../runs/next510uhp_solution/results/topology.json).

| 내부 가장 가까운 허브 | USB 경로로 식별한 장치 index | 실측 구조 |
|---|---|---|
| `1-4.4.3.1.1` | 0,1,2,3 | `1a40:0101`, bDeviceProtocol01, 480Mbps Single-TT |
| `1-4.4.3.1` | 4,5,6 | 동일 |
| `1-4.4.3` | 7,8,9 | 동일 |

그 위에는 `214b:7260` 및 `174c:2074` 허브가 있다. 현재 컨트롤러는
`0000:0a:00.0`. 각 스피커는 `4c4a:4155`, bcdDevice0100, UAC1.0,
Full-Speed12Mbps, interface1/alternate1, adaptive ISO OUT endpoint03,
196byte max packet, bInterval1이다. alternate0에는 전송 endpoint가 없다.
공통 serial 대신 PCI+USB 포트 경로로 식별한다. 카드 번호는 재연결 후 바뀔 수 있다.

실제 지원 형식은 **48kHz / stereo / S16_LE**이다. 한 대의 PCM payload는
192,000bytes/s =1.536Mbps =192bytes/ms, 10대 합계15.36Mbps다.
분할 전송·프로토콜 overhead를 제외한 값이다. 입력 WAV를 16kHz mono로
바꾸는 것만으로 이 USB 전송량은 줄지 않는다. `Single-TT이면 오디오 한 대만
가능`은 USB 규격의 법칙이 아니다. 여기의 한 가지당 한 신호는 실측 결과다.
xHCI endpoint context의 실제 대역폭 예약 값은 아직 확보하지 못했다.

30cm/36° 배치는 사용자 확인 사항이다. USB index와 실제 0° 위치의 대응은
미검증이므로 index를 nominal angle로 바꿔 쓰지 않았다.

## 3. 실제 실패가 발생하는 위치와 조건

기존 open/close 대조에서 같은 가지의 첫 스트림이 열려 있으면 두 번째 코드가
없었고, 첫 스트림을 닫으면 두 번째 코드가 나타났다. 다른 가지에서는 둘 다
나왔다. 무음 스트림도 점유를 유지했다. 기존 usbmon에서는 장치별 올바른
WAV payload와 정상 완료가 관찰됐지만 이는 스피커의 음향 출력 ACK가 아니다.

기존 자료를 추가로 분석한 결과, 두 번째 스트림을 연 뒤 첫 번째 코드의
16채널 공간 벡터 유사도는 same0→1에서 중앙값0.9989~0.9998,
same1→0에서0.9993~0.9998이었다. 전력도 크게 증가하지 않았다.
두 번째 스피커가 첫 코드를 강하게 복제 출력한다는 설명을 지지하지 않는다.
다만 이 분석은 모든 캐비닛의 절대 무음을 증명하는 근접 마이크 측정은 아니다.
[재분석](../runs/next510uhp_solution/results/spatial_provenance_reanalysis.json).

가장 유력한 범위는 **동일 내부 TT 가지의 Full-Speed ISO OUT 경로와 장치의
조합**이다. HCD 스케줄링, 허브 구현, 오디오 장치 호환성 중 단일 부품까지
확정하지 못했다. 전력·아날로그 소음·문자 그대로의 무음 여부도 구분해서 남긴다.

## 4. 기존 소프트웨어 방식의 문제

`play_10_speakers.py`는 프로세스·sink 연결을 확인하지만 음향 성공을 판정하지
않는다. 무음 구간에도 10개 스트림을 유지하면 관찰된 가지 점유 문제가 남는다.
원본 스크립트는 수정하지 않았다.

새 ctypes/libasound backend는 native48kHz stereo, 수동 start threshold,
명시적 prepare/write/start/drain/drop/close 및 각 호출 시간을 기록한다.
XRUN 복구로 데이터를 건너뛰거나 실패한 overlap을 직렬화하지 않는다.
첫 native 시험 6건에는 자체 nonblocking drain 종료 판정 버그가 있었다.
입력240,000frames/device는 제출됐으나 SETUP 상태를 완료로 처리하지 않아
timeout으로 끝났다. 해당 로그는 그대로 보존했고 코드를 수정했다. 이후 quiet
trial의 모든 event는 이 오류 없이 종료됐다. 이 버그를 허브 오류로 계산하지 않았다.

## 5. 수행한 새로운 해결 방법

다음은 기존 대규모 테스트와 다른 제어 변수를 실제로 바꾼 실험이다.
초기 native 시험은 음량 감소 요청 전, quiet 시험은 감소 후에 수행했다.

| 새 제어 변수 | 같은 가지 0/1의 음향 결과 |
|---|---|
| 단일 프로세스, explicit start, 5ms period/20ms buffer | 1/2 |
| trigger 순서 역전, 약3ms 차이 | 1/2 |
| start phase0.5ms 차이 | 1/2 |
| stop threshold를 boundary로 설정한 freewheel | 1/2 |
| 1ms period/4ms buffer | 1/2 |
| 동일 native format의 plughw | 1/2 |
| 다른 가지 0/4/7 대조 | 3/3 |

초기0.5초 코드와 늦은2/3.5초 코드를 구분했다. 초반 코드 누락은 별도 startup
문제로 추적했다. [실행 코드와 원시 결과](../runs/next510uhp_solution/src/usb_concurrent_audio_test.py).

실제 커널은7.0.0-42-generic, snd-usb-audio lowlatency=Y이다. 해당 파라미터는
현재 read-only이며 quirk_flags는 chip 생성 때 적용된다. nrpacks는 실제 모듈에
노출되지 않는다. 없는 파라미터를 쓰거나 임의 quirk·모듈 unload를 하지 않았다.
스피커의 power/control은 on, runtime_status는 active였다. autosuspend를
주원인으로 설명할 근거가 부족하다.
[Linux PCM 소스](https://raw.githubusercontent.com/torvalds/linux/v7.0/sound/usb/pcm.c),
[모듈 소스](https://raw.githubusercontent.com/torvalds/linux/v7.0/sound/usb/card.c).
상류 v7.0 소스와 Ubuntu 패치가 완전히 같다고 가정하지 않는다.

**사용자 승인 후 ALSA/snd-usb-audio를 우회한 USBFS ISO_ASAP 대조도 실제 수행했다.**
같은 두 장치의 오디오 인터페이스만 잠시 분리해7초씩 직접 전송하고 각각12초
UMA 녹음으로 검증했다. endpoint 설정과 USB 제출 순서를 따로 조절했다.

| endpoint 초기화 순서 | ISO URB 최초 제출 순서 | 음향 검출 |
|---|---|---|
| 0→1 | 0→1 | 0의4/4 코드, 1의0/4 |
| 1→0 | 1→0 | 1의4/4 코드, 0의0/4 |
| 0→1 | 1→0 | 0의3/4 코드, 1의0/4 |

각 시험에서 각 장치에1,344,000bytes를 제출하고875개 URB 완료, transfer error0,
ISO packet error0이었다. 세 번째 시험의 한 코드 시점에는 미전송 코드 점수도
함께 커지는 잡음이 있어 보수적 기준에서 제외했다. 그 시점을 성공으로 강제하지 않았다.
**승자는 데이터 제출 순서보다 endpoint 초기화 순서를 따른다.** ALSA buffer나
앱 스케줄링만이 원인이라는 가설은 더 약해졌고, endpoint 구성 시점의
xHCI/TT/장치 경로로 범위가 좁아졌다. 이것만으로 세 부품 중 하나를
확정하거나 모든 USBFS 설정의 가능성을 배제할 수는 없다.
[사용한 libusb Linux 전송 구현](https://raw.githubusercontent.com/libusb/libusb/v1.0.27/libusb/os/linux_usbfs.c).

[0→1 결과](../runs/next510uhp_solution/results/usbfs_pair/acoustic_validation.json),
[1→0 결과](../runs/next510uhp_solution/results/usbfs_pair_reverse/acoustic_validation.json),
[제출 순서만 역전](../runs/next510uhp_solution/results/usbfs_pair_reverse_submit/acoustic_validation.json).
세 시험 뒤 두 장치의 interface0/1 모두 snd-usb-audio로 복귀했고25% 음량을
확인했다. 최초 권한 helper의 완료 파일 디렉터리 소유권 버그 때문에 조기
권한 회수 신호를 쓰지 못했으나, 원래10분 만료 타이머에서 ACL이 정상 복원됐다.
helper 소유권 처리를 수정했으며 이 문제를 음향 전송 오류로 계산하지 않았다.
[실행·복구 절차](../runs/next510uhp_solution/experiments/usbfs_transport_plan.md),
[첫 권한 복원 확인](../runs/next510uhp_solution/results/audit/usbfs_acl_restoration_first.json).

실제 USB payload 감소도 시험했다. 두 장치에 SET_CUR로32kHz/16kHz를 요청하고,
48kHz 입력을 해당 비율로 resample한 PCM을 각각128/64bytes/ms로 직접 전송했다.
이는 입력 WAV만 바꾼 시험이 아니다. 각각 장치당896,000/448,000bytes,
875 URB를 오류0으로 완료했으나, **원래 시각·파형의 정상 식별 코드 검출은
각각0/2장치**였다. GET_CUR는 PIPE 오류(-9)를 반환해 실제 rate readback도
확인하지 못했다. 처음에는 readback 실패에서 중단했지만, 이것만으로 지원
불가라고 단정하지 않고 별도 실제 음향 시험을 수행한 것이다.

전체12초 녹음에서 nominal waveform과 fixed48kHz DAC를 가정한 시간 압축
waveform도 검색했다. 큰 우연 피크는 서로 다른 코드 모두 같은 비발화 시점에
몰렸고,4개의 원래 marker 시각을 재현하는 증거는 없었다. 모든 가능한 왜곡을
배제한 것은 아니며 낮은 rate 지원 성공으로 취급하지 않는다. 48kHz 원상복귀
대조에서는 다시 첫 장치4/4, 경쟁 장치0/4로 돌아왔다.
[32kHz 음향 검증](../runs/next510uhp_solution/results/usbfs_pair_32k_acoustic/acoustic_validation.json),
[16kHz 음향 검증](../runs/next510uhp_solution/results/usbfs_pair_16k_acoustic/acoustic_validation.json),
[전체 구간 검색](../runs/next510uhp_solution/results/lower_rate_full_recording_search.json),
[48kHz 복귀 대조](../runs/next510uhp_solution/results/usbfs_native_after_lower_rates/acoustic_validation.json).
이 비표준 모드는 재생기의 기본 설정에 포함하지 않는다.

## 6. 동적 stream management 구현 결과

구현: [scheduler](../runs/next510uhp_solution/src/usb_dynamic_stream_scheduler.py),
[ALSA backend](../runs/next510uhp_solution/src/alsa_native.py).
발화 시각에 맞춘 monotonic deadline, 장치별 worker, 실제 PCM close,
시작/종료 로그, 취소 처리, USB 경로 매핑, 가지 자원 사전검사를 포함한다.
실측된 setup·active silent preroll·close 시간까지 자원 점유에 넣는다.

저음량 신규 startup 대조(device0):

| 방법 | payload내 .02/.3/.7/1.2/1.85초 코드 |
|---|---|
| 즉시 open→start | 마지막1개만 명확히 검출 |
| prepare 후2초 기다림, 그 후 start | 마지막1개만 명확히 검출 |
| **실제 무음 PCM을2초 전송한 후 payload** | **5/5 검출** |
| drain 후 handle 유지/prepare로 재시작 | 명확한 코드 검출 실패 |
| close/reopen 대조 | 마지막1개만 명확히 검출 |

따라서 단순 장치 open 선행과 실제 silent streaming은 동등하지 않다.
첫 유효 신호가 늦게 나오는 현상은 확인했지만, 정확한 firmware mute/ramp
회로 원인까지 증명한 것은 아니다. '무음2초'는 이 장비에서 성공한 설정이며
모든 장비의 보편 상수가 아니다. [결과](../runs/next510uhp_solution/results/quiet_lifecycle_v1/analysis.json).

![시작 지연 대조](../runs/next510uhp_solution/plots/startup_interventions.png)

10대 각각2회씩, event당3개의120ms 코드를 재생한84.2초 quiet trial에서
순차 출력 **60/60 코드**가 검출됐다. 프로파일의 첫 회 보정값을 다음 회에
적용한 최대 시점 오차는0.945ms였다. 이는 짧은 probe의 UMA 녹음 시점 기준이며
장시간 sample-clock 동기화의 증명이 아니다. end-to-end offset은 약65ms이며
DAC와 수집 경로 지연을 포함한다.
[프로파일](../runs/next510uhp_solution/results/short_probe_latency_profile.json).

## 7. USB topology-aware speaker assignment 결과

실제 ICSI Buw001 연속35분,962개 주석 발화를 사용했다. 같은 화자의 겹친
주석은 union하고 서로 다른 화자의 실제 겹침을 보존했다. 고정4/3/3 장치
그룹의 서로 다른2,100개 분할을 전수 탐색했다.

| 배치 | 같은 가지에서 동시에 발화하는 시간의 union |
|---|---:|
| Speaker ID 순서 고정 | 132.401초 |
| 무작위1,000개 배치 중앙값(seed51073) | 97.449초 |
| 전수 탐색 최적 | **60.015초** |

최적 branch별 speaker index는 `[0,3,5,8]`, `[1,2,6]`, `[4,7,9]`다.
동시 활성 화자 수가1/2/3/4인 시간은1532.697/263.458/37.220/3.479초다.
정확한 주석 경계 계산이므로 이전10ms-grid 통계와 작은 차이가 있다.
최대 동시수4와 별개로, 서로 한 번이라도 겹치는 관계 그래프에는8개 화자의
clique가 존재하고 정확한 chromatic number는8이다. **한 가지당 하나라는
관찰 조건과 고정 speaker-to-device mapping 아래에서는** 3가지로 모든
overlap을 보존할 수 없다. 소프트웨어/하드웨어 우회가 원천 불가능하다는 증명은 아니다.

2초 preroll·50ms setup/close guard를 넣으면, 같은 화자의 가까운 발화를
원래 무음까지 포함해 합친451개 PCM event에139개 자원 충돌쌍이 남는다.
이 배치의 자원 충돌 union은 약294.295초다. 이것은 audio-overlap 최적 배치를
재평가한 값이며 startup 자원 목적함수까지 전역 최적화했다는 주장은 아니다.
[정확한 충돌 구간·매핑](../runs/next510uhp_solution/results/assignment_optimization.json),
[전환 빈도·민감도](../runs/next510uhp_solution/results/assignment_sensitivity.json).

setup/preroll/close를 포함한 pairwise 자원 그래프도 exact coloring을 수행했고
chromatic number는8이었다. 따라서 현재 한 가지당 하나라는 조건을 유지하는
고정 매핑에는 총8개의 독립 출력 자원이 필요하다.
[추가 그래프 검사](../runs/next510uhp_solution/results/startup_resource_coloring.json).

## 8. 실제 10화자 발화 및 overlap 재생 결과

**실제10명 발화 전체 재생은 미완료다.** 이번 quiet trial은 장치 식별용 코드이며
자연스러운 대화로 부르지 않는다. 실제 중첩 코드의 결과는 다음과 같다.

| 요청한 장치 | 검출한 장치 | 코드 검출 |
|---|---|---:|
| 다른 가지0,4 | 0,4 | 6/6 |
| 다른 가지0,4,7 | 0,4,7 | 9/9 |
| 같은 가지0,1 | 0 | 3/6 |
| 4대0,1,4,7 | 0,4,7 | 9/12 |

어떤 요청 코드도 삭제/지연하지 않았고 누락6개는 그대로 실패로 남겼다.
10개의 상시 동시 스트림 복구는 달성하지 못했다.

이어 같은 가지의 미시험 장치 쌍11개를 모두 조사했다. 0/2,0/3,1/2,1/3,2/3,
4/5,4/6,5/6,7/8,7/9,8/9 모두 한 장치의 코드3개만 검출됐다(33/66).
기존0/1 대조까지 합치면 **세 가지 내부의 가능한12개 장치 쌍 전부1/2**다.
41.3초16채널 수집, PCM error0, clipping0이었다. 특정 쌍 조합만 선택하여
현재 가지의 동시성을 늘리는 우회는 이 조사에서 발견되지 않았다.
[전체 쌍 결과](../runs/next510uhp_solution/results/quiet_branch_pair_matrix/analysis.json),
[수집 검증](../runs/next510uhp_solution/results/quiet_branch_pair_matrix/validity_summary.json).

![장치 쌍 호환성](../runs/next510uhp_solution/plots/branch_pair_matrix.png)

[long-form player](../runs/next510uhp_solution/src/longform_10speaker_player.py)는
실행 전 충돌과 source 품질을 검사하며, 962개 원본 발화 구간이 모두 계획에
포함됨을 확인했다. 현재 Buw001은8개 leakage headset과2개 far-field 기반
pseudo-source여서 clean isolated10-track gate도 충족하지 않는다.
그래서 원래 타임라인의 일부를 제외해35분 성공 녹음을 만들지 않았다.
[실행 전 검증](../runs/next510uhp_solution/results/buw001_final_preflight/preflight.json).
짧은 코드의 앞뒤에는 여유 무음이 있었다. 실제 speech의 시작과 끝, drain/close
시점의 tail 보존은 아직 검증하지 않았으므로 player는 speech pilot 확인도 요구한다.

## 9. UMA-16 음향 검증 결과

quiet trial은 **16채널,16kHz,S32_LE,1,347,199frames/channel,
84.1999375초**로 수집됐다. capture 코드의 `int(rate * seconds)`가 부동소수점
84.199999…를 내림해 nominal84.2초보다1frame 작다. 이를 dropped frame으로
계산하지 않는다. 채널 mute0, digital clipping0, PCM event error0,
raw/mono exact sample verification 통과. 외부 하드웨어 카운터 없이 임의의
모든 누락 frame까지 배제했다는 뜻은 아니다.

새 quiet 검출기는 실측 전달함수 기반16채널 matched filter를 사용하고,
독립적인 미전송 코드와 보정된 시점 창을 대조했다. 실제 positive 최소점수20.26,
미전송 코드 최대6.31, 누락 target 최대3.77이었다. 기준은z≥12,
target/absent≥1.8, 보정된 시점±8ms다. z를 정규분포 false-alarm 확률로
해석하지 않는다. 동일 마이크·전달함수 가정을 공유하므로 완전히 독립적인
물리 센서 증거라고 과장하지 않는다.

개별 quiet 녹음10개를 디지털 합산한 positive control에서도10/10을 검출했다.
이것은 **합성 대조군**이며 실제10대 동시 출력 증거가 아니다.
[검증 결과](../runs/next510uhp_solution/results/quiet_validation_summary.json).

![낮은 음량의 동적 재생 검출](../runs/next510uhp_solution/plots/quiet_dynamic_detection.png)

## 10. 30분 이상 장시간 안정성

이번 해결안의30분 이상 안정성·장기 drift는 **미실행**이다. 짧은 probe 시점
오차를30분 clock drift로 외삽하지 않는다. 원래 대화의 overlap 충돌을 먼저
해결해야 SUCCESS-B 검증용 장시간 녹음을 할 수 있다. 기존3화자 녹음이나
중단된 녹음을10화자 성공으로 전용하지 않는다.

## 11. 해결 성공 여부와 질문별 답

- **Q1:** 첫 스트림이 같은 가지 자원을 점유하는 동안 경쟁 스트림의 의도한
  코드가 나타나지 않는 현상은 재현된다. 정확히 어떤 TT/장치 내부 동작이
  첫 스트림을 선택하는지는 미확정이다.
- **Q2:** 내부 허브 가지/ISO 전송 경로와 강하게 연관된다. 단순 앱 routing,
  큰 buffer만의 문제, 검출기10-source 한계는 주요 설명에서 후퇴했다.
  전원과 개별 부품의 책임을 확정할 자료는 부족하다.
- **Q3:** open/close와 실제2초 silent preroll로10대의 순차 전환은 우회했다.
  같은 가지에서 동시에 필요한 두 원본 발화까지 해결하지는 못했다.
- **Q4:** 충돌 없는 타임라인이라면 구현한 방식이 유효한 후보이며 짧게 검증됐다.
  보유 Buw001 전체는 현재 관찰된 제약하에서 정확히 재생할 수 없다.
- **Q5:** 다른 가지2·3중첩은 재현했으나 같은 가지 중첩은 실패했다.
- **Q6:** 기존 허브 유지 조건의30분10화자 녹음 성공은 아직 입증하지 못했다.

가장 신뢰할 수 있는 구현 구조는 **USB 경로 고정 매핑 + overlap/resource
사전검사 + 실측 preroll/offset 보정 + monotonic native-ALSA event scheduler
+ PCM close + UMA acoustic audit**다. 모든 발화와 overlap을 보존한다는
요구는 실행 전에 엄격히 확인한다. 현재 자료는 이 gate를 통과하지 못한다.
검증한 native48kHz USBFS 대조는 같은 가지 다중 출력을 복구하지 못했다.
추가 방식으로 복구되면 capacity를 재측정하고 최적화·장시간 검증으로 이어간다.

## 12. 사용자가 추가로 해야 할 작업

허브 구매나 교체를 요구하지 않는다. 두 대 USBFS 대조는 로컬 관리자 인증 후
수행했다. 암호를 채팅이나 로그에 수집하지 않았다. 두 장치의 native48kHz를
다시 설정해 확인했고, 오디오 driver·25% 음량·USB node ACL도 복구했다.
현재10대 모두 인식되며 active PCM은 없다.
[최종 상태 확인](../runs/next510uhp_solution/results/audit/final_hardware_state.json).

전원 연결·A 값은 사용자가 현재 확인할 수 없다고 답했으므로 미확인으로 남긴다.
이미 알려 준DC5V 표기만으로 공급 상태와 전류 정격을 확정하지 않는다.
추가로 임의 전원 변경을 수행하지 않았다.

기존 PC 경로 병행을 마지막 대안으로 구체화했다. 허브에5대(가지별2/2/1)를
남기고 나머지5대를 실제 독립 PC 경로에 연결한다는 조건에서, 모든962개 발화와
2초 preroll을 포함해 **충돌0인 매핑**을 계산했다. 이는 PC 포트를5개 옮기면
반드시 성공한다는 뜻이 아니다. 실제 독립성·도달 가능한 기존 케이블·위치
유지·새 offset을 아직 검증하지 않았다. 빈 logical root port를 실제 외부
커넥터라고 가정하지 않았다. 물리 이동은 수행하지 않았다.

| 유지할 기존 허브 가지 / 가정한 별도 자원 | 화자 → 원래 device index |
|---|---|
| 허브A | fe016→0, me032→1 |
| 허브B | me022→4, me908→5 |
| 허브C | fe008→7 |
| 검증 필요한 별도PC 경로5개 | fe041→2, fn043→3, me011→6, me013→8, me025→9 |

[조건부 실행 가능한 매핑](../runs/next510uhp_solution/results/existing_pc_parallel_candidate.json),
[현재 PC root port 조사](../runs/next510uhp_solution/results/existing_pc_root_ports.json).
이 구성은 구현할 경우 `NEXT-510UHP 유지 + 기존 PC USB 경로 병행`이며 허브
단독 해결이 아니다. 장치 경로를 바꾼 후에는 새 topology와 assignment를
`longform_10speaker_player.py --topology ... --assignment ... --profile ...`에
명시적으로 넣고 재검증한다. 현재 자료의 pseudo-source 한계는 별도로 남는다.

재현 코드·원본 녹음·입력·시드·프로파일은
[`runs/next510uhp_solution/`](../runs/next510uhp_solution/)에 보존했다.
LLM/ASR의 성능이나 연구 novelty를 이번 USB 코드 시험으로 결론내리지 않았다.

## 13. 구현 재감사 후 추가 근거

사용자의 구현 오류 가능성 지적에 따라
[별도 재감사 보고서](usb_implementation_audit.md)를 추가했다. 과거 trace 분석기의
재연결 주소 참조와 scheduler의 입력 rate 검증을 수정했고7개 회귀 검사를
통과했다. 과거 trace 통계는 수정 후에도 동일했다. 기존 재생·녹음 코드와
공간 템플릿을 우회한 저음량 stock aplay/arecord 대조에서도 같은 가지의
출력 실패가 재현됐다. 최초 독립 시험의4채널 상태와 저음량 검출 실패도
그대로 보존하고 유효 대조와 구분했다. 허브 단독 원인은 여전히 미확정이며,
Linux/xHCI와 스피커 펌웨어 가능성을 배제하지 않는다.
