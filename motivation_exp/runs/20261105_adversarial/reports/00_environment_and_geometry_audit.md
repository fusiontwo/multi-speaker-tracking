# Environment / geometry / concurrency audit

**판정: 현재 연결의 10-source 동시 출력 gate는 FAIL이다.** 개별 10/10과 동시 3/10은 서로 다른 검사 결과다. 장치가 OS에 보이거나 `aplay`가 exit 0인 것만으로 음향 출력을 인정하지 않았다. 케이블 재연결 도중 얻은 첫 실행은 `results/audit/interrupted/INVALIDATED.json`과 함께 보존하고 분석에서 제외했다. 재열거 후 검사를 새로 실행했다.

## 실제 확인한 환경

Ubuntu, Linux 7.0.0-42, Ryzen 7 9800X3D (8 cores / 16 threads), RAM 약 60 GiB, RTX 5080 16,303 MiB, NVIDIA driver 580.178.04. 장치/드라이버/ALSA stream 원문은 [environment.json](../results/audit/environment.json), 검사 뒤 상태는 [post_h00.json](../results/audit/post_h00.json)에 있다. 녹음은 UMA16v2 direct ALSA S32_LE, 16 channels, 16 kHz; USB 스피커 출력은 direct ALSA S16_LE stereo 48 kHz. Probe는 명시적으로 48→16 kHz resampling하여 상관 검출했다. PipeWire volume과 direct hardware playback level은 동일하다고 가정하지 않았다.

UMA의 16채널 capture controls를 검사 동안 활성화하고 unity attenuation으로 맞춘 뒤 원래 mixer 상태로 복원했다. 원래 활성 채널은 1-based 3,5,12,14였다. 각 실행의 mixer backup과 raw PCM 검증은 `results/audit/*_validity.json`에 있다. USB capture attenuation이 독립 analog pre-ADC gain이라는 증거는 없다. 디지털 gain 또는 beamforming weights를 analog gain으로 부르지 않는다.

## 원형 배치의 증거 수준

사용자가 **중앙점에 UMA 중앙을 맞추고, 중심에서 30 cm 및 36°마다 표시한 위치에 10대를 놓았음**을 확인했다. 이 배치 설명은 보존한다. 다만 실제 acoustic center 좌표의 실측은 아니다. `theta_i=theta_0+i*36°`, nominal `p_i=(0.30 cos(theta_i),0.30 sin(theta_i),z_i)`이며 z는 미측정이다.

물리적 0°, 보드 방향, 실제 microphone channel↔position, USB↔angle, speaker acoustic center 높이·거리, 전면까지 거리, 중앙 지향 여부, SPL, 방 크기·반사물·잔향은 **미측정**으로 유지한다. [geometry.json](../data/geometry.json)의 null을 임의 값으로 채우지 않았다. [제조사 설명서](https://www.minidsp.com/images/documents/UMA-16%20v2%20User%20Manual.pdf)의 nominal 4×4 / 42 mm 배열은 시뮬레이션에만 사용했다.

| USB index | 현재 ALSA card | USB path | 물리 Speaker 0–9 대응 |
|---|---|---|---|
| 0 | 8 | `pci-0000:0a:00.0-usb-0:4.4.3.1.1.1:1.0` | 미측정 |
| 1 | 11 | `pci-0000:0a:00.0-usb-0:4.4.3.1.1.2:1.0` | 미측정 |
| 2 | 13 | `pci-0000:0a:00.0-usb-0:4.4.3.1.1.3:1.0` | 미측정 |
| 3 | 14 | `pci-0000:0a:00.0-usb-0:4.4.3.1.1.4:1.0` | 미측정 |
| 4 | 7 | `pci-0000:0a:00.0-usb-0:4.4.3.1.2:1.0` | 미측정 |
| 5 | 10 | `pci-0000:0a:00.0-usb-0:4.4.3.1.3:1.0` | 미측정 |
| 6 | 12 | `pci-0000:0a:00.0-usb-0:4.4.3.1.4:1.0` | 미측정 |
| 7 | 5 | `pci-0000:0a:00.0-usb-0:4.4.3.2:1.0` | 미측정 |
| 8 | 6 | `pci-0000:0a:00.0-usb-0:4.4.3.3:1.0` | 미측정 |
| 9 | 9 | `pci-0000:0a:00.0-usb-0:4.4.3.4:1.0` | 미측정 |

ALSA card 번호는 재연결 후 변할 수 있다. 동일 serial을 갖는 장치들이므로 USB topology path로 재열거한다. 이 표의 index를 0°,36° 등의 물리 angle로 취급하면 안 된다.

## EXP-H00 — 실행한 검증

가설: 현재 연결에서 requested source가 모두 동시 출력된다. 고정 변수: 현재 케이블/스피커 위치, 출력 형식, probe level, 16채널 녹음. 조작 변수: 동시 장치 수, 장치 조합, 실행 순서, probe 종류. Baseline: 각 장치 단독. 지표: 독립 acoustic code의 네 반복 검출, 마지막 반복의 timing residual, playback exit code.

주 검사: 장치별 서로 다른 band-limited random code, digital peak 0.08. 동시 marker 6,8.5,11,13.5초; 앞 3개로 offset/drift를 맞추고 마지막 marker는 독립 검증. 원본 code NCC >0.15가 네 번 모두 성립하고 held-out residual <4 ms일 때 유효하다. 초기 noisy response-template 분석은 진단 파일로 보존하고 primary detector와 혼동하지 않았다.

| concurrent | present | valid | valid_devices |
|---|---|---|---|
| 1 | 1 | 1 | [0] |
| 1 | 1 | 1 | [1] |
| 1 | 1 | 1 | [2] |
| 1 | 1 | 1 | [3] |
| 1 | 1 | 1 | [4] |
| 1 | 1 | 1 | [5] |
| 1 | 1 | 1 | [6] |
| 1 | 1 | 1 | [7] |
| 1 | 1 | 1 | [8] |
| 1 | 1 | 1 | [9] |
| 2 | 1 | 1 | [0] |
| 4 | 1 | 1 | [0] |
| 6 | 2 | 2 | [3, 4] |
| 8 | 3 | 3 | [1, 4, 7] |
| 10 | 3 | 3 | [2, 6, 7] |
| 10 | 3 | 3 | [9, 4, 3] |

추가 대조: 같은 하위 branch의 [0,1]은 staggered open에서도 1/2였다. [0,4], [0,7], [4,7]은 2/2; [0,4,7]은 세 반복 모두 3/3이었다. 특정 세 장치에 대한 짧은 검사이며 임의의 3대나 장시간 안정성을 보장하지 않는다. 단독 녹음을 선형 합산한 detector positive control은 10/10 code를 검출했다. 이는 실제 10-source overlap 녹음이 아니다.

독립 frequency control: 각 장치에 서로 다른 두 주파수의 tone burst를 두 번 보냈다. 단독은 10/10. 10대 동시 두 반복에서 검출 장치는 각각 [3,5,8], [1,5,8]이었다. 네 tone 모두 local SNR >10 dB 및 단독 대비 >−20 dB인 경우 검출로 정의했다. 누락 장치의 최소 burst power는 단독 대비 약 −28~−59 dB; 검출 장치는 약 0~−0.5 dB였다. 단순 random-code detector 실패만으로 현상을 설명하기 어렵다. [독립 분석](../results/hardware_tone_analysis.json)

검출된 random-code runs의 offset은 약 206~281 ms, fitted drift는 −62.5~−12.5 ppm, 마지막 marker residual은 −0.104~0.229 ms였다. **7.5초 범위의 추정치**이며 long-duration oscillator characterization이 아니다. 방 propagation/host start/wakeup이 offset에 섞인다. 끊김 없는 장시간 재생이나 physical cabinet별 routing을 확정하지 않았다.

USB descriptor에는 cascaded Terminus single-TT hubs가 보인다. branch별 성공 패턴은 topology 관련 원인을 의심하게 하지만 대역폭, hub firmware, power, scheduling 중 원인을 분리하지 못했다. 물리 개입 없이 특정 원인으로 단정하지 않는다. 재생 동시성 수정 자체는 speech algorithm contribution이 아니다.

## EXP-01 — 실행한 부분 및 미실행 부분

10개 장치의 단독 16채널 응답, channel RMS, sample-resolution inter-channel delay, relative transfer feature를 저장했다. 앞 두 steady markers로 만든 response template과 뒤 두 markers 사이 device classification은 20/20이었다. **같은 장치·같은 code·같은 방**이므로 speaker hardware coloration/code bias/geometry가 섞여 있다. 이 수치를 일반적인 angular separability로 해석하지 않는다.

실측 acoustic center 및 microphone mapping이 없어 angle별 DOA error, calibrated DRR, direct-path transfer, 실제 near-field vs far-field 성능은 미확정이다. Source/room response를 포함하는 relative transfer estimate를 measured steering vector라고 부르지 않는다. Nominal free-field 계산에서는 plane-wave의 centered delay 최대 차이 13.13 μs, 4 kHz phase 18.91°, channel amplitude range 3.80 dB였다. 이것은 실제 방의 측정치가 아니다.

![Geometry and measured responses](../plots/geometry_and_responses.png)
![Concurrent codes](../plots/h00_concurrency.png)
![Tone control](../plots/h00_tone_control.png)

## 계속 진행하기 위해 필요한 물리 정보

현재 연결에서 실제 10-source speech overlap은 생성하지 않는다. 검증된 [0,4,7] subset pilot, sequential calibration, simulation, 자연 회의는 별도로 진행할 수 있다. 10대가 모두 검증되면 케이블을 옮길 이유가 없다. **현재는 아직 그 조건이 성립하지 않는다.** 다음 원인 분리 대조는 스피커 위치를 유지한 채 index 1 (USB path 끝 `4.4.3.1.1.2`) 하나를 독립 PC USB 포트로 연결하여 index 0과의 동시 출력을 재검사하는 것이다. 이는 사용자가 물리적으로 수행할 때만 가능하다; 아직 수행되었다고 보고하지 않는다.

Geometry 검증에는 물리 0° 기준 사진/기록, 보드 방향, 10개 USB path↔위치 대응, 각 acoustic center 높이·거리와 방 치수가 필요하다. 미측정 값이 남으면 nominal-known-geometry 결과로만 범위를 제한한다.

## 검증된 subset의 추가 Level B replay

실제 위치를 바꾸지 않고 USB [0,4,7]에 기존 headset excerpt 3개를 교차 배치했다. 1/2/3 concurrent ×3 device rotations, **9 recordings / 18 reference utterances / 3 unique speaker identities**다. 모든 원본과 mapping은 평가용으로 보존했고 inference에는 GT mapping을 주지 않았다. 기존 exploratory sources 재사용이므로 speaker-held-out test가 아니다.

첫 버전에서는 시작 1초 marker가 모든 장치에서 검출되지 않았다. 이를 calibration에 쓰면 잘못된 offset/drift가 생기므로 9개 모두 제외했다. 재생/녹음 초기 과도 현상의 정확한 원인은 미확정이다. 새 버전은 1초 marker를 warmup으로 분리하고 2/2.5초 marker로 timing을 추정, 독립 12/13초 marker로 검증했다. v2의 9개 녹음 모두 같은 NCC/residual 기준을 통과했다. [v2 raw audit](../results/replay_three_v2_runs.json), [protocol](../experiments/replay_three_v2_protocol.json).

UMA raw speech level이 낮아 normalization 없는 Silero는 거의 모두 놓쳤다. 모든 채널에 동일한 scene gain을 곱해 raw peak 0.2로 정규화한 대조를 별도로 실행했다. 이 조작은 디지털 scaling이며 새로운 음향 정보를 만들지 않는다. 정규화 전 실패를 spatial algorithm 필요성의 증거로 사용하지 않는다. 장치별 acoustic SPL은 여전히 미측정이다.
