UMA-16 v2 소프트웨어 제어 범위 실측 — 2026-11-06

**현재 연결된 장비에서 검증한 최대 제어 영역은 USB Audio의 16채널 개별/공통 감쇠·mute와 전체 표본율 선택이다. 센서 자체 감도 증가나 장치 내부 공간 필터 제어가 가능하다는 증거는 없다.** 최대 gain은 이미 0 dB이며, 이는 증폭이 아닌 무감쇠이다. 현재 firmware/공개 interface의 검증 결과이며, 모든 가능한 custom firmware의 한계를 증명한 결과는 아니다.

실제 장비는 `UMA16v2`, VID:PID `2752:0019`, serial `00026`, USB 경로 `1-4.3.2`, 검사 당시 ALSA card 4였다. USB descriptor의 bcdDevice는 `01.09`이다. 이것을 별도 firmware release 번호라고 단정하지 않는다. [장치 descriptor 원본](../runs/uma16_control_limits_20261106/results/usb_descriptors.txt)과 [ALSA 제어 목록](../runs/uma16_control_limits_20261106/results/mixer_before.txt)을 보존했다.

| 제어 항목 | 실제 확인 범위 | 검증 및 한계 |
|---|---|---|
| 마이크별 gain | 16채널 각각 −127~0 dB, 1 dB 간격 | 채널 1의 128단계 쓰기/읽기 전부 일치. 16채널 모두 서로 다른 gain 배치로 파형 확인 |
| 공통 master gain | −127~0 dB, 1 dB 간격 | 128단계 전부 일치. 채널 gain과 함께 적용 가능 |
| 녹음 중 gain 변경 | 가능 | 63초 연속 16채널 녹음 안에서 10 Hz, 40회 교대 gain의 40개 상태 모두 파형 확인 |
| 채널별/공통 mute | 가능 | channel 1 mute 및 master mute 구간에서 해당 raw PCM이 정확히 0 |
| 전체 capture 표본율 | 8 / 11.025 / 12 / 16 / 32 / 44.1 / 48 kHz | 7개 모두 native hw에서 각 1초 실제 녹음 성공. 각 파일 프레임 수도 해당 표본율과 일치 |
| USB capture 채널 수 | 16 고정 | native hw의 1/2/4/8채널 exact negotiation 실패. mute해도 전송 채널 수를 줄이지 않음 |
| USB capture 형식 | S32_LE container | descriptor 유효 해상도 표기는 24 bit. S16_LE, S24_3LE native capture 협상 실패. 실제 ENOB는 미측정 |
| ALSA period/buffer | 1/4, 2/8, 5/20, 10/40 ms 조합 | 각 1초 녹음 성공. 호스트 I/O 설정이며 센서 감도 제어가 아님. 장시간 최소 지연 보증 아님 |
| 내부 clock | 위 표본율 선택, validity 읽기 | clock selector의 입력 source는 하나. 독립 채널 clock/외부 동기 source 제어는 확인되지 않음 |
| analog preamp boost / 센서 감도 / PDM mode | 공개 제어 항목 확인 안 됨 | 양의 gain을 적용하는 control 없음. PDM clock이나 센서 mode를 독립적으로 변경하지 못함 |
| 채널 지연 / 위상 / 극성 / EQ / AGC / beamforming | 현재 device control 없음 | PC에서의 신호처리와 구분. 해당 기능을 UMA-16 내부에 설정하는 API는 검증하지 못함 |
| vendor HID / DFU | interface 존재 | HID 64-byte input/output, firmware update interface 확인. 명령 의미와 추가 기능은 미확인; 미문서화 명령·firmware 쓰기 없음 |

ALSA에는 총 10개 control이 보였다. Capture mute/volume 각각 채널별·master 4개, playback mute/volume 4개, 읽기 전용 clock validity와 playback channel map 2개다. Playback 2채널 control도 설정/복원은 확인했지만, 제조사 설명상 MCHStreamer Lite에서 그 출력은 물리적으로 접근할 수 없다. 마이크 제어 또는 추가 출력 스피커로 해석하지 않는다. [제조사 UMA-16 v2 매뉴얼, pp.11·15](https://www.minidsp.com/images/documents/UMA-16%20v2%20User%20Manual.pdf)

**gain의 실제 동작**

정수 control 0~127이 −127~0 dB에 대응한다. `+6 dB` 요청 및 범위 초과 정수 요청은 이 제어 경로에서 0 dB로 제한됐다. `amixer`가 값을 제한할 수 있으므로 이를 firmware에 임의 초과값을 직접 보낸 시험이라고 표현하지 않는다. 처음의 `-1` 요청은 CLI 옵션 파싱 오류였고, `--`를 넣은 보완 시험에서는 최솟값 0(−127 dB)으로 제한됨을 확인했다. [128단계 검사](../runs/uma16_control_limits_20261106/results/readback.json), [경계값 보완 검사](../runs/uma16_control_limits_20261106/results/buffering/results.json)

낮은 음량의 700~4500 Hz 반복 신호를 USB 스피커 한 대에서 재생했다. 스피커 볼륨은 기존 25%를 유지했고 source peak는 0.06이었다. UMA-16에는 모든 마이크를 활성화한 native 16 kHz / 16ch / S32_LE capture를 사용했다. 파일 저장 뒤 gain을 바꾼 것이 아니라 녹음 중 장치 ALSA control을 변경한 결과다.

| 채널 1 설정 | 실측 변화 |
|---|---:|
| −1 dB | −0.98 dB |
| −6 dB | −6.06 dB |
| −12 dB | −12.07 dB |
| −24 dB | −23.98 dB |
| −48 dB | −47.91 dB |
| −80 dB | −79.70 dB |
| −127 dB | 양자화 바닥에 도달; 127 dB 음향 범위 측정으로 해석 불가 |

수치는 700~4500 Hz 대역 RMS를 초기 baseline과 비교하고, 변화시키지 않은 채널들의 공통 레벨 변화를 보정한 것이다. RMS에는 probe뿐 아니라 주변 소리와 마이크 잡음도 포함된다. 단일 소스의 전달 gain이나 절대 음압 감도 측정이 아니다. 대역 필터는 분석에만 적용했으며 원본 PCM에는 적용하지 않았다.

16채널을 4그룹으로 나누어 각 그룹에 −12 dB를 적용했을 때, 감쇠 대상 16채널의 설정 대비 최대 절대 오차는 **0.177 dB**였다. 단, 변경하지 않은 채널 8의 impulse 때문에 두 구간에서 RMS가 약 +4.9 dB 증가했다. 이를 제거하지 않았으며, 모든 비대상 채널이 일정했다고 주장하지 않는다. [전체 채널 측정 CSV](../runs/uma16_control_limits_20261106/results/live_gain/gain_measurements.csv)

Master −6/−12/−24/−48 dB에서도 전체 채널 레벨 감소가 확인됐다. Master 측정에는 동시에 유지되는 무감쇠 채널이 없으므로 주변 음압 변화가 남는다. 채널 1 −12 dB와 master −6 dB를 함께 적용한 구간의 채널 1 RMS 변화는 −17.96 dB였다. −127 dB에서 raw int32 값이 −8과 0만 남았고, master mute 때는 전 채널이 정확히 0이었다. 설정 범위와 사용 가능한 음향 dynamic range는 다르다.

![감쇠와 채널별 검사](../runs/uma16_control_limits_20261106/plots/gain_and_channels.png)

**실시간 제어 및 녹음 유효성**

63초 capture는 예상과 같은 **1,008,000 frames/channel**, 16채널로 종료됐다. Playback/capture return code는 모두 0, arecord의 XRUN/overrun 보고는 없고 기록한 25개 중간 status는 모두 RUNNING이었다. Full-scale clipping sample은 0이다. 독립적인 hardware sample counter는 없으므로 전송 중 모든 sample의 물리적 연속성까지 완전히 증명한 것은 아니다.

0↔−24 dB를 100 ms 간격으로 40회 변경하고 각 상태의 중간 50 ms를 분석했다. 40/40 상태가 요청값 ±3 dB 안에 있었고 최대 오차는 1.13 dB였다. `amixer` 실행과 readback까지 걸린 중앙값은 4.54 ms, P95는 4.66 ms였다. **이는 장치의 음향 반영 지연이 아니다.** ALSA trigger timestamp, PCM 시간축, 중심 RMS window만으로 sub-ms settling latency를 확정할 수 없었다. 10 Hz는 실측한 속도이며 최대 update rate를 찾았다는 뜻이 아니다.

추가 무출력 대조는 44초, 704,000 frames/channel이었다. 초기 고정 gain 뒤 채널 1을 10 Hz로 200회 변경했고 capture는 정상 종료됐다. 정량적인 40/40 gain 상태 판정은 앞의 반복 probe 시험에 한정한다. 30분 안정성 또는 무중단 표본율 전환은 시험하지 않았다. 표본율 시험은 장치를 닫고 다음 설정으로 다시 여는 방식이었다.

![실시간 gain 변경](../runs/uma16_control_limits_20261106/plots/live_gain_10hz.png)

**별도로 발견한 channel 8 impulse**

63초 원본의 약 5.977, 22.385, 24.374초에 채널 8만 크게 튀는 짧은 샘플 군집이 있었다. 두 gain group의 비대상 채널 RMS 증가를 설명한다. 별도 대조에서 스피커 출력과 gain 변경이 모두 없는 **15.546초**에도 재현됐다. 이 시점의 채널 8 peak는 −0.006519 FS였고 나머지 15채널 최대는 약 0.0000808 FS였다. 변경 구간에서도 23.790초에 같은 형태를 확인했다.

따라서 gain 변경이 이 현상의 필수 원인이라는 설명은 성립하지 않는다. 마이크/PDM 경로, 전송, firmware, 전기적 영향 등 정확한 원인은 아직 미확정이다. Clipping 또는 ALSA XRUN과 동일시하지 않으며 raw에서 제거하지 않았다. 이를 이유로 채널 8을 연구 평가에서 임의 제외해서도 안 된다. [원본 및 판정 규칙](../runs/uma16_control_limits_20261106/results/ambient_control/isolated_impulse_analysis.json)

![고정 gain 구간의 impulse](../runs/uma16_control_limits_20261106/plots/channel8_static_impulse.png)

**감도와 공간 제어에 대한 해석**

제조사 구조는 Knowles SPH1668LM4H-1 PDM 디지털 마이크와 XMOS/MCHStreamer Lite의 PDM→PCM 변환이다. 확인한 volume 기능을 analog preamp gain이나 MEMS 진동판 감도 제어라고 부를 근거는 없다. 0 dB는 무감쇠이고, 현재 장치에는 그보다 크게 하는 공개 gain control이 없다. [제조사 매뉴얼, pp.6·15·21](https://www.minidsp.com/images/documents/UMA-16%20v2%20User%20Manual.pdf)

센서 데이터시트에는 PDM clock에 따른 performance/low-power mode가 나오지만, UMA-16에서 그 mode 또는 PDM clock을 독립적으로 설정하는 control은 검증되지 않았다. USB PCM 표본율 변경을 센서 감도나 mode 변경의 증거로 사용하지 않는다. [Knowles SPH1668LM4H-1 데이터시트](https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/1187/SPH1668LM4H-1_Rev_A.pdf)

음성이 작게 녹음된다고 장치 gain을 더 높일 수는 없다. PC에서 추가 digital gain을 곱하면 신호와 기존 잡음이 함께 커지므로 그 자체로 SNR을 높이지 않는다. 이미 센서/변환 앞단에서 잃은 신호는 뒤쪽 감쇠로 복구하지 못한다. Device mute도 센서 전원을 껐다는 증거가 아니며, 16채널 USB 데이터 형식은 유지된다.

공간 방향을 조절하려면 시간 지연, 주파수별 복소 가중치, covariance 추정 등은 PC에서 구현해야 한다. 이번에 확인한 장치 gain은 채널별 실수 감쇠이며, 그 자체가 MVDR 또는 near-field beamforming은 아니다. 연구용 기본 수집은 16채널 0 dB 원본을 보존하고 PC에서 공간 필터를 적용하는 방식이 정보 보존 측면에서 타당하다. 장치 gain을 동적으로 쓰면 변경 시각과 값을 기록하고, 공간 covariance가 gain 변화에 따라 바뀐다는 점을 반영해야 한다. 이번 시험에서 separation/ASR 개선을 측정하지는 않았다.

**보존·복원과 재현**

기존 실험 결과와 기존 player는 수정하지 않았다. 다섯 단계 모두 8개 writable UMA mixer control의 복원을 확인했다. 종료 시 capture master와 16개 채널 gain은 원래의 0 dB, 활성화 상태는 원래대로 **3·5·12·14번 채널만 on**이다. 시험 중에는 전체 16채널을 켰다. 표본율은 16 kHz로 돌아왔고 활성 PCM은 없다. 스피커 음량은 올리지 않았다. [복원 증거](../runs/uma16_control_limits_20261106/results/final_state.json)

실행 코드, raw WAV, 설정 이벤트의 monotonic timestamp, 분석 JSON/CSV, 그림은 [실험 디렉터리](../runs/uma16_control_limits_20261106/)에 있다. [실행 manifest](../runs/uma16_control_limits_20261106/experiments/experiment_manifest.csv)와 [SHA-256 목록](../runs/uma16_control_limits_20261106/experiments/sha256.json)으로 재현 자료를 고정했다. 임의 HID 명령, driver 재시작, USB reset, firmware flash는 수행하지 않았다.
