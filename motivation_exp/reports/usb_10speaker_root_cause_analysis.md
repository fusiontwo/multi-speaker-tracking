# USB 스피커 10대 동시 출력 원인 분석

작성: 2026-11-05, Ubuntu 실장비 측정. 상태: **PARTIALLY RESOLVED** — 한 대 직결 시 4개 독립 동시 신호 검증. 원상 복구 후 다시 3개. 목표 10개는 미달성.

**확인된 병목은 현재 USB 연결에서 동일한 Single-TT 허브 가지에 속한 스피커들의 동시 독립 출력이 막히는 현상이다.** 같은 가지의 두 장치는 먼저 열린 스트림의 식별 신호만 검출되고, 그 스트림을 닫으면 이미 실행 중이던 다른 장치의 신호가 나타났다. 순서를 반대로 해도 재현됐다. 서로 다른 가지에서는 두 신호가 검출됐다. 따라서 고정된 스피커 7대의 고장, 전체 장치 수 4대라는 임계값, 단순한 음향 중첩 검출 실패로 설명할 수 없다.

**물리 개입에서 3 → 4 → 3을 확인했다.** 허브 체인의 PC 연결만 다른 컨트롤러로 바꾸면 여전히 3개였지만, 한 스피커를 PC 직결로 분리하면 4개가 됐고, 원래 허브 포트로 복구하면 다시 3개였다. 현재 공유 허브 경로를 우회하는 조치는 실제 효과가 있다.

다만 **허브 칩/TT 구현, 공통 드라이버의 split-transaction 처리, 스피커 펌웨어, 연결·전력 조건 중 어느 부품이 근본 원인인지는 아직 확정하지 않았다.** 직결 대조에서는 controller, 허브/연장 경로, 전력 경로와 스피커 위치가 함께 바뀌었다. 전압·전류 및 실제 USB 전기 신호도 측정하지 않았다. 전력 부족이나 USB 대역폭 부족을 확정 원인으로 기록하지 않는다.

## 1. Confirmed facts

### 장치와 연결

- 스피커 10대: `4c4a:4155`, UACDemoV1.0, 동일 serial. 카드 번호와 serial 단독으로 식별하지 않고 USB 물리 경로를 저장했다.
- 스피커의 native 재생 형식: 48 kHz, 2채널, S16_LE, Full-Speed 12 Mbps, isochronous OUT endpoint 3. 직접 ALSA 시험에서 소프트웨어 resampling/format/channel/volume 변환을 비활성화했다.
- UMA-16: 16 kHz, 16채널, S32_LE 직접 수집. 재생 형식과 수집 형식은 다르다.
- 최초 및 최종 복구 상태에서 모든 스피커는 PCI `0000:0a:00.0` 컨트롤러, USB bus 1에 있다. 가장 가까운 허브는 다음 세 개이며 모두 `1a40:0101`, `bDeviceProtocol=01`인 Single-TT 허브다. 중간 연결 변경은 아래에 별도로 기록했다.

| 가지 | 가장 가까운 허브 | 장치 인덱스 | 현재 ALSA 카드 |
|---|---|---|---|
| A | `1-4.4.3.1.1` | 0, 1, 2, 3 | 8, 11, 13, 14 |
| B | `1-4.4.3.1` | 4, 5, 6 | 7, 10, 12 |
| C | `1-4.4.3` | 7, 8, 9 | 5, 6, 9 |

장치 0~9의 전체 USB 경로와 sink는 [devices.json](../runs/longform_10speaker_array/results/audit/devices.json)에 있다. 인덱스는 물리 각도 번호가 아니다. 재연결 후에는 카드 번호·bus address를 다시 조사해야 한다.

Single-TT는 여러 하위 포트가 하나의 transaction translator를 공유하며, MTT는 포트별 translator를 사용한다. 이것은 구조의 설명이며, Single-TT가 원래 오디오 한 대만 지원한다는 뜻은 아니다. [Infineon 기술 설명](https://community.infineon.com/t5/Knowledge-Base-Articles/Single-Transaction-Translator-STT-and-Multiple-Transaction-Translator-MTT/ta-p/249361).

### A1. Software evidence

10개 persistent ALSA 스트림을 열어 25초간 재생한 시험에서:

- `/proc/asound/.../status`에 각 스트림의 RUNNING 상태와 진행하는 `hw_ptr`가 기록됐다.
- usbmon에 **각 USB 주소별 4,199개 submission 및 4,199개 completion**, completion status 0, 합산 ISO error count 0이 기록됐다.
- 장치마다 nonzero payload 128개를 원본 WAV의 PCM 바이트와 비교하여 **128/128이 해당 장치용 파일과 정확히 일치**했다. 다른 파일과 일치한 표본은 없었다. 전체 payload를 완전 복원한 검증은 아니다.
- 이 시험의 최초 결과 저장 단계에서 numpy bool 직렬화 오류가 발생했다. 녹음·proc stream 기록·USB trace·입력 파일은 보존됐고 재생을 반복하지 않고 다시 분석했다. 이 특정 시험의 Popen 종료 코드·정확한 시작 시각은 저장되지 않았으므로 이를 성공 근거로 사용하지 않는다.
- 기존 scale/buffer/PipeWire 시험 및 이후 open/close 대조 시험에는 프로세스 종료 코드가 저장되어 있으며 모두 0이었다. 이 사실만으로 음향 성공을 판정하지 않았다.

근거: [USB 분석 JSON](../runs/longform_10speaker_array/results/usb_packet_analysis.json), [원본 trace](../runs/longform_10speaker_array/results/usb_packet_trace/trace_1793839761.log), [스트림 상태](../runs/longform_10speaker_array/results/usb_stream_isolation/streams.json).

**usbmon은 드라이버와 호스트 컨트롤러 사이의 요청·완료 기록이다. 실제 전선상의 패킷이나 스피커의 수신·발음을 직접 측정한 것이 아니다.** 성공 completion을 근거로 허브/컨트롤러를 정상 판정하지 않는다. submission의 초기 음수 상태를 완료 오류로 세지도 않았다. [Linux usbmon 문서](https://docs.kernel.org/usb/usbmon.html).

### A2. Acoustic evidence

검출 방법은 서로 다른 광대역 식별 코드의 normalized cross-correlation과, 장치별 두 주파수 tone의 SNR/개별 출력 대비 에너지 비교다. 코드 기준은 NCC > 0.15, 기존 반복 marker 검증은 마지막 marker 시간 오차 < 4 ms다. tone은 6개 burst 모두 SNR > 10 dB 및 개별 측정 대비 -20 dB 초과를 요구했다. 두 방법 모두 UMA 녹음과 신호 시간 정보를 사용하므로 완전히 독립적인 계측 장비의 증거로 과장하지 않는다.

1. 기존 개별 출력에서는 10대 모두 코드와 tone이 검출됐다.
2. 개별 실물 녹음 10개를 디지털 합산한 양성 대조에서도 코드 10개가 모두 검출됐다. 이것은 합성 대조이며 실제 동시 출력이 아니다.
3. 10개 스트림을 계속 열어 둔 채 **한 번에 한 장치의 WAV만 nonzero로 만드는 시간 분리 시험**을 수행했다. 이 구간에서도 1, 6, 8번의 세 신호만 검출됐다. 뒤의 실제 중첩 구간도 같은 세 신호였다.
4. 예상 offset을 사용하지 않고 **29초 전체·16채널 전체**를 검색해도 같은 세 신호만 검출됐다. 검출된 신호의 최고 NCC는 0.726, 0.772, 0.812, 나머지 신호는 0.083~0.095였다. 예상 시작 시각만 틀려서 7개를 놓쳤다는 설명을 지지하지 않는다.
5. 검출된 세 신호의 채널 간 시간차는 각각 해당 스피커의 개별 출력 공간 응답과 가장 유사했다. 평균 pair-delay 차이는 각각 약 0.81, 0.65, 0.46 μs였다. 이는 의도한 위치에서 신호가 발생했다는 보조 증거이며, 다른 캐비닛의 작은 중복 출력까지 배제하는 직접 계측은 아니다.

근거: [시간 분리 결과](../runs/longform_10speaker_array/results/usb_stream_isolation/result.json), [시간 제한 없는 검색](../runs/longform_10speaker_array/results/usb_stream_isolation/unrestricted_correlation.json), [합성 양성 대조](../runs/longform_10speaker_array/results/detector_positive_control.json), [공간 응답 비교](../runs/longform_10speaker_array/results/usb_stream_isolation/spatial_signature_check.json).

### A3. Physical evidence와 CASE 구분

사용자는 어제 스피커 가까이에서 소리가 났던 것으로 기억한다고 답했지만, 당시 옵션은 모른다고 했다. 이 회고를 보존하며, 오늘의 동일 조건에서 캐비닛별 청취를 완료했다는 근거로 바꾸지 않는다. 별도 근접 마이크 측정도 없다. 따라서 “7대가 완전히 무음이다” 또는 “10개 캐비닛 중 실제 진동한 것은 정확히 3개다”라고 확정하지 않는다.

- **CASE A를 강하게 지지:** 동시 스트림 조건에서 7개의 *의도한 독립 음향 신호*가 검출되지 않는다. 중첩을 없애고 첫 스트림을 종료하는 개입으로 출력 유무가 변한다.
- **CASE B만으로는 설명 부족:** 합성 10신호는 검출되며, 실제 무중첩 구간과 시간 제한 없는 검색에서도 동일한 실패가 있다.
- **캐비닛별 절대 무음 여부는 INCONCLUSIVE:** 의도하지 않은 다른 소리, 매우 작은 출력, 중복 출력 가능성은 근접 청취/계측 전까지 남는다.
- 검출기가 완벽하다는 주장도 하지 않는다. 다른 가지 대조에서 재오픈 직후 23초 marker 하나는 NCC 기준에 실패했지만 tone은 검출됐다. 이런 일시적 miss와 7개 신호의 지속적인 부재를 구분한다.

## 2. Root cause

### 원인을 좁힌 개입 시험

첫 스트림 A는 0~16초에 실행, B는 6초에 열고 첫 5.4초는 디지털 무음, 이후 식별 신호를 출력했다. A를 16초에 닫고 22초에 다시 열었다. B는 그동안 계속 실행했다. 식별 코드들은 시간상 겹치지 않는다.

| 비교 | A와 B가 모두 실행 중 | A를 닫은 뒤 | A를 다시 열면 |
|---|---|---|---|
| 같은 가지: A=0, B=1 | A 검출, B의 11.4/13.4/15.4초 신호 미검출 | B 검출 | 기존 B는 유지, 다시 연 A는 미검출 |
| 같은 가지: A=1, B=0 | A 검출, B의 11.4/13.4/15.4초 신호 미검출 | B 검출 | 기존 B는 유지, 다시 연 A는 미검출 |
| 다른 가지: A=0, B=4 | 양쪽 신호 검출 | B 계속 검출 | A도 재개; 첫 code marker 1개만 miss, tone은 검출 |

![스트림 열기/닫기 개입](../runs/longform_10speaker_array/plots/usb_open_close_intervention.png)

근거: [각 시험 결과·실행 명령·stream 상태](../runs/longform_10speaker_array/results/usb_open_close/), [종합 결과](../runs/longform_10speaker_array/results/usb_open_close/summary.json).

**확인된 동작 원인:** 현재 경로에서는 동일한 최하위 TT 공유 가지의 동시 독립 오디오가 진행되지 않으며, 먼저 실행된 스트림에 우선권이 생긴다. 두 번째 스트림의 PCM 전달을 계속해도 음향은 검출되지 않다가 첫 스트림을 닫으면 검출된다. 10대를 동시에 여는 경우 세 가지에서 하나씩 선택되어 세 신호가 남는 현상과 일치한다. 모든 가지에서 동일한 내부 칩 동작까지 직접 측정한 것은 아니다.

| 가설 | 현재 판단 |
|---|---|
| 고정된 7개 스피커 불량 | 개별 10/10 및 실행 순서 반전 결과와 맞지 않음 |
| 음향 중첩/검출 threshold만의 문제 | 무중첩·전체 시간 검색·open/close 결과를 설명하지 못함 |
| PipeWire 라우팅만의 문제 | 직접 ALSA에서도 재현; USB 주소별 올바른 PCM 표본 확인 |
| 장치 형식 불일치/소프트웨어 resampling | native 형식 직접 재생에서도 재현 |
| aplay buffer/시작 순서만 조정하면 해결 | buffer 변경 실패; 순서 변경은 성공 장치만 바꿈 |
| 공유 TT 경로, hub/controller/endpoint 상호운용 문제 | 가장 강한 후보. 같은 가지 두 대부터 실패, 다른 가지 대조 성공 |
| 최초 PCI controller 하나의 고장만으로 설명 | 다른 controller로 허브 체인을 옮겨도 3개. 단독 설명으로 부족 |
| 전력 부족 | 미확정. 무음 스트림에서도 경쟁이 발생하므로 큰 음향 출력 부하만의 설명은 약함. 전압·전류 미측정 |
| 연장선의 신호 품질/전압 강하 | 미확정. 길이·구성별 대조와 전기 측정 없음 |
| 총 USB 대역폭 부족 | 미확정. 전체 대수보다 가지 조합이 중요하며 명시적 ENOSPC는 확인되지 않음 |

허브의 `self-powered` descriptor 또는 `MaxPower` 값은 실제 외부 어댑터 연결 상태나 전류 측정값이 아니다. 현재 세 허브의 descriptor를 근거로 전력 공급 정상/불량을 단정하지 않는다. 최초 kernel journal은 `No entries`였다. 이후 사용자 재연결 시점에는 disconnect, 재열거 및 일부 `-71` 오류가 기록됐다. 재연결 중의 오류를 안정된 재생 중 발생한 오류와 혼동하지 않는다. 원문은 환경 snapshot에 보존했다.

### 물리 경로 변경: A → B → A

| 조건 | 경로/유지 변수 | 결과 |
|---|---|---|
| 최초 | 10대 모두 NEXT 허브 체인, controller `0a:00.0` | 독립 신호 3개 |
| 허브 PC 연결 변경 | 연장선·스피커 포트 유지, controller `0c:00.3`; 상위 허브 한 단계도 감소 | tone 3개(3,6,9), 엄격한 3-marker gate 1개(6). 3/9의 중간 marker만 약해 첫·마지막 신호는 확인됨 |
| 6번 한 대 직결 | 6번 `0c:00.3-usb-0:1`, 나머지 9대는 원래 `0a:00.0` 허브 체인. 6번은 PC 옆으로 일시 이동 | 10개 스트림 유지 중 **0,4,6,9의 4개 신호** 검증 |
| 원상 복구 | 사용자가 6번을 원래 위치·허브 포트로 복구. 10개 USB 경로가 최초 목록과 일치 | **2,4,9의 3개 신호**. 6번은 다시 미검출 |

직결한 6번은 거리가 바뀌었으므로 새 위치에서 단독 녹음했다. 이 기준 대비 동시 출력 slot의 두 tone 에너지는 +0.9/-1.8 dB, SNR은 48.6/46.2 dB였다. 실제 중첩 구간의 6개 tone burst도 통과했다. 기존 원시 광대역 NCC는 먼 위치에서 감도가 낮아, 수신 신호와 probe에 동일한 500~5800 Hz 대역 제한을 추가했다. 기준 NCC 0.15는 유지했고 직결 6번 slot은 0.184였다. 기존 3개는 0.809/0.819/0.846이었다.

이 검출기 변경을 변경 전 녹음과 원본 player 녹음에도 다시 적용했다. 변경 전은 여전히 3개였고 직결 조건만 4개였다. **원래 검출 결과를 삭제하거나 임계값을 결과에 맞춰 낮추지 않았다.** 가까운 강한 신호와 동시인 광대역 코드에서는 먼 6번이 여전히 마스킹될 수 있으므로, 실제 중첩 검증은 별도 주파수의 6개 tone burst를 함께 사용했다.

근거: [컨트롤러 변경 결과](../runs/longform_10speaker_array/results/hardware/rewire01_relative_level_analysis.json), [직결 매핑](../runs/longform_10speaker_array/results/audit/rewire02_mapping.json), [직결 persistent 녹음](../runs/longform_10speaker_array/results/rewire02_persistent/result.json), [검출기 대조 및 중첩 tone 검증](../runs/longform_10speaker_array/results/usb_path_intervention_detector_check.json), [복구 후 결과](../runs/longform_10speaker_array/results/rewire03_restored/result.json).

### 어제 사용한 `play_10_speakers.py`와의 비교

`/home/yereum/proj/multi-speaker/play_10_speakers.py` 원본은 수정하지 않았다. 이 스크립트는 `paplay --latency-msec=100`으로 10개 명시 sink를 열고, 프로세스 종료 여부를 확인하지만 음향 출력 수를 검사하지는 않는다.

- 원본 CLI에 동일한 25초 식별 파일 10개를 넣고 UMA로 측정: slot 코드와 중첩 tone 모두 **3,6,9만 검출**.
- 원본의 `normalize_files` 함수로 동일 파일을 보정한 뒤 원본 CLI로 재생: 역시 **3,6,9만 검출**. 보정은 녹음 전에 실행하고 보정 WAV를 보존했다.
- 기본 입력은 `ES2004a.Array1-01`~`Array1-08`, `Array2-01`~`Array2-02`다. 이는 같은 회의를 여러 마이크로 녹음한 10개 파일이며, 10명의 독립 음원이라는 뜻이 아니다.
- 어제의 정확한 실행 옵션·토폴로지·동시 음향 녹음은 확보하지 못했다. 어제 실제 10개 캐비닛에서 소리가 났다는 가능성을 부정하지 않지만, 어제와 오늘의 차이를 확정할 자료는 부족하다.

근거: [원본 player 실측](../runs/longform_10speaker_array/results/legacy_exact/result.json), [보정 조건 실측](../runs/longform_10speaker_array/results/legacy_normalized/result.json), [원본 코드 hash 및 기본 입력 감사](../runs/longform_10speaker_array/results/legacy_player_source_audit.json).

## 3. Software changes

기존 프로젝트와 이전 결과는 보존했다. 추가 코드는 `runs/longform_10speaker_array/src/`에 있다.

| 변경/시도 | 결과 |
|---|---|
| USB 경로 기반 매핑, native ALSA 재생, 변환 비활성화 | 올바른 10개 endpoint에 PCM 전달 확인; 10음향 출력은 실패 |
| buffer 500 ms / period 125 ms | 독립 신호 3/10, 개선 없음 |
| PipeWire 명시 sink 지정 | 독립 신호 3/10, 개선 없음 |
| 모든 스트림 지속 유지 + 시간 분리 probe | 독립 신호 3/10, 음향 중첩 설명을 배제하는 근거 확보 |
| 시작 순서·열기/닫기 조절 | 우선권이 이동함을 재현; 동시 독립 출력 해결책은 아님 |
| speaker PCM volume 80% → 100% | 사용자 요청 반영. 보고된 gain -6.36 → -0.94 dB. 10대 문제는 해결되지 않음 |
| `collect_usb_audio_trace.py`, `analyze_usb_trace.py` | 관리자 인증 후 대상 스피커 ISO OUT만 수집·분석. 키보드 등 다른 endpoint는 파일에 저장하지 않음 |
| collector 종료 조건 수정 | 최초 blocking read 때문에 30초 요청이 약 110초 wall time까지 연장됨. 0.1초 디지털 무음으로 깨워 종료. 향후 nonblocking read 사용; 수정 버전의 실장비 재실행은 아직 없음 |
| `usb_stream_isolation_test.py` 저장 오류 수정 | numpy bool 직렬화 및 분석 전 실행 metadata 저장 보완. 최초 실험은 보존 파일로 재분석 |
| `usb_open_close_test.py` | 3개의 32초 실장비 대조 완료. 프로세스 모두 exit 0, 보고된 underrun 없음 |
| `usb_rewire_validation.py` | controller 변경 후 동일 probe 재검사 완료. 10개 출력은 해결되지 않음 |
| `legacy_player_validation.py` | 원본 player 및 원본 loudnorm 함수 조건 실측 완료. 각각 독립 신호 3개 |
| `analyze_usb_path_intervention.py` | 위치 변경에 따른 수신 대역 제한 검사 추가; 이전 녹음에도 적용. 직결 조건의 4번째 신호 검증 |
| `cabinet_listen_test.py` | 스피커별 번호를 말하는 합성 식별 파일 준비 완료. 근접 청취 시험은 아직 실행하지 않음 |

성공한 소프트웨어 해결책은 아직 없다. 동시 출력을 순차 재생으로 바꾸는 것은 목표를 만족하지 않아 해결책으로 처리하지 않았다. 커널 교체, USB 드라이버 재로딩, 전역 PipeWire 설정 변경은 수행하지 않았다. capture mixer는 각 측정 전 상태를 저장하고 종료 후 복원했다. speaker volume의 이전/이후 값도 `results/audit/playback_volume_*`에 보존했다.

## 4. Physical changes required

**컨트롤러 변경과 한 대 직결 대조는 이미 수행했다.** 허브 체인 전체를 다른 controller로 옮기는 것만으로는 해결되지 않았고, 한 스피커를 공통 경로에서 분리했을 때 실제 4개로 개선됐다. 최종적으로 원래 연결·배치를 복구했다.

현재 장치에서 확인한 별도 컨트롤러 후보:

| USB 2 bus | PCI controller | 현재 스피커 연결 |
|---|---|---|
| 1 | `0000:0a:00.0` | 10대 모두 |
| 3 | `0000:0c:00.3` | 없음 |
| 5 | `0000:0c:00.4` | 없음 |
| 7 | `0000:0d:00.0` | 없음; 외부 포트 접근 가능 여부 미확인 |

사용자가 옮긴 본체 포트는 실제 `0c:00.3`/bus 3으로 확인했다. 스피커 위치를 유지한 개별 직결은 케이블 길이 때문에 불가능하여, 이번 원인 대조에 한해서 한 대를 PC 옆으로 옮겼다. 이 녹음은 30cm 원형 배열의 공간 성능 실험으로 사용하지 않는다. 연장선을 전부 제거하라는 조건을 반복해서 요구하지 않는다.

10개로 확대하려면 같은 문제가 나는 공유 경로를 분산하거나 교체해야 한다. 다음 대조용으로 **다른 MTT 지원 USB 허브를 확보해 같은 가지에서 실패했던 두 스피커를 연결**하는 것이 적절하다. 외부 전원 여부와 MTT 지원 여부를 각각 확인하고, 대여 장비 등으로 먼저 두 대를 검증한다. 전원 공급형이라는 사실이나 USB 3.x 표기만으로 해결을 보장하지 않는다. 두 대 성공 후 4/6/8/10대로 늘려야 한다. MTT 허브 대조가 없으므로 특정 제품을 확정 해결품으로 추천하지 않는다.

전원 문제를 구별하려면 외부 어댑터의 실제 연결/정격 확인과 부하 중 USB 전압·전류 측정이 필요하다. 아직 수행하지 않았다. 허브·스피커 제조사 문의 또는 하드웨어 USB 분석기는 controller 변경/가지 분리 대조 이후에도 남는 문제를 확정할 수 있는 후속 수단이다.

## 5. Validation results

아래는 **독립 신호 수**이며 실제 발음한 캐비닛 수를 뜻하지 않는다. 기존 시험을 재사용했고, 새 개입에 필요한 시험만 추가했다.

| 요청 장치 수/조건 | 장치 집합 | 코드+시간 검증 | tone 검증 | 검출 인덱스 |
|---|---|---|---|---|
| 1, 각 장치 개별 | 0~9를 각각 | 각각 1/1 | 각각 1/1 | 10대 모두 개별 통과 |
| 2, 다른 가지 | 0,4 | 2/2 | 2/2 | 0,4 |
| 2, 같은 가지 | 0,1 | 1/2 | 1/2 | 1 |
| 3, 가지별 하나 | 0,4,7 | 3/3 | 3/3 | 0,4,7 |
| 4 | 0,4,7,1 | 3/4 | 3/4 | 1,4,7 |
| 5 | 0,4,7,1,5 | 3/5 | 3/5 | 1,4,7 |
| 6 | 0,4,7,1,5,8 | 3/6 | 3/6 | 0,4,7 |
| 8 | 0,4,7,1,5,8,2,6 | 3/8 | 3/8 | 0,4,7 |
| 10, scale | 0,4,7,1,5,8,2,6,9,3 | 3/10 | 3/10 | 0,5,7 |
| 10, initial | 0~9 | 3/10 | 3/10 | 2,6,7 |
| 10, buffer 변경 | 0~9 | 3/10 | 3/10 | 1,4,8 |
| 10, PipeWire | 0~9 | 3/10 | 3/10 | 3,5,8 |
| 10, persistent + 무중첩 slot, 100% volume | 0~9 | slot code 3/10 | slot dual-tone 3/10 | 1,6,8 |
| 10, 다른 controller | 0~9 | strict 1/10; 첫/마지막 3개 | 3/10 | tone: 3,6,9 |
| 10, 원본 player | 0~9 | slot code 3/10 | 중첩 6-tone 3/10 | 3,6,9 |
| 10, 원본 player + 음량 보정 | 0~9 | slot code 3/10 | 중첩 6-tone 3/10 | 3,6,9 |
| 10, 6번 한 대 직결 | 0~9 | 대역 제한 slot code 4/10 | 중첩 6-tone 4/10 | 0,4,6,9 |
| 10, 원래 허브로 복구 | 0~9 | slot code 3/10 | slot dual-tone 3/10 | 2,4,9 |

근거: [기존 전체 요약](../runs/longform_10speaker_array/results/hardware_summary.json), [실행 목록](../runs/longform_10speaker_array/results/hardware/runs.json), 아래 물리 대조 결과. slot의 code/tone 존재 판정은 기존 3-marker 시간 gate와 동일한 지표로 혼동하지 않는다.

높인 음량 시험의 예외도 보존했다. `highgain10`에서는 0,4,9번의 첫/마지막 marker가 강했지만 중간 marker NCC가 약 0.13으로, 엄격한 3-marker gate는 0/10이었다. 이는 실제 출력 0대라는 뜻이 아니다. `highgain7` 단독 한 번은 미검출, 이후 `highgain3`은 0,4,7 모두 통과했다. 이러한 일시적 문제를 성공 통계에서 숨기지 않는다.

### UMA 수집 유효성

- persistent slot 시험: 29.000초, 464,000 frame/채널, 16채널, 16 kHz.
- open/close 시험 3개: 각각 32.000초, 512,000 frame/채널, 16채널, 16 kHz.
- 네 녹음 모두 모든 채널에 데이터가 있고 디지털 clipping fraction 0. 동일 데이터가 복제된 채널 쌍도 없었다.
- 29초 시험의 최대 peak는 약 0.01083 FS(-39.3 dBFS). 마이크 clipping이 7개 신호 부재를 설명하지 않는다.
- 녹음 파일의 예상 frame 수 및 저장 채널 bit-exact 검증은 통과했다. 이것만으로 USB 입력의 모든 순간에 샘플 손실이 전혀 없었다고 증명하지 않는다.
- 스피커 앰프의 아날로그 왜곡/THD는 별도 측정하지 않았다. volume 100%와 source peak는 다른 값이다.

근거: [29초 수집 검증](../runs/longform_10speaker_array/results/audit/usb_stream_isolation_validity.json), [open/close 수집 검증](../runs/longform_10speaker_array/results/usb_open_close/validity_summary.json).

### 최종 검증 gate

| 항목 | 상태 |
|---|---|
| 10개 독립 소프트웨어 스트림 | 요청/PCM 표본/완료 기록 확인 |
| 10개 독립 동시 음향 출력 | **실패** |
| 수정 후 10명 음성 파일 매핑 검증 | 선행 gate 미통과로 미실행 |
| UMA 16채널 진단 녹음 | 완료 |
| 10대의 30분 이상 안정성·offset/drift | 선행 gate 미통과로 미실행. 짧은 시험을 장시간 성공으로 대체하지 않음 |

## 6. Final status

**PARTIALLY RESOLVED — 한 대 직결로 독립 동시 신호 4개까지 개선·검증했지만, 10개 출력은 아직 달성하지 못했다.**

최종 원상 복구 상태는 다시 3개다. 응용프로그램의 파일 할당이나 단순 음향 중첩 검출보다 **동일한 TT 공유 USB 가지의 동시 스트림 처리 경로**로 상당히 좁혀졌다. 우회 효과는 확인했으나 허브 내부 결함, 전력·연장 경로, 공통 드라이버·펌웨어 상호운용을 부품 수준에서 분리하지 못했다. 장시간 대화 연구는 사용자 지시에 따라 중단했고 기존 녹음과 결과는 보존했다.

## 7. Next action

**NEXT를 대체할 대조용 MTT 지원·외부 전원 USB 허브 하나를 확보한다.** 먼저 현재 같은 가지에서 실패하는 두 대를 연결하여 두 독립 신호가 검출되는지 측정한다. 그 결과에 따라 10대 배선 구성을 결정한다. MTT 구조와 전원은 별개이며, 대조 전에는 해결을 보장하지 않는다.

필요시 사람이 각 캐비닛의 실제 발음을 확인할 준비도 되어 있다. 아래 명령은 원본 player로 각 스피커가 자기 번호를 반복하게 하고 UMA 16채널을 수집한다. **파일 준비만 완료했고 이 청취 시험은 아직 실행하지 않았다.** 번호는 USB 경로 정렬의 1~10이며 보고서의 0~9 인덱스보다 1 크다. 근처 다른 스피커의 소리를 해당 캐비닛의 출력으로 착각하지 않도록 실제 발음 위치와 번호를 함께 확인해야 한다.

```bash
cd /home/yereum/proj/multi-speaker/motivation_exp
source env.sh
.venv/bin/python runs/longform_10speaker_array/src/cabinet_listen_test.py --concurrent
```

재현 자료: [실험 manifest](../runs/longform_10speaker_array/experiments/experiment_manifest.csv), [코드·입력·결과 해시](../runs/longform_10speaker_array/experiments/usb_artifact_hashes.json). 청취용 합성 번호 음성은 calibration 자료이며 10명의 실제 화자 데이터가 아니다.
