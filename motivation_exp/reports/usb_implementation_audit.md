# USB 동시 출력 구현 재감사 — 2026-11-05

**결론: 구현 결함과 검출 취약점은 있었다. 그러나 이를 바로잡고 기존 구현을
우회한 대조에서도 같은 내부 허브의 독립 출력 실패가 재현됐다. 허브 자체가
고장났거나 Single-TT 설계 때문에 필연적으로 실패한다고 확정하지 않는다.**

이번 작업은 USB 원인 분석에 한정한다. 30분 10화자 물리 녹음이나 장시간
안정성을 완료한 결과가 아니다. 허브·배치·커널·드라이버를 바꾸지 않았다.
스피커 hardware PCM 25%(-21.47 dB)를 유지했다. 새 신호의 digital peak는
잡음 코드 0.04, 짧은 tone 0.012로 이전 quiet 시험의 0.06보다 낮다.
이 값은 음압계로 측정한 SPL이 아니다.

## 1. 검토한 구현과 발견한 문제

원본 `play_10_speakers.py`, 기존 hardware_validation/open-close/usbmon 분석,
새 ctypes ALSA backend, dynamic scheduler, USBFS C 전송과 acoustic validator,
실제로 저장된 PCM·WAV·원시 녹음·프로세스 로그를 확인했다.

| 항목 | 발견 및 조치 | 이전 3/10 판정에 대한 영향 |
|---|---|---|
| 과거 usbmon 주소 매핑 | 저장된 ALSA card 번호를 **현재** sysfs에서 찾았다. 재연결 후 재분석하면 다른 장치/주소를 참조할 수 있다. 저장된 trace 주소와 당시 물리 경로만 사용하도록 수정했다. | 수정 후 10대 모든 통계가 기존 결과와 동일했다. 이번 기존 결과를 뒤집지는 않는다. |
| Dynamic scheduler 입력 rate | Event의 sample_rate가 16k여도 backend는 48k로 재생할 수 있었다. 실행 전 48k mono·유효 device·유한값·시각 검사를 추가했다. | 해당 물리 진단 입력은 모두 48k였다. 이번 실패의 설명이 되지는 않지만 다른 입력에서는 시간축을 손상시킬 실제 결함이다. |
| 초기 native drain 처리 | 기존 첫 native 실험 6개는 모든 프레임 제출 뒤 SETUP 상태의 종료 처리를 놓쳐 timeout을 기록했다. 이전에 수정된 내용과 원시 로그를 다시 확인했다. | 정상 종료 실험으로 취급하면 안 된다. 독립 stock aplay 대조로 이 cleanup 구현을 우회했다. |
| 짧은 코드의 raw NCC 최대값 | 낮은 음량에서 사무실 배경음이 최대값을 차지하거나 분모를 키워 단독 출력도 탈락했다. 단일 peak/고정 threshold를 그대로 신뢰할 수 없다. | 새 독립 검사의 최초 판정은 무효로 남긴다. 대역 제한·코드 간 시간 간격·미전송 코드 대조를 사용하는 별도 분석으로 검증했다. |
| 표준 arecord 우회 시 마이크 상태 | 기존 녹음 wrapper는 16개를 켜고 종료 후 원래 mixer 상태를 복원한다. 이를 우회한 최초 stock 시험은 원래 설정인 4개만 켜져 있었다. | 이번 최초 stock 시험 8건은 16채널 유효 대조로 사용하지 않는다. 기존 wrapper 녹음 전체를 무효로 만드는 발견은 아니다. 이후 모든 채널 활성화·복원과 원시 zero-channel 검사를 수행했다. |

수정 전 파일은 [before_changes](../runs/next510uhp_solution/implementation_audit/before_changes/)
에 보존했다. 원본 `play_10_speakers.py`는 변경하지 않았다.
새 stock 분석을 녹음 종료 전에 한 번 실행해 아직 없는 파일에서 중단된 실행도
있었다. 해당 분석은 결과를 생성하지 않았다. completion 파일 확인을 추가하고
모든 녹음이 닫힌 후 분석했다. 이를 장치 실패로 계산하지 않는다.

## 2. 장치 매핑과 실제 PCM의 재검증

- 현재 sysfs에서 대상 USB 물리 경로 → ALSA card를 직접 찾았다. PipeWire
  sink 이름, 공통 serial, 과거 card 번호를 재사용하지 않았다.
- 저장된 usbmon metadata로 과거 주소를 다시 구성했다. **각 장치 4,199회
  submission/completion**, 검사한 비영 PCM payload 조각 **1,280/1,280 일치**,
  이전 장치별 통계와 전부 동일했다. 전체 PCM byte stream 복원은 아니다.
- USBFS의 실제 저장 PCM을 다시 읽고 분석 probe와 비교했다. 8개 probe의
  상관계수 최솟값 **0.99999993**이었다. 양 stereo 채널은 동일한 신호였다.
- ctypes의 PCM format/access/frame 단위와 C libusb의 device handle·buffer
  소유·재제출 경로에서 현재 관찰 결과를 설명하는 잘못된 장치 공유나 단위
  변환 오류는 찾지 못했다. 이것이 모든 오류가 없다는 증명은 아니다.
- USBFS prototype은 ISO packet actual_length를 별도 기록하지 않는다.
  completion/status만으로 장치 수신이나 음향 출력을 확정할 수 없다.

[usbmon 재분석](../runs/next510uhp_solution/implementation_audit/usb_packet_revalidated.json),
[통계 비교](../runs/next510uhp_solution/implementation_audit/trace_comparison.json),
[PCM/template 비교](../runs/next510uhp_solution/implementation_audit/usbfs_source_consistency.json).

Linux 문서도 usbmon이 HCD에 제출되는 요청을 관찰하므로 HCD 오류가 있으면
실제 버스 동작과 다를 수 있다고 명시한다. 그러므로 정상 usbmon을 근거로
커널/호스트 컨트롤러를 배제하지 않는다.
[Linux usbmon 문서](https://docs.kernel.org/usb/usbmon.html).

## 3. 기존 구현에 의존하지 않는 새 음향 대조

[independent_stock_test.py](../runs/next510uhp_solution/implementation_audit/independent_stock_test.py)
는 기존 player, scheduler, ctypes backend, 녹음 wrapper를 import하지 않는다.
표준 `aplay -D hw:C,0`와 `arecord -D hw:C,0`만 호출했다. 재생 native48k
stereo S16_LE, 수집16k 16ch S32_LE다. 프로세스별 command·PID·PCM 상태·
hw_params·mixer·입력 hash·raw WAV를 보존했다. 이전 공간 응답(IR), DOA,
beamforming, 예상 시작 시각의 좁은 검색 창을 사용하지 않았다.

최초 120ms 코드와 raw NCC 판정은 단독 대조를 통과하지 못했다. 이를 근거로
동시 출력 실패를 주장하지 않는다. 음량을 높이지 않고 코드를 400ms로 늘린
`stock_run_v3`에서 16채널 전체가 유효했고, 모든 단독 대조가 별도 sequence
분석을 통과했다. 대역은650–4800Hz이며 각 채널의 상관값을 따로 계산하고,
원래 1초 코드 간격을 유지한 채 전체 녹음을 검색한다. 마이크 간 위상 합산은 없다.

아래 수치는 세 코드의 일관된 간격에서 계산한 정규화 상관 점수다.
단독 대조의 미전송 코드 최대값0.06857에1.5를 곱한 **0.10285**를 진단 gate로
사용했다. 통계적 false-alarm 확률을 인증한 threshold는 아니다.

| 조건 / 장치 open 순서 | 코드 A | 코드 B | 미전송 코드 최대 | 판정 |
|---|---:|---:|---:|---|
| 장치0 단독 A | 0.212 | 0.064 | 0.069 | A 확인 |
| 장치1 단독 B | 0.058 | 0.225 | 0.059 | B 확인 |
| 장치4 단독 B | 0.059 | 0.161 | 0.065 | B 확인 |
| 같은 가지 0:A → 1:B | 0.155 | 0.064 | 0.068 | A만 확인 |
| 같은 가지 1:B → 0:A | 0.058 | 0.195 | 0.065 | B만 확인 |
| 같은 가지 0:B → 1:A, 신호 교환 | 0.060 | 0.091 | 0.062 | **INCONCLUSIVE**: B의 시각은 맞지만 gate 미달 |
| 다른 가지 0:A → 4:B | 0.253 | 0.248 | 0.067 | A와 B 확인 |
| 같은 가지 0:무음 → 1:B | 0.064 | 0.062 | 0.069 | B 확인 못함; 첫 음원에 의한 음향 masking 설명 불충분 |

신호 교환 조건의 약한 결과를 성공으로 승격하지 않았다. `aplay`·`arecord`
종료 코드는 모든 조건에서0이었다. acoustic 판정과는 별도다.

![독립 대조 결과](../runs/next510uhp_solution/implementation_audit/independent_control_results.png)

[원시 기록과 명령](../runs/next510uhp_solution/implementation_audit/stock_run_v3/),
[점수·음성 채널 상태](../runs/next510uhp_solution/implementation_audit/stock_run_v3/sequence_analysis.json),
[대조 기반 판정](../runs/next510uhp_solution/implementation_audit/control_calibrated_results.json).

총19개의8초 진단 녹음을 보존했다(152초, 장시간 안정성 시험 아님).
이 중 최초8개는4개 마이크만 활성화되어 있었고, 이후11개는16개 모두 유효했다.
모든 파일은128,000frames/channel이며 디지털 clipping sample은0이다.
파형·정상 종료만으로 wire-level dropped frame 부재를 증명하지는 않는다.
[전체 capture manifest](../runs/next510uhp_solution/implementation_audit/capture_manifest.json).

## 4. 기존 USBFS 녹음도 새 방식으로 재분석

이전 measured IR와 좁은 시각 창을 제거하고, raw16ch에서 전체 구간의
4개 코드 간격을 검색했다. 실제 새 USBFS/driver-detach 시험은 하지 않았다.

| 기존 시험 | 장치0 점수 | 장치1 점수 | 미전송 코드 최대 |
|---|---:|---:|---:|
| 초기화0→1 / 제출0→1 | 0.423 | 0.106 | 0.112 |
| 초기화1→0 / 제출1→0 | 0.109 | 0.400 | 0.111 |
| 초기화0→1 / 제출1→0 | 0.378 | 0.105 | 0.109 |
| native48k 복귀 대조 | 0.452 | 0.103 | 0.109 |

원래와 같은 장치의 코드만 뚜렷했다. 이는 검출 구현에 대한 교차 검증이며,
같은 UMA 녹음을 사용하므로 독립적인 물리 센서 증거라고 표현하지 않는다.
[재분석](../runs/next510uhp_solution/implementation_audit/usbfs_acoustics_without_ir.json).

장치1 단독 녹음의 실제 코드 구간을 무음 경쟁 조건의 녹음에 디지털로 삽입한
민감도 대조도 수행했다. gain1과0.5에서는 B가 검출됐지만0.25와0.1에서는
gate를 통과하지 못했다. 이는 **합성 대조**이며 원래 배경 소음도 포함한다.
일정 수준 이하의 약한 출력까지 배제하거나 실제 스피커가 절대 무음이라고
증명하지 않는다.
[민감도 검사](../runs/next510uhp_solution/implementation_audit/synthetic_injection_sensitivity.json).

## 5. 허브가 아닌 원인은 얼마나 남아 있는가?

- **우리 player/scheduler/ctypes의 공통 구현 오류:** 새 stock 유틸리티 대조가
  같은 현상을 재현하여 주원인 가능성이 낮아졌다.
- **기존 detector의 공간 템플릿·좁은 시간 창:** 두 요소를 제거한 재분석에서도
  재현됐다. 단, 저음량에서 약한 신호를 놓칠 가능성은 실제로 확인했다.
- **ALSA/PipeWire에만 있는 문제:** 이전 USBFS 대조도 재현되어 가능성이 낮다.
  USBFS도 같은 커널 HCD와 host controller를 사용하므로 커널을 배제하지 못한다.
- **Linux/xHCI 구현 또는 설정 문제:** 여전히 가능하다. 동일 허브·장치를 다른
  커널에서 비교하지 않았다.
- **Jieli 오디오 장치 펌웨어와 동일 Full-Speed 경로의 호환성:** 여전히 가능하다.
  허브가 정상 USB 전송을 해도 장치가 잘못 처리하는 경우를 분리하지 못했다.
- **허브 칩/TT 구현:** 유력한 조사 범위지만 단일 원인으로 확정하지 않았다.
- **전력:** 사용자 확인이 불가능하고 실측도 없으므로 미확인이다.

Single-TT는 여러 장치의 자원을 공유하는 구조이며, 한 스트림만 가능하다는
일반 법칙이 아니다. 현재 관찰은 이 특정 호스트·허브·장치 조합의 현상이다.

구매·허브 교체 없이 커널 가설을 더 분리할 수 있는 구체적인 다음 대조는
**같은 연결 그대로 기존에 설치된 이전 커널로 부팅하여 동일 시험을 비교**하는
것이다. 현재 실행 중인 커널은`7.0.0-42-generic`, `/boot`에
`7.0.0-38-generic`도 있다. 재부팅은 다른 작업에 영향을 주므로 이번에는
수행하거나 예약하지 않았다. 이전 커널에서 성공하면 현상에 커널 의존성이
있다는 강한 근거가 되며, 실패해도 허브 단독 원인의 증명은 아니다.

## 6. 수정과 복구 확인

- [수정된 과거 trace 분석기](../runs/longform_10speaker_array/src/analyze_usb_trace.py)
  는 과거 결과를 덮어쓰지 않는 새 output을 사용한다.
- [수정된 scheduler](../runs/next510uhp_solution/src/usb_dynamic_stream_scheduler.py)
  는 잘못된 입력을 PCM open 전에 거부한다.
- [7개 회귀 검사](../runs/next510uhp_solution/implementation_audit/test_regressions.py)
  모두 통과했다. 재연결된 card 번호와 잘못된 rate/shape/device/time 입력을
  포함하며, 이 검사는 소리를 출력하지 않는다.
- 기존 재생·녹음 작업을 종료하지 않았다. 새 시험의 자식 프로세스만 관리했다.
  capture switch는 시험 전의4개 활성 상태로 복원했고 스피커 음량은25%를
  유지했다. 최종 확인에서 active PCM은0개였다.
- 기존18개 USB 실험 manifest와 이전 보고서 본문은 보존했다. 이번19개
  진단과 합성/오프라인 분석은 별도 audit 디렉터리에 기록했다.

**상태: 10개 동시 독립 출력은 여전히 UNRESOLVED. 구현 무결성을 더 확인했고,
검출 실패 가능성의 일부를 정량화했지만 허브 자체의 불량을 확정하지 않았다.**
