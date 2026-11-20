# NEXT-510UHP 유지 조건의 USB 재생 해결 작업

현재 **UNRESOLVED**. 동적10대 순차 코드60/60 및 다른 가지2·3대 중첩을
실측했다. 같은 가지 중첩은 native ALSA와 직접 USBFS에서 실패한다.
초기화 순서를 바꾸면 승자가 바뀌지만 USB 데이터 제출 순서만 바꾸면 바뀌지 않는다.
장시간10화자 실제 녹음 성공을 주장하지 않는다.

상세 결과: [next510uhp_solution.md](../../reports/next510uhp_solution.md).

## 구현

| 코드 | 기능 / 상태 |
|---|---|
| `src/usb_topology_analyzer.py` | 실제 USB 경로, descriptor, TT, native format, driver 상태; 실행 완료 |
| `src/usb_concurrent_audio_test.py` | explicit ALSA start, phase, buffer, freewheel 대조; 실행 완료 |
| `src/usb_dynamic_stream_scheduler.py` | deadline·PCM lifecycle·자원 충돌 검사·취소·로그; quiet 실제 검증 |
| `src/speaker_device_assignment_optimizer.py` | 기존35분962발화의 정확한 overlap 그래프/2,100분할 탐색; 실행 완료 |
| `src/longform_10speaker_player.py` | 전체 타임라인 준비, 원본 발화 누락 없는 사전검사; 현재자료 재생 gate 실패 |
| `src/uma16_playback_validator.py` | 실측16채널 transfer template 기반 저음량 코드 검출 |
| `src/usbfs_pair_test.c` | 승인된 두 스피커만 ALSA를 우회해 USBFS ISO 전송; 실행 완료 |
| `src/grant_scoped_usbfs_access.py` | 로컬 sudo 인증, 두 USB node만 임시 허용·원상 복구 |

## 조용한 분석 재실행

프로젝트 루트에서:

```bash
source env.sh
.venv/bin/python runs/next510uhp_solution/src/longform_10speaker_player.py \
  --profile runs/next510uhp_solution/results/short_probe_latency_profile.json \
  --label new_preflight_label
```

기본값은 **소리가 나지 않는 사전검사**다. 같은 label의 결과가 있으면 덮어쓰지 않는다.
`--execute`도 충돌·source 품질·실측 profile 및 speech boundary 검증을 통과해야 한다.
35분 소스를 짧은 독립 장면으로 바꾸거나 충돌 발화를 지우지 않는다.
현재 Buw001은 clean10source 조건을 만족하지 않는 pseudo-stem 평가자료다.

## 음향 실험 유의점

사용자가 낮은 음량을 요청했다. 현재10대 PCM은25%이며, `audio_guard()`는
이보다 높은 장치 설정이나 기존 active PCM을 발견하면 새 재생을 거부한다.
기존100%로 자동 복원하지 않는다. 측정된 dBFS는 방 안의 dB SPL이 아니다.
native input48kHz stereo와 UMA capture16kHz16ch를 구분한다.

USBFS는 driver interface를 잠시 분리하므로 일반 재생 명령으로 실행하지 않는다.
이번에 승인된 범위는 원래 index0·1의 두 장치다. 모든 장치 대상으로 확대할
승인을 받은 것으로 간주하지 않는다. 테스트 후 driver, native48kHz, quiet25%,
USB node ACL 복구를 확인했다.

32/16kHz USBFS는 **실패한 비표준 형식 대조 코드**이며 운영 재생 모드가 아니다.
USB 전송 완료0error를 음향 성공으로 해석하지 않는다.

짧은 코드 profile은 speech 시작/끝 보존과30분 drift를 검증하지 않았다.
실제 speech pilot 후 `speech_boundary_validated`가 확인되어야 장시간 재생한다.
초기 native 시험의 drain 종료 판정 버그와 첫 권한 helper 완료 파일 권한 버그는
원본 로그에 남아 있고 후속 코드에서 수정했다. 보고서에서 하드웨어 실패와 구분했다.

## 대체 연결의 사전계산

`results/existing_pc_parallel_candidate.json`: 기존 허브에5대(2/2/1)를 남기고
5개의 추가 독립 PC 경로를 확보한다는 **가정**에서 모든 발화/preroll 충돌0.
실제 PC 포트·케이블 도달 거리·음향 출력은 미검증이다. 구매를 요구하는 안이 아니다.
실제 변경 시 physical speaker label과 새 USB path를 다시 연결해야 한다.

원본 WAV, metadata, 시드, 호출 시간, PCM 오류, 판정 결과는 `results/`와
`data/`에 보존했다. `experiments/experiment_manifest.csv`와 `artifact_hashes.csv`는
재현에 필요한 파일과 SHA-256을 기록한다. ASR/LLM 모델 실행은 이 작업에 없다.
