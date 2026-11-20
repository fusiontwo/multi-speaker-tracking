UMA-16 v2 소프트웨어 제어 범위 실측 — 2026-11-06

현재 펌웨어에서 확인한 제어 범위는 **16채널 개별/공통 감쇠·mute, 전체 표본율 선택**이다. 양의 gain boost, 센서 자체의 아날로그 감도, 채널별 지연·위상, AGC 또는 내부 beamforming 제어는 확인하지 못했다. 미공개 HID와 firmware 변경 가능성까지 조사 완료한 것으로 해석하지 않는다.

- [실측 보고서](../../reports/uma16_hardware_control_limits.md)
- [연속 녹음 gain 분석](results/live_gain/analysis.json)
- [16채널 gain 측정 CSV](results/live_gain/gain_measurements.csv)
- [원본 63초 녹음](results/live_gain/raw.wav)
- [무출력 대조 녹음의 채널 8 spike 분석](results/ambient_control/isolated_impulse_analysis.json)
- [감쇠 및 채널별 결과 그림](plots/gain_and_channels.png)
- [실시간 10 Hz 변경 그림](plots/live_gain_10hz.png)
- [종료 후 복원 확인](results/final_state.json)

기록된 원본은 변경하지 않는다. 아래 두 명령은 저장된 자료만 분석하며 장치를 열거나 소리를 재생하지 않는다.

```bash
.venv/bin/python runs/uma16_control_limits_20261106/src/analyze_live_gain.py
.venv/bin/python runs/uma16_control_limits_20261106/src/analyze_ambient_control.py
```

하드웨어 시험 코드는 `src/control_audit.py`, `src/ambient_control.py`, `src/buffer_audit.py`에 있다. 실행 중인 PCM이 있으면 거부하고, 매 단계의 mixer 상태를 백업한 뒤 finally에서 복원한다. 결과 경로 재사용은 일부 단계에서 거부하므로 새 실험에는 별도 실행 디렉터리를 사용한다. 재생 시험은 USB 경로를 재확인하며 스피커의 기존 볼륨이 25% 이하일 때만 실행한다. 고정된 절대 SPL을 보장하는 설정은 아니다.
