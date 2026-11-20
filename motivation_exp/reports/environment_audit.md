# Environment audit — 2026-11-05

## Completed and verified

- 작업 디렉터리 `/home/yereum/proj/multi-speaker/motivation_exp`는 시작 시 비어 있었다. 상위 Git HEAD: `220450ee96e8c295a9d3e4873f3bfb141fbcfe03`. 기존 변경·삭제가 많아 상위 파일은 수정하지 않았다. 새 소스와 결과의 hash를 함께 보존한다.
- 기존 `../uma-channel-manipulation/uma_recorder/capture.py`, `alsa.py`, `audio.py`의 캡처·sample 검증을 재사용했다. `../play_10_speakers.py`의 USB sink discovery와 USB 경로 정렬도 재사용했다. 기존 playback은 sample 동기화를 보장하지 않는다고 스스로 명시한다.
- AMD Ryzen 7 9800X3D, 8 cores/16 threads, RAM 약 60 GiB, RTX 5080 약 16 GiB, driver 580.178.04. PyTorch 2.14.1+cu130의 sm_120 지원과 실제 CUDA inference 확인. 초기 여유 디스크 약 87 GB.
- UMA16v2 `hw:CARD=UMA16v2,DEV=0`, USB UAC2 capture endpoint: S32_LE, 16ch, advertised 24 significant bits, 16 kHz 지원. PipeWire 기본 source는 48 kHz였으므로 실험 캡처는 direct ALSA 16 kHz를 사용했다.
- 최초 mixer에서 활성 채널은 **3, 5, 12, 14**뿐이었다. 각 검증 시 16개 채널을 0 dB로 활성화하고 이전 mixer 값을 복원했다. output mixer는 변경하지 않았다.
- 최초 10초 캡처: **160000 frames × 16 channels @ 16000 Hz**, clipping 0, 완전 동일한 채널 쌍 0. 기존 recorder의 PCM hash와 mono deinterleave sample 일치 확인. `results/hardware/*/metadata.json`, `capture.log`, `report.txt`에 원본이 있다.
- USB Jieli UACDemoV1.0 **10개**가 각각 ALSA card와 PipeWire sink로 인식된다. 각 장치는 48 kHz, stereo S16_LE만 advertise한다. 같은 serial 문자열이 반복되므로 USB bus path로 식별한다. UMA와 playback의 sample rates는 서로 다르며 녹음 중 resampling은 하지 않았다.
- 동일 WAV의 paired 대조에서 **개별 출력 10/10**, **10개 동시 출력 3/10**의 probe가 음향적으로 검출됐다. 검출된 동시 장치는 0-based [3, 5, 7]. 모든 출력 명령은 정상 종료. 이는 OS device enumeration과 실제 독립 음향 출력의 차이를 보여준다. 원인을 USB bandwidth 하나로 단정하지 않는다.
- 사용자 배치: UMA 중앙, 10개 스피커가 아주 가까이 모인 대략적인 원형, 공용 연구실 테이블. 거리·각도는 미측정. 검증된 sequential speech replay는 rotation 0, 3의 두 source-device mapping에서 각 10발화의 marker를 통과했다.

## Partially tested / constraints

- 단일 USB endpoint의 interleaved frames와 파일 분리 보존은 확인했다. 물리 마이크 번호→보드 좌표 대응, 채널별 전자/음향 phase calibration은 미검증이다. 공개 4×4 42 mm 좌표는 Level A 시뮬레이션에서만 사용한다.
- 최대 수분 길이 캡처만 실행했다. 시간 단위 안정성, 실제 USB packet loss 부재, 장시간 oscillator drift는 입증하지 않았다. WAV 샘플 개수만으로 이를 입증하지 않는다.
- 보정 offset은 host buffering + acoustic propagation을 포함한다. 4-marker 보정은 앞 3개 fit, 마지막 1개 holdout; 실패한 장치의 drift 추정값은 결과로 채택하지 않는다. Speech replay는 2-marker fit이므로 잔여 오차를 독립 검증한 것으로 취급하지 않는다.
- ALSA에는 채널별 `Mic Capture Volume` −127…0 dB와 mute가 노출된다. [제조사 매뉴얼](https://www.minidsp.com/images/documents/UMA-16%20v2%20User%20Manual.pdf)은 digital MEMS/PDM→PCM 구조를 설명한다. **채널별 아날로그 preamp gain 제어는 확인되지 않았다.** USB attenuation, 소프트웨어 digital gain, beamforming weight를 구별한다. 광고된 24 bits와 실제 하위 byte 패턴이 다르므로 32-bit WAV를 32-bit ADC 정밀도로 해석하지 않는다.
- 기존 ICSI 약 40 GB, AMI subset 약 847 MB. ICSI download log는 1,001개 중 1,000개 완료, Bdb001/chanE.sph 누락. 이번 회의에는 영향 없음. 자연 10화자 회의는 있지만 10명 모두의 clean source는 없다.
- 설치·실행: Silero VAD, SpeechBrain ECAPA + spectral clustering, public GSS 및 WPE, Whisper large-v3-turbo CT2. 전체 TS-SEP/CHiME challenge recipe, overlap-aware diarization, neural TSE는 실행하지 않았다. [문헌/availability 표](literature_review.md) 참조.

## Blocked

현재 연결에서 **10개 상시 출력 스트림을 사용하는 유효한 physical overlap scene**. 같은 WAV 대조 결과 때문에 해당 자료를 10화자 speech recovery 지표로 평가하지 않았다. 다음 물리 작업은 일부 USB 스피커를 다른 host USB controller/root bus로 분산 연결하고 동일 대조를 재실행하는 것이다. 사용자 손으로 연결 변경이 필요하다. 이 조치가 문제를 해결한다는 보장은 아직 없다.

## Reproducibility

`results/audit/environment.json`, `artifact_hashes.json`, `physical_layout.json`, `playback_matched.json`, `playback_scaling.json`에 원본 증거. Python/패키지 snapshot은 `requirements.lock.txt`. 실행 방법은 [README](../README.md). 외부 유료 API·cloud compute·대규모 학습은 사용하지 않았다.
