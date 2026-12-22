# OBS4 V15 2차 적대적 재검토

[후속 모듈 연결 검토 및 수정 내역](connections.md)

2026-12-20. [1차 검토](README.md)에서 통과한 51개 시험에 새 시험 12개를 추가하고 기존 어댑터·파형·C99 대조 시험을 강화했다. 처음 추가한 7개 시험에서 모두 실패를 재현했다. 그 뒤 큰 복소수 입력과 두 가지 파형 채점 반례도 별도로 재현했다. 수정 후 CPU 단위시험 63개가 통과했다. 실험 실행 잠금은 유지했다.

## 재현한 결함과 변경한 동작

|위험|실패 조건|수정 위치와 판정|
|---|---|---|
|상|발행한 패킷의 processed 또는 held를 수정하면 다음 입력의 마이크 배치가 바뀌었다.|v15/core.py Engine.emit에서 목록을 복사한다. 좌표도 세션에서 복사해 소유한다.|
|상|두 V 채널 중 하나는 B의 역상인데 합산 이득으로 승인할 수 있었다. 8샘플 지연 성분이 우세한 경우도 통과했다.|v15/verify.py Verifier.check가 고정된 H0·H1의 채널별 이득·위상과 잔차 상호상관의 최대 위치를 기록한다. 채널의 이득 또는 위상 내적이 양수가 아니거나 지연이 허용치를 넘으면 보류한다. 파형을 이동하거나 gain을 다시 맞추지 않는다.|
|상|B가 정답의 0.001배인 경우, 또는 B를 놓친 순간에만 A가 무음인 경우에도 기한 내 복구로 집계했다.|v15/metrics.py recovered_waveform, v15/score.py true_audio, v15/training.py recovery_target에서 참조 성분 대비 레벨 오차를 제한한다. 보호할 A의 SI-SDR 변화는 B를 놓친 구간과 실제 겹치는 연속 구간마다 검사한다.|
|상|마이크 배치, 시각, 위험 점수 길이, 임계값이 변조된 기록을 채점할 수 있었다.|v15/score.py validate_trace·read에서 설정, 채널 사용, 발행 시각, 점수 범위, 승인 ID와 캐시 전이를 검사한다. evaluate는 모든 행을 완성한 뒤 scores.jsonl을 교체한다.|
|상|정속 입력의 첫 시각이 이전 패킷의 마지막 샘플보다 이른 경우도 허용됐다.|v15/core.py Engine._push에서 16 kHz의 샘플 간격으로 다음 패킷의 가장 이른 시작 시각을 갱신한다.|
|중|비용이 음수이거나 확률이 범위 밖인 정책 출력과 문자열로 지정한 false가 동작을 바꿀 수 있었다.|v15/core.py Scheduler.choose와 Config.groups에서 거부한다. v15/runner.py validate·preflight에서 참조 채널 불일치, 중단된 학습, 누락된 선택 모델 파일과 출력 폴더 충돌을 점검한다.|
|중|유한한 1e12 + 1e12j 입력도 공분산 크기를 제곱하면 float32 범위를 넘었다.|v15/dsp/spatial.c obs_step과 v15/dsp/reference.py step에서 hypot과 대각 전력의 제곱근을 사용한다. 크기 1e18을 초과하는 유효 입력과 steering은 상태 갱신 전에 거부한다.|

## 연결 계약과 평가 해석

- 로컬 NeMo의 sortformer_diar_models.py forward_streaming_step과 sortformer_modules.py streaming_update를 다시 추적했다. 동기식 B=1에서 이전 AOSC와 FIFO에 현재 3스텝과 오른쪽 1스텝을 붙인다. encoder_proj 입력 형상은 [1, 이전 길이+4, 512]이다. FIFO에는 3스텝만 들어간다. 264를 초과하면 222를 이동하고 AOSC가 264를 초과하면 압축한다. v15/adapters.py cache_transition과 Backend.observe가 실제 관측값과 이 전이를 비교한다. EOS에서 패딩된 마지막 상태는 다음 세션이 재사용하지 않는다. 원본 NeMo는 동기식 update를 학습·평가용으로 설명한다. 이 단일 세션 구현의 실기기 지연과 적합성은 미검증이다.
- 공개 PhaseCoder utils.py get_mag_phase_features와 phasecoder_model.py의 repeat 순서, checkpoint_utils.py eval_step의 반환 순서를 로컬 models/phase.py와 대조했다. Frozen.phase에서 배치 차원·확률 범위와 합을 확인한다. 공간 특징의 경과 시간은 실제로 사용한 최신 샘플까지 계산한다. 정상 블록에서 전통 STFT는 70 ms, PhaseCoder 단독은 80 ms이다.
- miss_ap는 기존 10 ms 진단을 유지한다. miss_ap_80ms는 녹음 원점에 고정된 8프레임 중 한 번이라도 놓친 경우를 양성으로 두어 학습 표적과 맞춘다. 평가 마스크가 도중에 시작해도 시간축을 다시 시작하지 않는다.
- on_time_recovery는 전체 방법 기준이다. on_time_accepted_recovery는 실제 승인된 추가 ID의 파형만 분자에 산입한다. 둘 다 S0의 전체 누락 프레임을 분모로 쓴다. 기존 S0와 변형 사이의 과거 등록·ID 대응 차이를 고려해야 한다. 정확한 성분이 없는 N01과 비정속 재생에서는 기한 내 파형 성공률을 보고하지 않는다.
- configs/implementation.json의 delay_search=16, max_delay_error=2는 샘플 단위다. B 레벨 오차 한도 20 dB, 보호 화자 손실 한도 1 dB, 누설 0.5는 초기 연구값이다. 특히 강한 반사, 좁은 대역 발화, 보류 마이크의 낮은 SNR에서는 엄격한 보류 규칙으로 참양성을 잃을 수 있다. 수치 최적화는 하지 않았다.

## 검증 경계

[최종 반례](../../tests/unit/test_final_review.py), [어댑터와 파형](../../tests/unit/test_contracts.py), [호스트 C99](../../tests/unit/test_dsp_host.py)를 포함한 단일 스레드 CPU 단위시험과 정적 검사만 수행했다. 임시 파일의 짧은 합성 파형, 작은 텐서와 대역만 썼다. 기존 Nemotron·PhaseCoder·Whisper 파일의 경로 존재만 확인했다. 체크포인트의 내용, 실제 연결, 320 ms 경계의 수치 동등성, N01, 학습, 비교 실험, 장치 배포, 처리 시간 및 전력은 모두 NOT RUN이다. 실제 실행이 허가된 이후의 우선순위는 [상태표](../../STATUS.md)와 [명령 문서](../run_v15.md)를 따른다.
