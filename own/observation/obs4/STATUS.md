# OBS4 V15 구현 상태

2026-12-20 기준으로 구현 전용 작업이다. `configs/implementation.json`의 `allow_experiments`는 false다. 기본 CLI는 설정만 검사한다. GPU 조회, CUDA 초기화, 가중치 로드, N01 처리, 실제 추론, 학습, 성능 측정, 예약 및 대기는 수행하지 않았다.

[모듈 연결 재검토](docs/v15_review/connections.md) · [2차 검토와 추가 수정](docs/v15_review/final.md) · [1차 검토](docs/v15_review/README.md) · [모델별 소스·텐서 계약·실험 설계](docs/implementation_v15.md) · [후속 실행 절차](docs/run_v15.md) · [설정과 비교군](configs/implementation.json)

|단계|구현 파일과 핵심 함수|정적 검사|작은 CPU 합성 단위시험|실제 가중치 연결|실데이터|
|---|---|---|---|---|---|
|E0|v15/core.py Engine, adapters.py Frozen/Backend, io.py n01/Writer|통과|어댑터 대역부터 WAV 재검산까지, 예외·세션 격리, FIFO 전이 통과|NOT RUN|NOT RUN|
|E1|v15/metrics.py match, compare, split_check, windows222, score.py evaluate|통과|분모, 이벤트, 시간 중복, 10·80 ms AP, 슬롯 대응·녹음 원점, 활동·파형 채점 통과|NOT RUN|NOT RUN|
|E2|v15/net.py MissNet, spatial.py observe/project, context.py Context/Bank, asr.py Mailbox, whisper_worker.py|통과|작은 층의 shape·인과성·손실, 전사 시각·순위 통과|NOT RUN|NOT RUN|
|E3|v15/spatial.py choices, mvdr, separate, render, NeuralMask, training.py action_targets/train|통과|동시 활동, 슬롯 교체, 마이크 배제, 단위 응답, 특이행렬, 경계 합성 통과|NOT RUN|NOT RUN|
|E4|v15/verify.py Verifier, core.py Engine._recover|통과|V 격리, 채널별 일치·복제·역상·지연·결손·보류, 늦은 후보 폐기 통과|NOT RUN|NOT RUN|
|E5|v15/core.py Scheduler, runner.py execute, cli.py authorize, dsp/spatial.c, dsp/reference.py|통과|가짜 시계, 큐, 잠금, 호스트 C99와 Python 기준 대조 통과|NOT RUN|NOT RUN|

단위시험 및 소스 검사 79개 통과. 이전 63개에 모듈 연결·반례 14개와 모델 소스 구문 대조 2개를 추가했다. Python 정적 검사와 C99 구문 검사를 수행했다. 새로 생성한 작은 CPU 층에 합성 텐서를 넣어 shape와 loss만 검사했다. 학습이나 optimizer step은 없었다. `tests/unit`에만 대역이 있다. `tests/integration/audit_v15.py`는 후속 실행 결과를 읽는 별도 잠금 경로다.

## 남은 검증

1. 실제 NeMo와 PhaseCoder의 체크포인트, 내부 hook 형상, 캐시 경계 및 320 ms 패딩 영향은 NOT RUN이다. 기존 330 ms 래퍼와의 동등성은 확정할 수 없다.
2. 실제 녹음에서 G/V 격리와 ASR 텍스트 도착률은 NOT RUN이다. 현재 단위시험은 전사 객체와 합성 입력을 사용했다. 고정 채널 배치는 연구 초기값이다.
3. 분리 결과의 청취 품질·약한 화자 보존·장시간 ID 유지, 학습 결과, 모든 비교군과 소거 실험은 NOT RUN이다. 기본 음색 특징은 짧은 구간용 휴리스틱이다. 선택적인 TorchScript 화자 인코더와 신경망 마스크는 별도 호환 파일이 필요하다. 기본 DAS/MVDR에는 필요 없다.
4. 전체 N01 정속 재생, 장치 캡처, 하드웨어 지연·전력, export-device 파일을 사용하는 check.c 대조, aDSP SDK 이식·배포는 NOT RUN이다. 실시간 달성이나 개선 효과를 주장하지 않는다. V15 head는 후속 train으로 생성한다.

기존 obs4 트리가 작업 시작 시 Git 미추적 상태였다. 기존 합성기의 전 구간 이득 의존성을 제거하기 위해 V15에서만 [고정 이득 옵션](docs/v15_review/scenes.diff)을 사용한다. 기존 호출의 기본 동작은 유지했다. 기존 모델 및 결과물은 덮어쓰지 않았다.
