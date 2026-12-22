# 추론과 정답의 경계

|경로|알고 있는 정보|제한|
|---|---|---|
|ORACLE|evaluation/score.py의 oracle은 y와 고정 ID 대응을 읽고 네 처리의 순효용을 비교한다. evaluation/n01.py는 방향, sweep 또는 약한 좌석을 명시적으로 사용한다|선택에 정답 사용. 실제 미세 처리 횟수를 1로 볼 수 없다|
|OFFLINE DIAGNOSTIC|참조 동시 구간, 합성 개별 영상, 재생 전 음원, 녹음별 일대일 채점, 사후 FP 보간|물리 마이크의 개별 영상, 정답 마스크와 clean subtraction 실험은 없음|
|STREAMING REPLAY|inference/replay.py와 contrast.py, robust.py는 PCM 파생 캐시로만 선택한다. 기록별 초기화, 합성은 24블록별 초기화. 전체 후보 캐시는 각 방법의 반복 비교를 위해 읽는다|캐시 재생 시간을 실제 서비스 비용으로 사용하지 않는다. 고정 90 ms 오른쪽 문맥을 사용한다|
|실시간 입력을 모사한 CPU 측정|inference/stream.py와 hardware/paced.py는 10 ms씩 도착시킨 PCM만 받고 선택 시 한 행동만 실행한다. M5·M6, Full과 Efficient의 이전 144프레임에 대해 접미사 변경, 절단, reset을 확인했다|마이크 live, 장기 처리와 스마트폰 측정은 없다. deadline 초과가 있어 FP32 실시간 충족을 주장하지 않는다|

청크 내 앞 프레임도 청크 끝에서 90 ms가 지난 뒤에 확정한다. 0-lookahead 모델은 아니다. PhaseCoder는 해당 블록 끝까지의 250 ms만 본다. speaker memory에는 과거 확정된 기본 분기만 기록한다. 후보별 rollout이 다른 상태로 발산하는 비교를 피했지만 정책이 미래 기억을 개선하는 효과는 모델링하지 못한다. 실측 후보의 좌표는 별도 기하 가정이다. 실측 음원의 정답 방향을 입력하지 않는다. 합성 생성 시의 전체 진폭 정규화는 고정된 파일 생성 규약이며 추론은 파일 전체 통계를 재계산하지 않는다.

실행 예는 `models/nemo.sh tests/live.py`와 `bash scripts/reproduce.sh verify`다. 예측 코드의 입력에는 평가 RTTM 내용이 없다. 추론에서 manifest 경로와 길이를 읽는 경로가 있다. 마이크 제어 자체로 입력 수집 전력을 줄이지 않았다.
