# 모듈 입출력과 담당 범위

## 메인 연구자

목표는 기존 슬롯을 보존한 상태에서 행동별 추가 ID 손익을 예측하는 것이다. [학습 명령](../README.md), [설정](../configs/locked.json), [개념과 한계](../reports/model_architecture.md)를 사용한다. 기존 모델의 SHA-256을 바꾸지 않고 새 학습은 experiments 밑으로 분리한다. 동결 전에 비교 정책, 모델 선택 기준 및 평가 자료를 명시한다. 동일 게이트와 동일 처리 모드의 고정 그룹 대조, 전체 오류와 정확 집합 손상, 독립 도메인 결과가 함께 있어야 개선으로 채택할 수 있다.

## 온라인 호출

- 16 kHz, 동기화된 7·8·16채널 실수 PCM을 시간 우선 순서로 제공한다. 채널 배열에 맞는 미터 단위 xyz가 필요하다. 160×M FP32 한 프레임씩 inference.stream.Streaming.push를 호출한다. 33프레임을 모은 뒤 매 24프레임마다 반환한다. 시각은 frame/100초이며 input_through는 도착한 프레임 수다. 세션 경계에서 reset한다. 이 인터페이스의 자동 EOS flush는 없다. 완전한 블록에 대한 실시간 시험이다.
- slot은 녹음 안의 0–7번 슬롯이다. base는 기본 확률, recovery는 후보별 점수, activity는 확정 이진 활동, p는 새로 추가된 슬롯만 대체한 점수다. overlap_independence는 독립 근사이며 보정된 겹침 확률이 아니다. spatial은 10도 간격 36개 점수이고 azimuth_deg는 최상위 각도 또는 미호출 −1이다. 슬롯별 방향과 분리 음원은 제공하지 않는다.
- 그룹 A, B는 models.spatial.groups의 처음 두 행이다. 행동 0·2는 각 그룹의 잔여 포함, 1·3은 원본 경로, −1은 보류다. C scout가 보내는 18개 수치는 그룹별 에너지 통계 2개, 일관성 및 다양성, 교차 위상, 대역별 통계 9개씩이다. 정책의 나머지 66개 값은 AP 쪽에 있다. utility, miss, rates, action, cache, fifo, stages_ms를 기록한다. rates의 끝 축은 복구, 정상 집합 손상, 거짓 추가, 과잉 개수, 혼동성 추가 순이다.
- 미선택 그룹의 정밀 특징은 온라인에서 계산하지 않는다. 보류해도 입력 수집과 공통 백본 비용은 발생한다. Full의 저비용 통계 기반 선택과 M5의 학습 선택은 다르다. 실제 배치의 한계를 [aDSP 작업](tasks_adsp.md)에 정리했다.

## 파일 경계

data/splits의 JSONL은 ID, 경로 배열, sha, spk, room을 갖고 실제 자료에는 annot 및 refsha가 추가된다. data/manifests의 보조 구간 시작점은 16 kHz 표본 단위다. ac 파일은 p, h, activity, array 또는 pc 파일은 az와 mean, choices 파일은 scout와 정밀 후보를 저장한다. evidence의 prediction_*은 블록×24×1 uint8이며 np.unpackbits(axis=2)로 슬롯 8개를 복원한다. contrast 및 robust 확장 파일은 별도 저장한다. evaluation이 참조를 결합한다. paired.csv의 시간 계수는 10 ms 정수 개수이며 summary.csv의 _s는 초, 나머지 비율은 0–1 단위다. 특수한 경우 DER은 1을 넘을 수 있다.

## V14

[Step.run](../v14/infer.py)은 이전 V13 1인 처리와 별도 0인·복수인 처리의 점수를 합해 공통 4채널 그룹을 하나 고른다. 관측 재생용 [Live.push](../v14/live.py)는 매 160샘플씩 입력받는다. 화면용 posterior보다 activity가 확정 결정이다. [C11](../v14/dsp/route.h)은 같은 두 헤드의 미리보기 이후 그룹 선택만 담당한다. 정답 파일은 이 경로에 필요 없다. 회의 사이 reset을 호출한다. 세부 인자와 벤치마크는 [실행 지침](../v12/README.md)을 참조한다.
