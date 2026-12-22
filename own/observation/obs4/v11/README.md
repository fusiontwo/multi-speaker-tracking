# OBS4 확장 실행 기록

[수치와 결론](../reports/extension.md) · [상태별 전처리 및 실행 스크립트](../scripts/extension.sh) · [V9](../v9/configs/protocol.md) · [V10](../v10/configs/protocol.md) · [V11](configs/protocol.md)

## 실행

모두 OBS4 루트에서 실행한다. 기존 README의 원본 데이터, 분할, V1 학습 가중치와 원시 백본 캐시가 선행 입력이다. 원본 캐시는 복사하지 않는다. 기존 검증된 환경은 env.sh와 models/nemo.sh를 사용한다. GPU 명령은 다른 compute PID가 있을 때 중단한다.

```bash
cd /home/yereum/proj/multi-speaker/own/observation/obs4
bash scripts/reproduce.sh verify
bash scripts/extension.sh verify
bash scripts/extension.sh tables
```

보관 산출물이 있는 상태에서 위 세 명령으로 검산한다. 전체 채점과 재생은 같은 이름의 집계·측정 파일을 다시 쓰므로 보존용 디렉터리를 따로 둔 뒤 실행한다. 자료를 처음 만드는 순서는 다음과 같다.

```bash
source env.sh
python v9/freeze.py
python v9/extend.py
python v11/fresh.py
bash scripts/extension.sh backbones
bash scripts/extension.sh cache
bash scripts/extension.sh train
bash scripts/extension.sh score
bash scripts/extension.sh cpu-live
bash scripts/extension.sh cpu-quant
bash scripts/extension.sh gpu-live
bash scripts/extension.sh cold
python v11/word_check.py
bash scripts/extension.sh tables
bash v9/dsp/check.sh
```

실행 스크립트는 존재하는 캐시와 동결 가중치를 우선한다. V10은 로그 마지막까지 생성된 학습 단위부터 건너뛴다. 중단된 단일 학습 단위는 처음부터 재계산한다. 저장한 체크포인트 중 last_*에는 복구기 optimizer와 RNG 상태가 있으나 epoch 도중 복원은 지원하지 않는다. 새 가중치의 직렬화 해시는 기존 체크포인트와 달라질 수 있다. 독립 재학습은 보관본·동결 목록을 변경하지 않고 별도 복제 경로에서 시행한다. 해당 경로에서 데이터·코드·분할·환경 상대 경로를 유지하고 처음부터 학습한 새 체크포인트의 별도 해시를 사용한다. 이전 체크포인트와 같은 것으로 표시하지 않는다. 실제 단위별 실행 명령은 아래와 같다.

```bash
bash v9/run.sh
python v9/attention.py
bash v9/lock.sh
python v10/scale.py
bash v10/evaluate.sh
python v11/train.py
python v11/decide.py test n01 aishell
python v9/score.py v11 test n01 aishell
bash v11/evaluate.sh
python v11/audit/rescore.py
python v11/audit/parity.py 13
```

마지막 명령은 동작 1개의 불일치를 보고하고 비정상 종료한다. [검산 이유](audit/README.md)를 확인한다. V11 첫 채점에서 공통 헤더가 2개 행동 분기에서만 초기화되어 예외가 났다. 모델과 점수 정의는 유지하고 헤더 위치를 수정했다. configs/frozen.sha256은 수정 전 기록이다. 해당 원본은 logs/score_before_header_fix.py로 옮겨 configs/archived.sha256에서 검산하고, 실제 채점기는 configs/scoring.sha256으로 확인한다. 원래 동결 시점과 수정 이력을 모두 보존했다.

## 모델 변경 근거와 학습

1. 기존 M5에서 전체 녹음의 과잉 검출이 관측됐다. V9는 한 슬롯만 켜졌을 때 다른 슬롯을 한 개까지 추가한다. 10 ms 단위 posterior를 지우지 않는다. 80 ms씩 3개 구간의 IPD, 단독 등록된 8슬롯의 음향 상태와 PhaseCoder 4번째 층 평균, 화자 이력을 사용한다. [기억과 정합](../v9/features.py)에서 이전 슬롯의 주파수별 6쌍 위상 패턴에 대해 지배 슬롯의 투영을 빼고 현재 관측도 같은 방식으로 처리한다. 후보 분리 에너지에 0.08을 더해 정규화한다. 무음과 미등록 템플릿에서 정합 강도가 발생하던 [초기 버전](../v9/initial_features.py)은 학습 전에 제외했다. 복소 전달함수 대신 IPD 패턴에서 얻은 증거다.
2. [V9 복구기](../v9/model.py)는 32개 입력으로 각 구간·후보별 절편과 원본 logit 기울기를 추정한다. 정밀 그룹은 4채널 2개 후보 중 하나다. 저비용 탐색은 두 그룹 모두의 5개 주파수 정합과 공통 정보를 사용한다. 정밀 그룹은 선택 후 20개 주파수 및 추가 창을 쓴다. 등록은 최고 posterior 평균 0.8 초과, 차순위 0.08 미만일 때만 한다. 처리 선택과 독립적인 기억 전이를 유지한다. [두 fold 교차 적합](../v9/fit.py)에서 정답 대응을 고정한 복구, 정답 집합 훼손, 틀린 추가, 인원 초과를 240 ms 비율로 계산한다. 훈련 회의 단위로 나눴고 두 fold에 같은 화자가 들어갈 수 있다. 공유 100차원 입력 MLP는 네 비율과 두 행동의 중심화된 효용 차이를 예측한다. [학습 attention 대조](../v9/attention.py)는 두 처리의 교차 적합 BCE로 선택한다.
3. V9와 V11은 실제 8회의 전부와 67회의 중앙 15.36초씩, 합성 512개를 사용했다. V10은 실제 75회의 전체 약 7.5741시간과 합성 0.8192시간을 사용했다. V10의 총 125,936블록 중 유효 시간 30,216.26초는 10 ms 단위 올림이다. 실제 회의의 독립 화자 수는 불명이며 별칭 8개, 방 6개다. 합성은 247명, 원천 활성 약 0.7891 화자시간이며 [기존 공간 학습](../reports/training_protocol.md)과 중복되어 더하지 않는다. dev는 다른 방의 4회의와 합성 128장면이다. 마이크 기하는 실측 train/dev에서 같다. train 중 35회의 PhaseCoder는 GPU, 나머지 추가분은 CPU다. [해당 목록](../v10/configs/pc_gpu_ids.txt)을 보존했다.
4. V10은 동일한 모델과 dev 규칙으로 1,914,457개 후보 단위를 학습했다. 주 head는 4096개씩 10 epoch, 총 4,680회 업데이트다. seed 13의 BCE는 0.05632에서 0.05143으로 감소했지만 dev 효용이 가장 높았던 0부터 센 epoch 8, 기준 0.66을 택했다. 정책은 512블록씩 24 epoch 총 5,904회로 epoch 16을 썼다. 세 seed는 동일한 교차 적합 교사를 쓴다. V10 학습 전체는 138.76초이며 백본 추출은 별도다. [로그](../v10/logs/fit.log)에 모든 모델별 선택 기록이 있다.
5. V11은 V9의 좁은 그룹 간 효용 차이를 확인한 뒤 [새 정책](train.py)을 만들었다. 2개 그룹 각각에서 기본 정합 head와 잔여 포함 head를 비교한다. 교차 적합 자료의 29,630블록 중 2,051개에서만 행동 효용이 달랐다. 효용은 복구에서 정답 집합 훼손의 0.25배, 틀린 추가의 0.12배와 초과 인원을 뺀 값과, 복구에서 틀린 추가를 뺀 값 중 작은 값이다. 모든 행동 쌍에 대해 효용 차이 절댓값으로 가중한 순위 손실을 위험 예측 BCE에 8배로 더했다. 동률은 순위 gradient가 없다. 단일 처리 추론은 가장 높은 순위 한 개를 실행하고 두 예측 효용이 모두 양수일 때만 결과를 채택한다. 예측값의 최솟값은 기댓값의 위험 하한을 보장하지 않는다. 모든 제어군은 매번 호출한다. 마스크만 바꾸므로 정합 연산량 절감은 주장하지 않는다.
6. [단일 처리 경로](decide.py)의 One.run과 [PCM 경로](live.py)의 Adaptive.push는 평가용 GT를 읽지 않는다. 여러 처리를 미리 계산한 진단 경로는 결정 전 선택기 입력에 실제 행동 결과를 넣지 않는다. [채점 전용](../v9/score.py)에서만 ORACLE을 구성한다. fresh의 진단 특징은 FP32, 실측 캐시와 live의 일부 특징은 FP16 반올림 후 FP32다. 실시간 정확도를 동일하다고 가정하지 않는다. 방향 출력은 원본의 단일 방위 분포로 복구된 ID마다 방향이 검증된 것은 아니다.

[기존 문헌과 구분](../docs/v9_prior_review.md)에서 지적한 사전연구를 고려하면, 단일 상태에서 ID 단위 손익이 달라진 처리 쌍을 직접 학습하는 것이 이번에 반증한 구체적 후보이다. 소스 억제 자체나 경량 모델의 호출 조절을 기여로 주장하지 않는다.
