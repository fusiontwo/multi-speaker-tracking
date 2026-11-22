# 7개 논문의 학습시간과 이번 실험의 범위

2026년 11월 22일 점검. 원 학습 종료 시점과 하드웨어를 함께 확인한 경우에만 저자의 학습시간을 인용했다. 전체 훈련 음원의 길이, 한 번의 optimizer 업데이트, 가중치 파일을 불러와 수행하는 추론, 검증·채점 시간은 각각 다른 비용이다.

| 모델 | 원문·공식 코드에서 확인한 조건 | 이번 실험에서 시간을 판단한 기준 |
|---|---|---|
| PATSE | 학습 음원 50 h, 검증 음원 6 h, TIGER 초기화 후 학습률 0.0005. 원 데이터 및 정확한 종료 epoch·벽시계 시간은 미확인. | 가중치를 초기화한 출처와 로컬 학습량을 명시한다. 3,360개 방 1회 순회는 로컬 확장 설정이어서 자동 실행을 중지했다. 완료된 파일은 71개 방까지 보존했다. [논문](https://arxiv.org/abs/2606.29497) |
| MCA-DCF-DS | 공식 NOTSOFAR 시뮬레이션 1,000 h와 추가 근접 음성 시뮬레이션 약 700 h. 학습 20 epoch, 적응 5 epoch. 약 4 h/session도 적응용 합성 음원의 길이다. 저자의 실제 학습 벽시계 시간은 미확인. | 공통 6개 공개 학습 장면의 12개 창으로 각각 20 epoch·240회 업데이트. 3초 조건은 30.14초, 12.8초 조건은 135.76초의 학습·검증 루프를 기록했다. 소스 취득·특징 추출·최종 채점은 별도로 측정한다. 추가 실험은 같은 업데이트 수에 학습 근접 음원만 교체한다. [논문](https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.pdf) · [3초 기록](../results/metrics/mca_joint_original_crops/summary.json) · [12.8초 기록](../results/metrics/mca_joint_long_context/summary.json) |
| Beyond DER | 인용한 선행 모델의 약 80,000 h 합성 말뭉치 사전학습과 downstream 150 epoch 미세조정은 별개다. 논문은 미세조정에서 배치 8, 600초 crop을 사용한다. 원 실험 전체의 벽시계 시간은 미확인. | 각 150 epoch·2,400회 업데이트의 실제 로컬 학습·검증 epoch 시간 합이 TA baseline 53.0분, TA hybrid α=1 54.7분, α=2 32.7분, EDA 127.1분이었다. 체크포인트·기간별 부하가 달라 속도 순위로 해석할 수 없다. [논문](https://arxiv.org/abs/2609.27315) · [훈련 설정과 선행연구](specs/beyond_der.md) |
| PhaseCoder | §3.2에서 TPU v5p 8대, 총 배치 512로 encoder 1단계 670,000회·14일, 2단계 30,000회·17시간을 보고한다. 1.5M은 첫 단계 학습률 스케줄의 길이다. 이후 Gemma 통합 훈련은 별도의 실험이다. | 공개 JAX encoder 체크포인트로 azimuth·elevation·distance와 embedding을 추론한다. 이 사용법은 encoder 재학습이 필요 없다. [논문 §3.2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dementyev26a/dementyev26a.pdf) · [공식 구현](https://github.com/google-deepmind/phasecoder) |
| RAISE | 기존 모델을 조합하는 training-free 추론 프레임워크다. | DIRECT와 IMAGINE/EXTRACT 구성요소 추론·검증에 걸린 시간을 기록한다. 전체 라우터의 접근 조건과 API 사용 여부가 남아 있다. [논문](https://www.isca-archive.org/interspeech_2026/lin26i_interspeech.pdf) |
| ArrayDPS | 부록 D에 단일채널 확산 prior 학습 840,000회·배치 16과 EMA가 명시돼 있다. 부록 F의 A100 1대·5~6일은 비교 대상인 감독 TF-GridNet의 학습 기록이다. | 공개 EMA를 로드해 posterior sampling을 수행한다. 400회의 추론 sampling은 prior 학습 업데이트와 다른 연산이다. [논문](https://proceedings.mlr.press/v267/xu25f.html) · [공식 코드](https://github.com/ArrayDPS/ArrayDPS) |
| SpatialNet | 배치 2, LibriCSS session0 WER에 의한 검증, 최적 epoch 기준 마지막 10개 가중치 평균. 공개 LibriCSS 로더의 SimTrain은 20,000개 혼합/epoch이다. 저장소의 100 epoch 훈련 명령은 SMS-WSJ-Plus 예제다. 원 LibriCSS 훈련의 종료 epoch·총 벽시계 시간은 미확인. | Small 2,100회·Large 8회 체크포인트를 보존했다. Large의 첫 로그부터 8회 체크포인트까지 127.48초/7회에는 원음 취득 대기·혼합·학습·저장이 함께 들어간다. 개별 보고 배치 시간 2.22초에도 데이터와 모델 작업이 함께 포함된다. 이를 백만 배치에 적용한 211일 및 두 모델 합계 8.5개월은 일정 추정에서 철회했다. [논문](https://doi.org/10.1109/TASLP.2024.3357036) · [공식 훈련 예제](https://github.com/Audio-WestlakeU/NBSS) · [공식 로더](https://github.com/Audio-WestlakeU/NBSS/blob/main/data_loaders/libricss.py) |

## SpatialNet의 연속 학습 로그

이 PC에서 Small의 동일 프로세스가 20번째부터 2,040번째 업데이트까지 걸린 시간은 6,564.08초(1시간 49분 24초)였다. 20회씩 묶은 연속 구간 101개의 업데이트당 중앙값은 3.19초였고, 10·90백분위는 2.76초와 3.86초였다. 이 시간에는 입력 대기, 원 시뮬레이터의 혼합음 생성, 역전파, optimizer, 중간 가중치 저장이 들어 있다. 재부팅 뒤 별도 프로세스의 60회 관측 구간은 276.39초였으며 일부 업데이트 번호가 앞선 실행과 겹친다. Large는 같은 길이의 구간이 기록되기 전에 8회 실행이 끝났다. 이 자료로 Large의 안정 처리율이나 완전 수렴까지 남은 시간을 정할 수 없다. [구간별 실측 CSV](../results/tables/spatialnet_training_intervals.csv) · [입력 로그와 분석 코드 해시](../results/metrics/spatialnet_training_timing/summary.json)

로컬 학습은 FP32, activation checkpointing과 결정적 연산을 사용했다. 공식 SpatialNet YAML의 기본 정밀도는 32이며, 저자 README의 SMS-WSJ-Plus 예제는 bf16 및 컴파일 옵션으로 실행한다. 원 LibriCSS 실험의 정밀도·컴파일 조건과 GPU 수는 확인되지 않았다. 장비와 학습 종료 조건이 확인돼야 저자 실행시간을 동일 조건에서 비교할 수 있다. [공식 설정](https://github.com/Audio-WestlakeU/NBSS/blob/main/configs/SpatialNet.yaml) · [저자 실행 예제](https://github.com/Audio-WestlakeU/NBSS)

## 현재 시행 중인 범위

공식 체크포인트 또는 저자 출력이 있는 실험은 추론·채점한다. 새로 학습하는 비교에는 같은 모델 크기·초기화·훈련 업데이트 수와 동일한 검증 소스를 사용한다. 이번 MCA 추가 학습의 벽시계 상한은 최초 실행부터 1시간이며 재시작해도 연장되지 않는다. 이 비교의 초점은 원 근접 마이크로 만든 7채널 데이터를 넣었을 때의 소스별 변화다. 축소된 학습 실험의 수치로 원 학습 완료 모델의 성능을 주장할 수 없다. [실행 설정](../configs/bounded_training.json) · [모델별 재현 범위](remaining_reproduction_requirements.md)

자동 큐에서 장기 재학습·적응 확장·해당 결과에 의존하는 31개 작업을 분리했다. 추가 700시간 합성 서비스의 자동 시작을 해제했다. 종료 지점의 실제 파형 계산은 336개 방·4.041시간까지 검증됐으며, 입력·시드·혼합음·화자별 참조 신호 해시를 보존했다. 700.007시간은 이전에 작성한 전체 스케줄 길이다. 실험에 사용하는 6개 방은 다시 렌더링해 파형 해시를 비교하고 전체 입력 창과 Kaldi enrollment를 보관했다. [중지 시점 데이터](../results/metrics/mca_near_field/rendered_at_budget.json) · [검증된 훈련용 창](../results/metrics/mca_joint_near_field/features.json) · [활성 큐](../configs/serial_experiments.json) · [보류된 명령](../configs/deferred_training_workflows.json)

## 제한된 추가 학습의 실제 결과

근접 음원 교체 조건도 20 epoch·240회 업데이트와 6개 독립 검증 장면 채점을 마쳤다. 학습·검증 루프 132.70초, PyTorch 할당 기준 peak GPU memory 12.92 GiB였고, 최초 전처리 점검과 재시도를 포함한 학습 명령의 총 경과시간은 252.76초였다. 디지털 무음의 혼합 스펙트럼 크기가 0인 지점에서는 원 식의 비율 마스크를 정의할 수 없다. 첫 시도에서 이 조건을 발견했고, 두 번째 시도에서는 라벨이 확정된 훈련 프레임 4,474개 중 해당 분모가 있는 71개를 두 손실의 통계에서 제외했다. 입력 파형과 유효 마스크의 분모는 그대로 보존했다. 공식 시뮬레이션의 별도 검증 소스 36개에서 근접 음원 교체에 따른 평균 SI-SDR 차이는 +0.00050 dB, 장면 bootstrap 95% 구간은 [−0.00055, +0.00172] dB였다. 이 학습량에서 근접 음원 구성의 개선 효과를 확인할 수 없었다. [프레임·학습 기록](../results/metrics/mca_joint_near_field/training.json) · [독립 검증 소스별 대조표](../results/tables/mca_near_field_training_sources.csv)

## 녹음별 5 epoch 적응에 필요한 시간

원 방법이 각 대상 녹음에서 독립적으로 수행하는 5 epoch 적응은 학습량과 처리 시간을 직접 확인할 수 있다. LibriCSS 첫 개발 녹음은 원-형태 NSD 모델과 재구현 teacher를 사용해 17,010개 학습 예제를 637.86초에, 첫 시험 녹음은 17,450개를 663.98초에 처리했다. 전체 예제 수를 세어 보니 남은 개발 5개는 84,930개, 시험 53개는 899,130개였다. 같은 장비에서 첫 녹음의 예제당 시간을 적용하면 각각 **약 53분과 9시간 30분**의 추가 학습이다. 각 녹음은 별도 모델 상태에서 출발한다. 후속 추론·채점·GPU 대기시간과 장비 부하 변동은 이 값에 포함되지 않는다. [분할·녹음별 예제 및 근거 로그 해시](../results/metrics/mca_five_epoch_local_teacher/cohort_cost_at_first_recording.json)

LibriCSS 개발의 여섯 녹음에서 각 5 epoch, 총 101,940개 예제 방문을 완료했다. 학습 루프는 녹음당 637.86~680.68초(10분 38초~11분 21초), 합계 3,981.55초(1시간 6분 22초)였다. 첫 녹음의 처리속도로 계산했던 나머지 다섯 녹음의 예측은 약 53분이었고 실측은 55분 44초였다. 초기화·합성·추론·ASR·채점 시간은 별도로 기록한다. 적응 전후 NIST 대조 DER은 25.06%에서 22.56%로 내려갔으나 여섯 조건 중 다섯 곳의 DER은 올랐다. 여섯 녹음은 하나의 상위 세션을 공유한다. 시험 54녹음은 독립적으로 적응하며 완료된 녹음만 보고한다. [각 녹음의 epoch·학습시간·DER](../results/metrics/mca_five_epoch_local_teacher/dev/failure_all/recording_adaptation.csv) · [공식 채점과 조건별 결과](../results/metrics/mca_five_epoch_local_teacher/dev/failure_all/condition_effects.json)

NOTSOFAR 개발 장치 두 개에서는 같은 5 epoch가 각각 5.86초와 262.73초, 공식 시험 첫 회의의 두 장치에서는 각각 524.13초와 531.34초 걸렸다. 전처리가 만든 학습 가능 창이 녹음마다 31~3,003개로 달라 실행시간 차이가 컸다. 이 실측을 바탕으로 160장치의 입력 합성·적응·분리·재전사·복구 및 훼손 분석 11개 작업도 복귀시켰다. 정확한 전체 학습 예측은 원 파형에서 각 장치의 창 수가 확인될 때 계산한다. 31개 중 18개가 복귀했고 13개가 보류 상태다. 전체 분리음 재전사는 첫 두 장치에서 원 분리 파형을 보존한다. 이후 장치는 한 번에 하나씩 원 정밀도 파형을 인식한 뒤 파형 해시·전사·채점 기록을 저장한다. [장치별 실측](../results/metrics/notsofar_device_adaptation/measured_device_training_time.json) · [활성 실행 명령](../configs/serial_experiments.json)

## 학습과 구분한 전체 추론 시간

NOTSOFAR 공식 80회의의 두 장치를 각각 처리하면 입력은 총 16.67시간이다. 첫 시험 회의 두 장치의 실측 처리속도와 160장치 전체에서 확인한 발화 스트림 수를 적용했다. 남은 158장치의 **원 채널 Whisper Large-v3 추론**은 약 2.87시간(첫 장치와 두 번째 장치의 속도를 각각 적용하면 2.36~3.38시간), **공간 추론과 채널 변환**은 약 1.23시간이다. 같은 방식으로 **분리 모델**은 약 0.39시간, **분리된 각 화자 스트림을 다시 Whisper로 인식**하는 단계는 약 8.92시간(5.86~11.98시간)이다. 두 장치는 같은 회의를 녹음했으므로 이 범위는 통계적 신뢰구간이 아니다. 후보 생성·녹음별 학습·후처리·대기 시간은 별도이며, 적응 가능한 창이 없는 장치에서는 분리 재전사를 실행하지 않는다. [단계별 입력량 계산과 원시 실행시간](../results/metrics/notsofar_device_adaptation/first_pair_inference_cost.json)

NOTSOFAR의 등록 순서상 첫 10회의(양쪽 장치 20개)에서는 원 마이크 ASR이 7,702.33초의 입력을 1,374.66초에 처리했다. 실측 RTF는 0.1785, 회의 단위로 두 장치를 함께 재표집한 95% 구간은 0.1630~0.1941이었다. 이 지점의 남은 140개 장치는 같은 처리율을 가정하면 2시간 36분이다. 입력 길이와 연산 부하가 달라질 수 있다. [장치별 실측과 계산](../results/metrics/notsofar_native_whisper/test/timing_10_meetings/summary.json)

## SpatialNet의 첫 전체 학습 epoch와 공식 개발 평가

저자 로더에서 한 epoch는 정확히 20,000개 혼합이며 원 배치 크기 2에서 10,000회 업데이트에 해당한다. 이 실험은 Small의 저장된 2,100회 상태에서 **첫 epoch 끝까지** 원 샘플러와 optimizer를 이어서 실행하는 단일 검증 구간이다. 원 BLSTM/Kaldi로 개발 544발화를 채점하고 첫 epoch의 WER·손실을 기록한다. 학습기의 완료 지점은 10,001회로 고정했다. 10,000회에서 멈추면 기존 학습기가 epoch 말의 개발 평가 직전에 종료하기 때문이다. 이전 checkpoint와 호환되는 명령의 `--epochs 100`은 기록된 스케줄 필드이며 이 작업의 실행 상한은 `--stop-after-update 10001`이다. 독립적인 두 전 코퍼스 장기 학습은 보류한다.

남은 7,900회에 이 PC의 실제 구간 중앙값을 적용하면 로컬 원음 경로에서 약 7.0시간, 재부팅 후 원본 SHA256 검증 읽기 경로에서 약 8.1시간이다. 두 추정에는 첫 epoch 끝의 전체 개발 ASR과 GPU 순번 대기가 빠져 있다. 재부팅 후 추정 근거는 60회로 작다. 이 대기열 항목을 완료로 집계하려면 실제 epoch 가중치·544발화 개발 WER·종료 checkpoint가 모두 있어야 한다. [등록 명령과 산출물](../configs/serial_experiments.json) · [두 경로별 실측 속도](../results/metrics/spatialnet_training_timing/summary.json)

첫 epoch 후에는 미리 정한 이 checkpoint와 개발 분할에서 고정한 두 디코딩 설정으로 LibriCSS 원 시험 4,479발화도 전수 채점하도록 등록했다. 원 마이크와 동일한 설정, 그리고 해당 모델의 개발 WER 최소 설정을 각각 보존한다. 이미 분석한 시험 분할을 재사용하므로 새로운 비공개 시험으로 해석하지 않는다. 독립적인 체크포인트 평균과 전체 학습 수렴은 별도다. [시험 실행 진입점](../experiments/spatialnet_trained_original_asr.py)

개발 전체 544발화를 먼저 재인식한 2,100회 중간 모델의 WER은 23.49%, 같은 설정의 원 마이크 WER은 24.96%였다. 10,798단어에서 정확 문장 복구는 14개, 기존 정확 문장의 훼손은 5개였다. 참조 전사로 분리 스트림을 선택했다. 분리와 인식의 실측 CPU 단계 시간은 각각 4,069.63초와 816.42초다. [개발 채점 영수증](../results/metrics/spatialnet_intermediate_dev/2100/summary.json)
