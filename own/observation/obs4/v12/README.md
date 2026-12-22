# OBS4 V12–V14 재현

작업 위치는 /home/yereum/proj/multi-speaker/own/observation/obs4 이다. V1–V11의 PCM, 추론기, 체크포인트, V9 학습용 배열과 V11 fresh의 캐시를 그대로 사용한다. 이전 단계는 [V11 안내](../v11/README.md)와 [최상위 안내](../README.md)를 따른다. 현재 저장본에서 검산만 할 때는 verify를 먼저 실행한다. 원시 로그와 시간이 기록된 파일은 같은 경로에서 재측정하면 바뀌므로 원본을 보관한다.

```bash
cd /home/yereum/proj/multi-speaker/own/observation/obs4
bash scripts/risk.sh verify
bash scripts/risk.sh recheck
bash scripts/risk.sh blind
```

재구성 명령은 다음과 같다. inputs는 로컬 오디오와 등록 경로가 있는 환경에서 실행한다. acquire는 CUDA 작업이 있으면 코드 3으로 반환한다. 해당 명령을 다시 실행하면 완료된 회의 단위로 건너뛴다. 동결 해시가 달라지면 기존 test로 신규 모델을 고르지 않는다. 별도 재학습 시 초기 체크포인트와 RNG를 제외한 새 실행 디렉터리에서 각 단계의 해시와 원본을 비교한다. 기존 학습 캐시 재개에는 train만 쓰면 된다. 새 직렬화 파일의 시간 기록과 optimizer 상태 해시는 달라질 수 있다.

```bash
bash scripts/risk.sh inputs
bash scripts/risk.sh train
bash scripts/risk.sh acquire
bash scripts/risk.sh predict
bash scripts/risk.sh score
bash scripts/risk.sh cpu
bash scripts/risk.sh gpu
bash v14/dsp/check.sh
```

* 12·13은 9 epoch, minibatch 4096, 67 update/epoch, 14의 추가 head는 33 update/epoch이다. AdamW, lr 0.0025, gradient norm 3, BCE 두 갈래와 상대 효용 손실을 사용한다. fit.py의 resume_*.pt에 epoch·optimizer·RNG를 보존한다. train은 완료 epoch를 확인하며 raw 음성이나 test로 학습하지 않는다.
* 사전 등록은 각 버전 configs/protocol.md, plan.sha256, frozen.sha256과 V12 eval.sha256을 확인한다. primary, segments는 같은 NOTSOFAR, css는 LibriCSS 9건, uma 계열은 같은 N08 A1, ov30은 별도 LibriCSS 9건이다. fresh와 n01은 재사용 진단이다. 독립 표본 수를 버전·주석별로 더하지 않는다. v12/cache에 V12와 V13의 신규 평가 입력, v14/cache에 OV30을 저장했다.
* 추론에서는 v12.infer.Step, v13.step.ContrastStep, v14.infer.Step을 사용한다. 입력은 240 ms PCM 한 블록, 원본 p[1,24,8], 시간 평균 h 및 activity, PhaseCoder 중간 mean 및 az다. 전처리를 포함하려면 models/nemo.sh 환경에서 v12.live.Live 또는 v14.live.Live에 push로 160×M float32 PCM을 보낸다. 33번째 10 ms 패킷부터 24개마다 확정한다. candidate, correct, excess, utility, action, activity가 핵심 출력이다. q와 p는 추가된 ID에 대한 보조 점수이며 overlap_independence는 독립 가정 근사값이다. 미검증된 확률 보정에 주의한다.
* 각 results/녹음.npz에는 진단용 양쪽 팔과 GT 비접근 경로의 판정이 함께 있다. hyp_*는 마지막 차원을 np.unpackbits로 8개로 복원한다. 10 ms 정답 비교에는 저장된 이진 판정을 사용한다. rates에서 재임계값화하면 V12의 FP16 반올림 오차가 섞인다. 단일 경로는 오직 선택한 상세 관측 하나만 사용한다. score.py의 ORACLE과 ORACLE_skip은 기준 대응을 고정한 사후 효용 최대화다. 각 버전 paired.csv와 speakers.csv, [집계](../results/figure_data/obs4_risk), [검증 12·13](recheck/README.md), [검증 14](../v14/recheck/README.md)를 참고한다.
* GPU 재생은 V12·13·14에서 실행했다. CPU 스레드 벤치마크는 동시에 돌아가는 프로세스, affinity, 큐 지연의 영향을 받는다. 원본 재측정의 로그·해시와 완전히 같아질 것으로 가정하지 않는다. clocked 경로는 짧은 고정 길이 재생용으로, 종료 시 불완전한 블록을 자동 확정하지 않는다. 장시간 파일 평가는 제로 패딩 후 유효 원본 시각으로 자른다.
