| 구성요소 | 공식 구현 | 공식 평가 완료 | Practical PASS | 독립 재학습 | 최종 완료 여부 |
|---|---|---|---|---|---|
| Nemotron | NeMo 지정 revision·공식 checkpoint | Table 1 공개 18개 실측, 입력 확인 12개 | 12/24 및 16/32 | 평가 범위 밖 | 미완료 |
| PhaseCoder 6M | 공식 JAX·v1 복원 | 등록 4개에서 저자 scorer 미확인 | 0/4 | 공개 checkpoint 평가 | 미완료 |
| PhaseCoder Small | 논문 구조 로컬 구현 | 저자 Small 미확보 | 0/3 | 무작위 학습 및 독립 전이 모델 확보, 목표 미달 | 미완료 |
| PhaseCoder Gemma | 로컬 통합 경로 | 저자 Table 3 0셀 | 0/24 | 로컬 Adam 11,000회·내부 G3 8/8 | 미완료 |

전체 Practical **69/126**, Strict **35/126**, PhaseCoder encoder **0/7**. 기존 Practical v1.0을 유지했다. 연구용 점진 전이 Small의 새 clean checkpoint는 RSL Dev에서 17.44° / 45.64%에 도달했다. 같은 학습으로 독립 잔향 방과 RSL Test의 적중률까지 개선되지는 않았다.
[재실행 명령·환경·checkpoint](commands.md) · [공식 원장](../../evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv)

### A. Nemotron 논문 Table 1

차이는 실측 − 논문(%p)이다. AliMeeting Near와 NOTSOFAR MHM의 사전 고정 입력은 로컬 SoX PCM16이다. 같은 30.4초에서 PCM24의 NOTSOFAR DER는 6.757%였다. 두 혼합음은 모두 보존했다.

| 데이터셋 | Latency (s) | 논문 DER (%) | 최종 DER (%) | 차이 (%p) | 공식 입력 확인 | 판정 |
|---|---:|---:|---:|---:|---|---|
| AliMeeting Test Near | 30.4 | 6.40 | 6.411 | +0.011 | 혼합 미확인 | 수치 통과·입력 미확인 |
| AliMeeting Test Near | 1.04 | 6.59 | 6.581 | -0.009 | 혼합 미확인 | 수치 통과·입력 미확인 |
| AliMeeting Test Near | 0.32 | 7.19 | 7.199 | +0.009 | 혼합 미확인 | 수치 통과·입력 미확인 |
| AliMeeting Test Far | 30.4 | 10.47 | 10.473 | +0.003 | 확인 | Practical PASS |
| AliMeeting Test Far | 1.04 | 10.80 | 10.821 | +0.021 | 확인 | Practical PASS |
| AliMeeting Test Far | 0.32 | 11.60 | 11.639 | +0.039 | 확인 | Practical PASS |
| AMI Test MHM | 30.4 | 9.25 | 9.200 | -0.050 | 확인 | Practical PASS |
| AMI Test MHM | 1.04 | 9.48 | 9.510 | +0.030 | 확인 | Practical PASS |
| AMI Test MHM | 0.32 | 10.05 | 10.015 | -0.035 | 확인 | Practical PASS |
| AMI Test SDM | 30.4 | 11.14 | 11.110 | -0.030 | 확인 | Practical PASS |
| AMI Test SDM | 1.04 | 12.80 | 12.816 | +0.016 | 확인 | Practical PASS |
| AMI Test SDM | 0.32 | 12.95 | 13.392 | +0.442 | 확인 | Practical PASS |
| NOTSOFAR1 MHM | 30.4 | 6.77 | 7.030 | +0.260 | 혼합 미확인 | 수치 통과·입력 미확인 |
| NOTSOFAR1 MHM | 1.04 | 7.70 | 7.730 | +0.030 | 혼합 미확인 | 수치 통과·입력 미확인 |
| NOTSOFAR1 MHM | 0.32 | 8.65 | 8.640 | -0.010 | 혼합 미확인 | 수치 통과·입력 미확인 |
| NOTSOFAR1 SC | 30.4 | 11.00 | 10.994 | -0.006 | 확인 | Practical PASS |
| NOTSOFAR1 SC | 1.04 | 12.77 | 12.895 | +0.125 | 확인 | Practical PASS |
| NOTSOFAR1 SC | 0.32 | 14.53 | 14.406 | -0.124 | 확인 | Practical PASS |
| DIHARD III | 30.4 | 12.73 | — | — | 음원 부족 | 전체 split 미측정 |
| DIHARD III | 1.04 | 13.18 | — | — | 음원 부족 | 전체 split 미측정 |
| DIHARD III | 0.32 | 13.55 | — | — | 음원 부족 | 전체 split 미측정 |
| CALLHOME-Part2 | 30.4 | 9.10 | — | — | 음원 부족 | 전체 split 미측정 |
| CALLHOME-Part2 | 1.04 | 10.29 | — | — | 음원 부족 | 전체 split 미측정 |
| CALLHOME-Part2 | 0.32 | 11.32 | — | — | 음원 부족 | 전체 split 미측정 |

공개 논문 DER 18/18, 0.64초 추가 공개 DER 6/6이 공차 안이다. 저자 commit의 저장 RTTM에서 등록 지표 **140셀 중 88셀**을 NeMo로 다시 채점했다. 공개 셋에서 DER 24/24, SCA 21/24, 화자 수 MAE 19/24, 화자 수 그룹별 DER 16/16으로 **80/88**이 공차 안이다. 공개 24개 데이터셋·지연 조합 중 19개에서 모든 지표가 수치 공차에 들었다. AliMeeting Near 30.4초, NOTSOFAR MHM 0.64초 및 NOTSOFAR SC 30.4·1.04·0.32초에 부가 지표 미달이 있다. 나머지 52셀은 제한 corpus가 필요하다. 원장 Practical은 동결된 core DER 판정이다. [등록값·허용차·실측·RTTM 경로 140행](nemotron-card.csv) · [원음 혼합 및 배치 검증](../ivan-20261212/README.md)

### B. PhaseCoder 등록 7조건

| 모델 | 데이터셋 | 논문 MAE / Acc@10 | 최종 MAE / Acc@10 | Coverage 또는 분모 | 공식 scorer 확인 | 판정 및 condition ID |
|---|---|---:|---:|---|---|---|
| 6M | RSL Dev | 4.33° / 95.54% | 4.65° / 97.76% | 출력 183,210 / 전체 208,721 | 미확인 | Acc 공차 0.22%p 초과 · 41534eecf1a97d19 |
| 6M | RSL Test | 11.63° / 82.31% | 11.15° / 82.13% | 출력 11,841 / 전체 35,064 | 미확인 | 수치 통과 · dc7ab2d6036ceff6 |
| 6M | LOCATA Task 1·2 | 7.44° / 86.96% | 7.46° / 81.93% | 활성 중 출력 74/522 | 미확인 | Acc 공차 밖 · 5ae45567aeca9d7a |
| 6M | LOCATA Task 3 | 9.85° / — | 10.98° / — | 기존 이동 화자 평가 | 미확인 | MAE 차이 +1.13° · 43d14d5387a7d3bd |
| 공식 Small | RSL Dev | 22.12° / 28.03% | 미측정 | — | 미확인 | 93edd60c57a3e67a |
| 공식 Small | RSL Test | 27.77° / 45.73% | 미측정 | — | 미확인 | 66dee0996bed961e |
| 공식 Small | LOCATA Task 1·2 | 12.87° / 40.00% | 미측정 | — | 미확인 | c683d08799e3d716 |

condition ID의 공통 접두사는 `phasecoder-`다. [원시 공식 checkpoint 결과](../ivan-20261212/) · [Task 3](../../evidence/inputs/phase-locata-task3-independent.json) · [논문 §4.1](https://arxiv.org/html/2601.21124v2#S4.SS1)

**RSL의 280개 차이.** Zenodo 4925958 전체 WAV 26,288개의 경로·채널·길이·PCM 완전성·SHA-256을 대조했다. 명목 발화 격자는 2거리 × 72방위 × 6화자 × 30문장 = 25,920개이며 모두 들어 있다. 그중 25,911개가 4채널, 8개가 6채널로 4개 마이크를 선택할 수 있다. 남은 `RSL_100_210_F001_30.wav`는 44.1 kHz, 2채널, 98,247샘플이다. NOISE 144개와 TSP 144개는 별도의 측정 신호이고 test_data는 80개다. 로컬 scored 파일은 모두 원본과 일치했고 중복 WAV 해시는 0개였다. 네 마이크를 갖춘 추가 발화는 0개다. 논문의 26,199는 공개본의 발화 격자보다 279 크다. 로컬의 1개 제외 이유는 확인했으나, 저자의 train 기술과 Dev 평가 명단의 동일성 및 279개의 내역은 미확인(D)이다. GI-DOAEnet 고정판은 예시 입력 추론 코드와 가중치를 제공하고 저자 평가 명단은 포함하지 않는다. [릴리스 전체 파일 및 변환 해시](rsl-release.csv.gz) · [원본 배포처](https://bidishasharma.github.io/RSL2019/) · [GI 고정 소스](https://github.com/BaekMS/GI-DOAEnet/tree/af865978c783f309fc929f0f2499769a1c5499d5)

**RSL Test 분모.** 250 ms 비중첩 창에서 38-way argmax의 37번이 no-source다. 로컬 WebRTC mode 0은 첫 선택 마이크의 48 kHz PCM을 10 ms씩 보고 25패킷 중 17개 이상이면 활성이다. 13,135 활성 창 중 출력 11,054, 무출력 2,081이다. 나머지 창에서 출력 787, 무출력 21,142다. 모델 출력률은 전체의 33.77%, WebRTC 활성에 대한 출력률은 84.16%다. 교집합에 원형오차·10° 이하·녹음별 macro를 적용한 결과는 10.26° / 83.38%다. [창별 Test](rsl-test-frames.csv.gz) · [창별 Dev](rsl-dev-frames.csv.gz) · [독립 검산](rsl-masks.json)

**LOCATA.** NAO prototype head의 benchmark2 채널 1–8을 사용했다. 로컬 reference는 배열 중심·회전 행렬로 변환한 source 위치를 창 중앙에 보간하고 화자별 VAD 비율 2/3 이상을 활성으로 잡았다. 공개 녹음은 Task 1이 dev 3·eval 13, Task 2가 dev 2·eval 13이다. 저자가 제외한 Task 2 파일명과 이유는 미확인이다. 771창 = 유효 발화 522 + 완전 무음 171 + 전이·좌표 불확실 78이다. 방향 출력 78창 중 각각 74·0·4창이다. 우세 화자는 8채널의 수신 전력을 별도 추정해 정했다. 적중 54/74 = 72.97%, 전체 활성 창에서의 적중 54/522 = 10.34%다. 출력이 있는 dev 녹음 2개와 eval 녹음 19개에서 각 녹음 평균을 구하고 split에 각각 ½을 주면 81.93%다. 활동 화자 중 가장 가까운 화자를 선택하면 같은 74창에서 64개가 적중한다. 두 화자가 활성인 109창에서 둘 다 복원한 경우는 0개다. [771개 창과 개별 가중치](locata-frames.csv) · [독립 가중합](locata-aggregation.json) · [원본 배열 설명](https://www.locata.lms.tf.fau.de/corpus/)

**Gemma.** 독립 Synthetic·RSL 평가는 24/24셀을 측정했다. T1 방위 MAE는 합성 7.45°에서 RSL 33.29°로, 거리 MAE는 1.17 m에서 1.81 m로 증가했다. [로컬 24셀과 양쪽 scorer 해시](../resolution-20261207/gemma-local-final.json)

11,000 update 체크포인트의 내부 T1 검증 32문항에서 전체 필드 정답은 1문항이었다. 거리 13/64, 고도 39/64, 방위 45/64였다. 같은 체크포인트를 사용한 독립 RSL 2,048문항의 재생 검증 reference·scorer A 기준 T3 평균 WER는 43.45%(502건), T4 평균 WER는 74.71%(404건), T4 정확도는 55.86%다. 이 로컬 질문·응답과 저자 공식 Table 3 평가 셀의 대응은 미확인이다. [T1 원시 필드](../final-20261206/gemma/t1-controls-11000/summary.json) · [독립 RSL 재채점](../sprint-20261208/rsl-published-scores.json) · [공식 24셀 원장](../../evidence/ledgers/FINAL_GEMMA_METRICS.csv)

### C. Small 학습 복구 결과

앞 세 열은 고정한 단일 변화 패널에서 10° 이하 적중 개수다. 새 방은 1차 반사의 방 치수 변경 패널이다. RSL과 LOCATA 열은 기존 독립 Small 평가 절차의 MAE(°) / Acc@10(%)다. RSL은 WebRTC 활성에서 한 방향을 요구하고, LOCATA는 정답 활성 화자 수를 제공한다. Native coverage와 실제 decoder의 전체 활성 적중률은 각 endpoint.json에 따로 기록했다.

| 초기화 및 학습 방식 | 새 발화 /64 | 새 배열 /64 | 새 방 /64 | RSL Dev | RSL Test | LOCATA |
|---|---:|---:|---:|---:|---:|---:|
| [무작위·fresh AdamW](../phase-learning-20261211/scratch-rooms/real/endpoint.json) | 6 | 9 | 6 | 90.00 / 6.97 | 89.33 / 3.21 | 48.83 / 9.16 |
| [6M 직접 축소·fresh AdamW](../phase-learning-20261211/fresh-release-small/real/endpoint.json) | 3 | 2 | 6 | 90.48 / 6.59 | 92.34 / 3.54 | 127.30 / 0.00 |
| [점진 전이 5,120 가중치·fresh AdamW](../phase-learning-20261211/fresh-progressive-small/real/endpoint.json) | 13 | 25 | 19 | 30.54 / 26.99 | 46.64 / 25.66 | 36.97 / 17.07 |
| [같은 점진 전이·AdamW 이력 유지](../phase-learning-20261211/native-rooms/real/endpoint.json) | 19 | 22 | 17 | 27.54 / 29.58 | 42.11 / 32.89 | 70.55 / 5.18 |
| [기존 clean → noisy](../phase-learning-20261211/native-noisy/real/endpoint.json) | 14 | 23 | 23 | 28.70 / 27.43 | 49.51 / 29.50 | 43.58 / 11.09 |
| [새 방·발화·좌표 회전쌍 clean](../phase-learning-20261211/paired-rotation/real/endpoint.json) | 18 | 45 | 21 | 17.44 / 45.64 | 40.44 / 27.15 | 50.59 / 10.56 |
| [회전쌍 clean → noisy](../phase-learning-20261211/paired-noisy/real/endpoint.json) | 20 | 33 | 25 | 18.42 / 41.78 | 43.71 / 30.16 | 45.29 / 13.00 |

무작위, 6M 직접 축소, 5,120회 점진 전이 가중치의 세 fresh AdamW 분기에서 발화·시작 샘플·RIR·augmentation·순서와 실제 LR 로그를 대조했다. 131,072행과 8,192 update가 일치한다. 직접 축소의 독립 잔향 방 적중은 무작위와 같은 13/188, 점진 전이 가중치에서 optimizer를 재초기화하면 16/188, 같은 가중치에서 Adam·LR 이력을 이어가면 32/188이다. 이는 optimizer와 scheduler 이력의 **결합 효과**이며 Adam 모멘트 단독 효과는 식별하지 않았다. 한 초기화 시드에서 얻은 비교다. [비교 영수증](matched-small.json)

새 clean에서 noisy로 옮기자 LOCATA 무음 오검출은 **171/171 → 4/171**, 활성 창 출력은 **522/522 → 315/522**였다. 같은 정답 화자 수 조건에서 LOCATA MAE는 50.59°에서 45.29°로 감소했다. RSL Test는 적중률이 27.15%에서 30.16%로 높아졌으나 MAE도 40.44°에서 43.71°로 커졌다. RSL Dev에서는 두 지표가 모두 악화됐다.

### D. 실제 해결한 문제

| 문제 | 확인된 원인 | 실제 수정 | 수정 전 | 수정 후 | 독립 검증 |
|---|---|---|---|---|---|
| RSL 음원 누락 여부 | 명목 발화 중 스테레오 1개, 논문의 나머지 279개는 설명 미공개 | 전체 TAR 및 변환 해시 원장 생성 | 이유 불명 280개 | 공개본의 4마이크 발화 미평가 0개 | scored Dev·Test 모든 해시 일치 |
| LOCATA 분모 | 출력 창 수가 다른 녹음들을 먼저 평균하고 split에 동일 가중 | per-frame 가중치 CSV 생성 | 분자 54에서 81.93%를 직접 설명하기 어려움 | 54/74, 54/522와 macro 81.93% 각각 복원 | CSV 가중합과 기존 nested scorer 일치 |
| Nemotron 부가 지표 | 전체 DER만으로 식별할 수 없는 화자 수 오류 | 지정 revision의 scorer로 SCA·MAE·그룹별 DER 산출 | pinned 공개 RTTM의 종합 DER 대조 | 등록된 공개 부가 지표 64개 중 56개 공차 내 | 새 디렉터리에서 원시 RTTM 재채점 |
| Small 전이 효과 | 직접 축소 시 공간 정보 손실, 기존 비교의 optimizer 이력 차이 | 두 종류의 전이 가중치를 각각 fresh optimizer에서 학습 | 같은 장면이나 다른 warm-up | 세 fresh 분기에서 실제 update·LR·장면 일치 | 전체 실녹음 endpoint 및 held-out probe |
| 미사용 배열 일반화 | 새 발화에 강한 상대위상도 다른 배열에서 readout 성능 하락 | 점진 전이 Small에 새 발화·방, 공동 yaw·배선 순열로 clean CE 연속 학습 | 미사용 배열 22/64 | 45/64, 독립 잔향 방은 32→30/188 | 별도 speaker/geometry probe와 RSL/LOCATA 전체 평가 |
| B512 입력 대기 | microbatch 준비와 gradient 계산이 직렬 | 학습 진입점에 1 microbatch 선로딩 추가 | 3,217 / 4,238 samples/s | 3,843 / 5,336 samples/s | 두 비교에서 최종 파라미터·Adam SHA-256 동일 |

6M의 블록 0·4, 각 attention의 output kernel norm으로 정한 head 0·2, 대응 Q/K/V·output projection을 사용했다. 같은 shape의 patch projection, CLS, positional parameter, spatial MLP와 세 분류 head는 원래 값 그대로 복사했다. 마이크 위치 임베딩은 좌표에서 계산한다. 프레임·시퀀스 임베딩 파라미터와 생략한 원본 텐서 이름, 선택 축과 해시는 [텐서 매핑](small-parameter-map.json)에 있다. 원본 추론에는 gain 수정이나 새 decoder를 적용하지 않았다. Oracle·estimated VAD, gain·decoder·physics hybrid의 이전 측정은 [별도 결과](../ivan-20261212/README.md)에 보존했다.

12명의 dev-clean 발화로 별도 방향 probe를 만들었다. 8명으로 ridge를 적합하고 다른 4명에서 평가했다. 발화·방위·spacing·geometry·배선·방을 교차했고, 평가 패널당 96예다. 원본 raw phase의 새 발화 적중은 6.25%, IPD는 100%, 동일 IPD readout의 새 geometry 적중은 7.29%였다. 6M block 3과 4의 새 발화 적중은 각각 100%인데, 직접 축소한 미학습 Small의 두 번째 블록에서는 13.54%였다. 최신 clean의 spatial embedding probe는 기존 점진 clean 대비 새 발화 44.79→72.92%, 미사용 spacing 33.33→54.17%, 미사용 geometry 17.71→23.96%다. 이는 조건부 선형 readout의 정확도다. 원래 모델 head 성능은 표 C에 있다. [합성 장면·화자·좌표·RIR·파형 해시](probe-scenes.jsonl) · [층별 probe](direction-probes.json)

**학습 재실행.** 13,312회 시점의 원본 가중치와 AdamW에서 1,024 update를 별도 프로세스 두 개로 재학습했다. 기존 GPU 실행의 초기반사 파형 합산에서 같은 입력을 반복해도 샘플 값이 달랐다. XLA 결정적 연산 옵션을 켜자 시험한 14회 파형 대조에서 최대 절대차가 모두 0이었다. 두 독립 재학습의 16,384개 source draw와 가중치 SHA-256, wall time을 제외한 AdamW 상태가 일치했다. 과거 비결정적 실행과는 draw가 일치하고 가중치의 최대 절대차는 0.01845였다. 표 C는 보존한 원래 체크포인트의 전체 점수다. [기존 파형 반복](wave-original.json) · [결정적 파형 반복](wave-deterministic.json) · [재학습 해시](rotation-replay.json)

### E. 학습 비용 및 진행량

GPU시간은 구간 내 입력 대기와 검증을 포함한 trainer wall time이다. 별도 CPU RIR 생성, 모델 로드·컴파일 및 전체 실녹음 평가 시간은 일부가 구간 밖이다. 앞선 분기와 후속 분기의 시간을 더해 단일 from-scratch 경로로 보고하지 않았다.

| 모델 또는 이번 구간 | Effective batch | Update | 250 ms sample exposure | 고유 source RIR | GPU시간 |
|---|---:|---:|---:|---:|---:|
| 무작위 대조 | 8×2 = 16 | 8,192 | 131,072 | 82,528 | 0.0224 |
| 직접 축소·fresh | 8×2 = 16 | 8,192 | 131,072 | 82,528 | 0.0216 |
| 점진 전이·fresh | 8×2 = 16 | 8,192 | 131,072 | 82,528 | 0.0226 |
| paired-rotation | 16×2 = 32 | 8,192 | 262,144 | 34,288 | 0.0269 |
| paired-noisy | 8×2 = 16 | 3,072 | 49,152 | 1,024 | 0.0103 |

clean에서는 131,072개의 source draw 각각에 좌표·배선을 함께 바꾼 입력을 추가했다. 총 262,144개의 250 ms 입력이고 고유 발화 crop은 127,551개, 화자는 251명이다. 보정한 256개 방 외에 procedural 방 4,222개를 사용했다. 평가용 dev-clean과 화자·발화 중복은 0이다. 보정 방의 ID 및 8마이크 배열 거리 지문도 독립 방과 겹치지 않았다. noisy 구간은 512개 보정 방의 1,024 RIR을 사용한 독립 후속 실험이다. [표본·해시·재개 상태](rotation-exposure.json)

새 noisy 구간의 실제 표본은 clean 2,307, speech+distractor 44,385, distractor-only 2,335, silence 125개다. mixed draw의 SNR은 −5.00~15.00 dB였다. held-out 합성 clean speech 384창의 강제 방향 Acc@10은 19.79→19.01%, 방향 coverage는 100→83.59%였다. distractor-only 오검출은 100→79.95%였다. 실제 음성 coverage 손실과 잔여 간섭음 오검출이 모두 남는다. ESC-50 fold 1–4를 학습, fold 5를 평가에 사용했다. 원저자의 Freesound sample 명단과의 동일성은 미확인이다. [RMS·SNR·posterior·entropy 및 세 head](paired-noisy-synthetic.json) · [기존 clean/noisy의 같은 대조](noisy-pair.json)

논문의 공개 encoder 설정은 150만 RIR·400만 LibriSpeech snippet, image source, 3–8마이크·7–18 cm 배열, 최소 음원 거리 0.1 m, 최대 방 10.5×10.5×5 m, 벽 재질 13종, RT60 평균 0.47초(0.08–1.42초), speech·distractor dropout 각 5%다. clean global batch 512, warm-up 2,000, peak 1e−4, end 1e−5, cosine horizon 1,500,000, 종료 670,000이다. noisy는 30,000 update, peak 1e−5 및 end 9e−6다. 로컬 noisy warm-up·AdamW 세부값과 Small 전용 설정은 저자 확인 전이다. 새 clean 종료 update에 적용된 LR은 약 9.996e−5다. [실제 optimizer 로그](../phase-learning-20261211/paired-rotation/step-21504.json) · [논문 §3](https://arxiv.org/html/2601.21124v2#S3)

**자원 결정.** RTX 5080 15% allocator 제한을 유지했다. 캐시가 준비된 B512 clean의 두 번째 비교에서 8.28→10.42 update/s였다. 이때 allocator peak는 261→278 MB였고, 장치 전체 사용량과 GPU 연산 사용률은 별도 관측값이다. 동일한 새 방 32개에서 2→4 CPU worker는 25.93→15.47초, 1.68배였으며 모든 RIR 해시가 일치했다. 4 worker의 이 표본을 75만 방으로 환산하면 약 101시간이다. 재시도 횟수와 RT60에 민감하다. cached throughput으로 전체 cold 학습시간을 환산할 수 없다. 기존 end-to-end 추정은 RTX 5080 약 401 점유시간이다. 신규 최적화로 전 구간이 얼마나 단축되는지는 미측정이다. [성분별 H2D·forward·forward+backward·I/O](batch512-prefetch-replay.json) · [CPU 생성](rir-workers.json) · [기존 end-to-end 근거](../phase-learning-20261211/batch512-components.json)

완전한 RIR cache의 기존 추정은 약 230 GB다. 측정 시 외장 볼륨 여유 198 GiB는 약 213 GB였으므로 전체 preload에는 여유분을 더해 최소 250 GB의 사용 가능한 승인 공간을 요청한다. 메모리 상한 변경 시 예상 배속은 검증되지 않았다. 상한 유지 상태에서 micro 16→32, accumulation 32→16으로 B512를 유지한 프로파일을 먼저 비교할 수 있다. 추가 장비 예산 시나리오로 H100 SXM 1개는 시간당 $4.89, 2개는 합계 $9.58이다. RIR 사전 준비 후 1개·2개에서 각각 1시간 실측할 경우 GPU 사용료 합계 $14.47(세전)이다. 전체 견적은 700,000 update ÷ 실측 update/s ÷ 3,600 × 시간당 요금에 스토리지·세금을 더한다. H100 실처리율은 미측정이다. 저자 Small checkpoint와 scorer를 제공받는 경로에는 이 학습 비용이 들지 않는다. [Lambda 공개 요금](https://lambda.com/pricing)

### F. 남은 필수 의존성

| 미완료 조건 | 실제 blocker | 사용자 최소 조치 | 해결 직후 실행 명령 또는 진입점 |
|---|---|---|---|
| Nemotron 헤드셋 논문 6·확장 8 | Ivan이 정확한 track selection·명령을 확인하지 못함 | per-recording 입력 목록과 혼합 script 또는 mono 해시 확보 | [headset-inputs.json](../ivan-20261212/headset-inputs.json)과 대조, 다르면 [revision 평가기](../../local/by_model/nemotron/nemo_revision_eval.py)로 두 셋 각 4지연 |
| DIHARD 논문 3·확장 4 | LDC2022S14 원음·RTTM 1/259 | 승인된 Eval 루트 제공 | `run_licensed_split.sh dihard3 CORPUS SRC NEW_PRIVATE_OUT` |
| CALLHOME 논문 3·확장 4 | LDC2001S97 Disc 8 원음 0/250 | 승인된 Disc 8 mono 및 시간축 확인 | `run_licensed_split.sh callhome2 CORPUS SRC NEW_PRIVATE_OUT` |
| Nemotron 공개 부가 지표 | 8개 수치 미달, 5개 조건에 분포 | 헤드셋 계약 확인, SC에는 저자 session별 speaker count 대조가 필요 | [등록 scorer](../../local/by_model/nemotron/nemo_registered_metrics.py) |
| PhaseCoder 6M·공식 Small | Dev 명단, LOCATA Task 2 14개, VAD·no-source·집계 규칙, Small checkpoint·recipe 미확보 | 저자 명단·scorer 및 Small Orbax 제공 | 공개 6M은 저장된 프레임을 ID·시각으로 결합, Small은 제공 configuration과 일치하는 JAX loader 확인 후 평가 |
| PhaseCoder Gemma 24셀 | backbone revision, LoRA·projector·변경 token, spatial 추출·alignment, SFT·curriculum, 질문·reference·parser·generation config | 저자 bundle 또는 동등성 근거 제공 | 제공 parser·generation entry point는 파일 수령 후 확정 |
| 독립 from-scratch 재현 | Small 전용 처방과 데이터 분포 미확인, 무작위와 직접 축소 경로의 공간 일반화 실패 | 공식 Small recipe 또는 승인 자원 견적 검증 | [B512 entry point와 자원 측정 명령](commands.md) |

사용자는 추가 기관 경로나 저자 자료가 없다고 확인했다. 두 메일 스레드를 확인했고 PhaseCoder에는 수신 회신이 없었다. 공개 PhaseCoder HEAD는 고정 revision과 일치했다. Nemotron 저자 후속 문의는 초안으로만 보존했다. 기관 권리 확인·견적 요청 절차, 전체 파일 명단 및 승인된 경로 입고 후 호출 방법은 한곳에 정리했다. [기관 요청과 저자 초안](author-requests.md)
