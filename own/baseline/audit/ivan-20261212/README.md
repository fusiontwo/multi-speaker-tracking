# Nemotron과 PhaseCoder 최종 재현 판정 · 2026-12-12

## A. 전체 재현 진행

| 모델 | 기존 Practical | 신규 PASS | 최종 Practical | Strict PASS | 남은 문제 |
| --- | --- | --- | --- | --- | --- |
| Community-1 | 7/12 | 0 | 7/12 | 6/12 | 접근 4, 입력 프로토콜 1 |
| DiariZen | 12/16 | 0 | 12/16 | 10/16 | 접근·평가 자산 및 입력 프로토콜 |
| DiCoW | 20/20 | 0 | 20/20 | 16/20 | 종결 |
| Dixtral | 4/10 | 0 | 4/10 | 3/10 | NOTSOFAR 생성 반복과 자산 |
| LS-EEND | 2/17 | 0 | 2/17 | 0/17 | oracle SAD 및 접근·자산 |
| Nemotron | 16/32 | 0 | 16/32 | 0/32 | 헤드셋 2종, 제한 음원 2종 |
| PhaseCoder | 0/7 | 0 | 0/7 | 0/7 | Small 일반화·공식 가중치, 6M scorer |
| SPATEX | 8/12 | 0 | 8/12 | 0/12 | fixed-4 자산 |
| 전체 | 69/126 | 0 | 69/126 | 35/126 | 공개 inference 8/8, Gemma Adam 11,000·내부 G3 8/8, 공식 0/24 |

## B. Nemotron

DER는 %, 절대 차이는 %p다. 별표는 모델 카드의 추가 지연이다. 저자 지정 NeMo `ca3f93a`의 기존 BF16 실측을 사용했다.

| 데이터셋 | 지연 (s) | 논문 또는 카드 | 실측 | 절대 차이 | 입력 계약 | 판정 |
| --- | --- | --- | --- | --- | --- | --- |
| AliMeeting Test Near | 30.4 | 6.4 | 6.411 | 0.011 | 저자 채널·명령 미확인 | NUMERICAL PASS |
| AliMeeting Test Near | 1.04 | 6.59 | 6.581 | 0.009 | 저자 채널·명령 미확인 | NUMERICAL PASS |
| AliMeeting Test Near | 0.64* | 6.74 | 6.730 | 0.010 | 저자 채널·명령 미확인 | NUMERICAL PASS |
| AliMeeting Test Near | 0.32 | 7.19 | 7.199 | 0.009 | 저자 채널·명령 미확인 | NUMERICAL PASS |
| AliMeeting Test Far | 30.4 | 10.47 | 10.473 | 0.003 | 확인 | PRACTICAL PASS |
| AliMeeting Test Far | 1.04 | 10.8 | 10.821 | 0.021 | 확인 | PRACTICAL PASS |
| AliMeeting Test Far | 0.64* | 11.03 | 11.020 | 0.010 | 확인 | PRACTICAL PASS |
| AliMeeting Test Far | 0.32 | 11.6 | 11.639 | 0.039 | 확인 | PRACTICAL PASS |
| AMI Test MHM | 30.4 | 9.25 | 9.200 | 0.050 | 확인 | PRACTICAL PASS |
| AMI Test MHM | 1.04 | 9.48 | 9.510 | 0.030 | 확인 | PRACTICAL PASS |
| AMI Test MHM | 0.64* | 9.62 | 9.690 | 0.070 | 확인 | PRACTICAL PASS |
| AMI Test MHM | 0.32 | 10.05 | 10.015 | 0.035 | 확인 | PRACTICAL PASS |
| AMI Test SDM | 30.4 | 11.14 | 11.110 | 0.030 | 확인 | PRACTICAL PASS |
| AMI Test SDM | 1.04 | 12.8 | 12.816 | 0.016 | 확인 | PRACTICAL PASS |
| AMI Test SDM | 0.64* | 13.06 | 13.176 | 0.116 | 확인 | PRACTICAL PASS |
| AMI Test SDM | 0.32 | 12.95 | 13.392 | 0.442 | 확인 | PRACTICAL PASS |
| NOTSOFAR1 MHM | 30.4 | 6.77 | 7.030 | 0.260 | 저자 채널·명령 미확인 | NUMERICAL PASS |
| NOTSOFAR1 MHM | 1.04 | 7.7 | 7.730 | 0.030 | 저자 채널·명령 미확인 | NUMERICAL PASS |
| NOTSOFAR1 MHM | 0.64* | 7.99 | 8.017 | 0.027 | 저자 채널·명령 미확인 | NUMERICAL PASS |
| NOTSOFAR1 MHM | 0.32 | 8.65 | 8.640 | 0.010 | 저자 채널·명령 미확인 | NUMERICAL PASS |
| NOTSOFAR1 SC | 30.4 | 11.0 | 10.994 | 0.006 | 확인 | PRACTICAL PASS |
| NOTSOFAR1 SC | 1.04 | 12.77 | 12.895 | 0.125 | 확인 | PRACTICAL PASS |
| NOTSOFAR1 SC | 0.64* | 13.35 | 13.320 | 0.030 | 확인 | PRACTICAL PASS |
| NOTSOFAR1 SC | 0.32 | 14.53 | 14.406 | 0.124 | 확인 | PRACTICAL PASS |
| DIHARD III | 30.4 | 12.73 | 미측정 | — | manifest 확보, 원음 부족 | BLOCKED_ACCESS |
| DIHARD III | 1.04 | 13.18 | 미측정 | — | manifest 확보, 원음 부족 | BLOCKED_ACCESS |
| DIHARD III | 0.64* | 13.28 | 미측정 | — | manifest 확보, 원음 부족 | BLOCKED_ACCESS |
| DIHARD III | 0.32 | 13.55 | 미측정 | — | manifest 확보, 원음 부족 | BLOCKED_ACCESS |
| CALLHOME-Part2 | 30.4 | 9.1 | 미측정 | — | manifest 확보, 원음 부족 | BLOCKED_ACCESS |
| CALLHOME-Part2 | 1.04 | 10.29 | 미측정 | — | manifest 확보, 원음 부족 | BLOCKED_ACCESS |
| CALLHOME-Part2 | 0.64* | 10.66 | 미측정 | — | manifest 확보, 원음 부족 | BLOCKED_ACCESS |
| CALLHOME-Part2 | 0.32 | 11.32 | 미측정 | — | manifest 확보, 원음 부족 | BLOCKED_ACCESS |

논문 표 1 Practical **12/24**, 수치 충족 **18/24**. 공개 데이터는 수치 18/18·입력 검증 12/18, 제한 데이터는 전체 평가 0/6이다. 논문 공개 18조건의 절대차 중앙값은 0.030%p, 최대는 0.442%p였다. 카드 추가 공개 지연은 수치 6/6, 확장 Practical 원장은 16/32다. [조건별 원측정](nemotron-conditions.csv) · [런타임](runtime.json)

## C. PhaseCoder 공식 가중치와 독립 가중치

| 모델·경로 | 평가셋 | 논문 MAE / Acc@10 | 실측 MAE / Acc@10 | Coverage 또는 분모 | 프로토콜 | 판정 |
| --- | --- | --- | --- | --- | --- | --- |
| 공개 6M · 기본 | RSL Test | 11.63 / 82.31 | 11.15 / 82.13 | 11,841/35,064 전체 | 출력 창 macro, 저자 마스크 미확인 | NUMERICAL PASS |
| 공개 6M · 기본 | RSL Dev | 4.33 / 95.54 | 4.65 / 97.76 | 183,210/208,721 전체 | 같음 | NEEDS FIX · Acc 차이 2.22%p |
| 공개 6M · 기본 | LOCATA | 7.44 / 86.96 | 7.46 / 81.93 | 74/522 활성 | 독립 우세 화자, split 동일 가중 | NEEDS FIX · Acc 차이 5.03%p |
| 공개 6M · WebRTC와 출력 교집합 | RSL Test | 11.63 / 82.31 | 10.26 / 83.38 | 11,054/13,135 VAD 활성 | 외부 VAD | 독립 채점 |
| 공개 6M · oracle 화자 수 | LOCATA | 7.44 / 86.96 | 11.42 / 62.45 | 522/522 활성 | K 강제·일대일 대응·창 pooled | oracle 진단 |
| 공개 6M · 기본 | LOCATA Task 3 | 9.85° | 10.98° | 별도 이동 과제 | 기존 독립 평가 | RESEARCH READY · MAE 공차 밖 |
| 저자 Small | RSL Dev / Test / LOCATA | 아래 표 | 미측정 | — | 가중치·scorer 미확보 | BLOCKED |

| 가중치·학습 경로 | RSL Dev | RSL Test | LOCATA | 근거 |
| --- | --- | --- | --- | --- |
| 논문 Small | 22.12° / 28.03% | 27.77° / 45.73% | 12.87° / 40.00% | — |
| 무작위 초기화·기존 clean 2,048 | 89.82° / 6.93% | 89.69° / 8.45% | 90.52° / 5.05% | [실측](../phase-learning-20261211/clean-2048/real/endpoint.json) |
| 무작위 초기화·원래 입력 4,096 | 89.93° / 6.95% | 90.04° / 14.91% | 99.12° / 3.75% | [실측](../phase-learning-20261211/array-transfer/real-native/endpoint.json) |
| 무작위 초기화·상대위상 4,096 | 66.23° / 14.72% | 63.41° / 25.28% | 121.93° / 0.21% | [실측](../phase-learning-20261211/array-transfer/real-relative/endpoint.json) |
| 무작위 초기화·동일 3–8채널 8,192 | 90.00° / 6.97% | 89.33° / 3.21% | 48.83° / 9.16% | [실측](../phase-learning-20261211/scratch-rooms/real/endpoint.json) |
| 6M 전이·기본 Small 5,120 | 86.00° / 8.17% | 85.49° / 12.47% | 43.53° / 18.07% | [실측](../phase-learning-20261211/progressive-small/real/endpoint.json) |
| 6M 전이·clean 13,312 | 27.54° / 29.58% | 42.11° / 32.89% | 70.55° / 5.18% | [실측](../phase-learning-20261211/native-rooms/real/endpoint.json) |
| 같은 clean에서 noisy 3,072 | 28.70° / 27.43% | 49.51° / 29.50% | 43.58° / 11.09% | [실측](../phase-learning-20261211/native-noisy/real/endpoint.json) |

위 독립 Small 표에서 RSL은 외부 WebRTC가 활성으로 판정한 창마다 한 방향을 요구한 녹음별 macro, LOCATA는 정답 화자 수로 일대일 대응한 녹음별 점수를 두 split에 동일 가중했다. 논문 허용 오차를 두 지표에서 동시에 충족한 신규 조건은 0개다. Dev의 총 25,919개 중 WebRTC 활성 창이 있는 25,843개 녹음이 독립 Small macro에 기여했다.

| 실제 decoder | 셋 | 활성 중 출력 | 무음 중 출력 | 출력 창 MAE / Acc@10 |
| --- | --- | --- | --- | --- |
| 무작위 Small · 동일 3–8채널 | dev | 160725/160746 | 10296/10298 | 89.92° / 6.99% |
| 무작위 Small · 동일 3–8채널 | test | 13134/13135 | 16659/16659 | 89.83° / 3.09% |
| 무작위 Small · 동일 3–8채널 | LOCATA | 520/522 | 169/171 | 37.20° / 20.58% |
| 6M 전이·clean 13,312 | dev | 160746/160746 | 10298/10298 | 29.05° / 28.58% |
| 6M 전이·clean 13,312 | test | 13135/13135 | 16659/16659 | 62.41° / 23.07% |
| 6M 전이·clean 13,312 | LOCATA | 522/522 | 171/171 | 64.02° / 11.88% |
| 같은 clean에서 noisy 3,072 | dev | 31251/160746 | 373/10298 | 24.61° / 31.23% |
| 같은 clean에서 noisy 3,072 | test | 1345/13135 | 103/16659 | 46.53° / 32.43% |
| 같은 clean에서 noisy 3,072 | LOCATA | 315/522 | 8/171 | 32.58° / 21.90% |

RSL 마지막 열은 무음 포함 모델 출력 창의 녹음 macro다. LOCATA 마지막 열은 활성 화자 중 가장 가까운 방향과의 pooled 오차다. 최종 CUDA 평가에서 LOCATA 완전 무음 171창 중 clean은 171창, noisy는 8창에 방향을 출력했다. 동일 체크포인트의 CPU 보조 평가에서 LOCATA oracle MAE / Acc@10은 clean 69.00° / 5.17%, noisy 42.53° / 12.79%였다. 표의 CUDA 수치는 동일 백엔드 재검산과 일치했다. 공개 6M 입력 gain, 확률합 decoder, 둘의 조합 및 위상차 readout은 독립 경로다. 위상차 단독 463/768, Small 결합 453/768, 공개 6M 단독 406/768, 공개 6M 결합 475/768의 기존 판정을 유지했다. [경로별 기존 실험](../../README.md)

## D. 직접파 64개와 단일 조건 변화

| 모델 | 초기 64개 | 학습 후 64개 | 새 발화 | 새 배열 | 새 방¹ | update |
| --- | --- | --- | --- | --- | --- | --- |
| 공식 구조 Small · 기존 GPU | 9/64 | 64/64 | 3/64 | 7/64 | 41/64 | 64 |
| 공식 구조 Medium · 기존 GPU | 8/64 | 64/64 | 8/64 | 6/64 | 40/64 | 96 |
| 상대위상 Small · CPU | 4/64 | 64/64 | 64/64 | 9/64 | 60/64 | 64 |
| 무작위 Small · GPU | 무작위 | 8/64 | 8/64 | 1/64 | 8/64 | 4,096 |
| 무작위 Small · 동일 3–8채널 | 무작위 | 6/64 | 6/64 | 9/64 | 6/64 | 8,192 |
| 전이 Small · clean | 전이 | 18/64 | 19/64 | 22/64 | 17/64 | 13,312 |
| 전이 Small · noisy | clean에서 재개 | 20/64 | 14/64 | 23/64 | 23/64 | 3,072 |

표의 적중은 방향을 요구한 64개 창에 대한 Acc@10 분자다. ¹ 같은 발화·위치·배열에 1차 반사를 적용한 통제 패널이다. 독립 잔향 방 점수는 F의 별도 평가다. 기존 고정 학습은 근거리의 32개 위치에 두 발화를 놓았고, 고도·거리도 이 유한 표본에서 식별 가능했다. 원거리의 거리 식별에 일반화할 근거는 없다. [초기·최종 no-source 확률](../phase-learning-20261211/fixed-presence.json)

## E. 수정 효과

| 문제 | 실제로 바꾼 조건·코드 | 수정 전 | 수정 후 | 독립 검증 |
| --- | --- | --- | --- | --- |
| 발화 변경에 취약 | 기준 마이크 대비 STFT 위상 · phase_fixed_fit.py | CPU Small 새 발화 7/64 | 64/64 | 새 화자 10→64/64, 새 배열 8→9/64 |
| 원래 입력으로 전이 | 공통 위상 제거량을 512회에 걸쳐 0으로 복귀 · phase_utterance_fit.py | 미사용 발화 60/512 | 1,024회 뒤 68/512 | 8방위 균등 기대 64/512 |
| 6M 일괄 축소 | 공식 6M의 추가 head·블록을 점진적으로 제거 · phase_progressive_small.py | 일괄 축소 시 새 배열 2/64 | 5,120회 후 기본 Small 24/64 | 학습 파라미터 1,533,253개, 평가 때 추가 블록 0개 |
| 6채널 직접파 편중 | 3–8채널·새 1차 반사 방·보정 RIR 256개 방 · phase_room_continue.py | 독립 clean 방 20/188 | 32/188 | 동일 dev-clean 4·6·8채널, 새 방 1차 반사 렌더 최대 절대 오차 4.94×10⁻⁶ 미만 |
| 6M 전이와 3–8채널 학습의 기여 구분 | 같은 8,192회 데이터에 무작위 Small·새 AdamW 적용 | 무작위 Small 새 방 13/188 | 6M 전이 후 같은 구간 32/188 | 발화·시작 샘플·RIR·장면 종류·채널 수·방위 클래스 131,072행 동일. 초기 가중치와 Adam·warm-up 이력은 다름 |
| RIR·LR 연결 | 기존 보정 생성기와 실제 Adam schedule 재사용 | 과거 12,287번째 LR 1×10⁻⁵ | 같은 update에서 약 1×10⁻⁴ | 신규 보정 RIR 사용 이력·실측 T20 및 LR 기록 |

상대위상 실험에서는 공식 파라미터 수, 세 head loss와 decoder를 유지했다. 점진적 축소에서는 추가 6M 블록과 head를 고정하고 Small 파라미터만 최적화했다. 둘 다 저자 Small 체크포인트를 사용하지 않았다.

## F. 학습량·계산 비용

| 모델·구간 | 배치 | update | 표본 노출 | 고유 crop / 화자 | 고유 다채널 RIR | GPU 점유 h | 끝 LR | 개발 성능 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 기존 Small clean | 512 | 2,048 | 1,048,576 | 24,576 / 251 | 8,192 | 1.1721 | 1×10⁻⁴ | 새 clean 방 12/188 |
| 원래 입력 / 상대위상 각 분기 | 32 | 4,096 | 131,072 | 107,540 / 222 | 122,880 | 0.0170 공동 | 0.0001 | 새 발화 8/64 및 64/64 |
| 발화 교체·기본 위상 복귀 | 64 | 1,024 | 65,536 | 1,988 / 1 | 32 | 0.0104 | 0.0003 | 미사용 발화 68/512 |
| 6M 전이 | 16 | 5,120 | 81,920 | 72,035 / 222 | 31,328 | 0.0265 | 0.0001 | 새 clean 방 20/188 |
| 무작위 Small · 동일 3–8채널 | 16 | 8,192 | 131,072 | 127,454 / 251 | 82,528 | 0.0224 | 0.0001 | 새 clean 방 13/188 |
| 전이 clean 연속 구간 | 16 | 8,192 | 131,072 | 127,454 / 251 | 82,528 | 0.1427 | 0.0001 | 새 clean 방 32/188 |
| 전이 noisy | 16 | 3,072 | 49,152 | 48,479 / 251 | 512 | 0.0125 | 1e-05 | 간섭 방 활성 적중 21/172 |

무작위 대조에서는 이미 생성한 256개 방을 재사용해 방 생성 대기 시간이 줄었다. 무작위 대조 모델은 4·6·8채널 독립 clean 패널에서 각각 5·3·5개를 맞혔다. 전이 모델의 대응 적중은 10·11·11개다. 전이 경로의 clean 누적은 13,312회·212,992표본이다. noisy는 같은 clean 가중치에서 새 Adam으로 시작했다. 시간에는 입력 대기와 구간 검증이 포함되며, 두 분기를 함께 실행한 시간은 두 번 합산하지 않았다. [고유 발화·방·배열·RIR 재사용 및 체크포인트 SHA-256](../phase-learning-20261211/transfer-exposures.json) · [배치 512 구성요소 실측](../phase-learning-20261211/batch512-components.json)

| 실측 B512 (초) | 입력 준비 | convolution·혼합 | 특징 | 역전파·누적 | Adam | update 전체 | 상태 저장 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 0.050 | 0.022 | 0.003 | 0.070 | 0.001 | 0.149 | 0.022 |
| noisy | 0.056 | 0.036 | 0.004 | 0.070 | 0.001 | 0.163 | 0.030 |

세 update 중앙값, 16개씩 32번 누적, 보정 RIR 캐시, 각 성분 GPU 동기화 조건이다. 별도 실측에서 2 CPU worker로 방 12개를 생성하는 데 10.81초가 걸렸다. 일반 학습 진입점의 B512 clean 2,048회는 4,219.57초였고, 같은 처리율로 670,000회는 약 383 GPU 점유시간이다. 신규 3–8채널 작업은 다른 배치이므로 이 외삽에 사용하지 않았다. RIR 준비·대기 시간이 clean과 같고 noisy update의 추가 비용이 배치 512 실측 차이와 같다는 가정에서는 noisy 30,000회 약 17시간, 전체 약 401시간이다. 공식 Small 전용 배치·스케줄 및 저자 장비의 실처리량은 미확인이다. 256개 신규 보정 방의 실제 shard 크기를 75만 방에 단순 비례한 저장량은 약 230 GB다. 디스크 사전 검사에서는 20 GB 하한·25 GB 시작 기준을 유지했다. 공개 WAV 20개를 검증 후 NTFS로 옮겨 루트 여유가 18.1→28.1 GB가 됐다. 원래 경로는 같은 보관본으로 연결된다. [파일별 해시](../phase-learning-20261211/alimeeting-cache-archive.json)

RTX 5080에서 256 update마다 읽은 장치 전체 GPU 사용률의 중앙값은 점진적 전이 65%, 전이 clean 연속 구간 38%, noisy 40%, 무작위 대조 47%였다. 점진적 전이 중 별도 3초 간격 표본의 최대 온도는 62°C, 장치 전체 최대 메모리는 3,390 MiB였다. [자원 실측](../phase-learning-20261211/progressive-small/resource-samples.csv)

논문은 AdamW, 배치 512, warm-up과 cosine decay, clean 670,000회 및 noisy 30,000회, 배열·방·발화 무작위화와 발화·간섭원 dropout을 기술한다. 이 설정 전부를 저자 Small에 적용했는지는 미확인이다. [논문 학습 조건](https://arxiv.org/html/2601.21124v2)

실제 학습의 256회 간격 손실·채널 수별 검증·출력 클래스 빈도는 각 디렉터리의 `step-*.json`에 있다. 공개 구조로 내보낸 clean 체크포인트들의 평균 no-source 확률은 동일한 평가 파형과 CPU float32에서 측정했다. [무작위 Small 학습 기록](../phase-learning-20261211/scratch-rooms/) · [체크포인트별 활성·부재 확률](../phase-learning-20261211/native-presence.json)

## G. 남은 외부 의존성과 재개

| 필요 자산 | 영향 조건 | 확보 상태 | 최소 조치 | 확보 후 실행 |
| --- | --- | --- | --- | --- |
| 저자 혼합 명령·채널 또는 mono 해시 | AliMeeting Near, NOTSOFAR MHM | SoX 가능성만 회신 | 저자 설정 또는 해시 제공 | headset-inputs.json과 대조. 입력이 같으면 기존 RTTM 재사용 |
| LDC2022S14 Eval, LDC2001S97 Disc 8 | Nemotron 제한 6셀 | 음원 1/259, 0/250 | 승인된 음원 경로 제공 | 아래 nemo_author_manifest.py로 바인딩 후 네 지연 nemo_licensed.py |
| 공식 Small 모델·Small recipe | Small 세 평가셋 및 from-scratch | 미확보 | 저자 자산 제공 | 배포 SHA-256·형식 검증 후 추론. 독립 NNX 가중치는 아래 phase_small_endpoint.py |
| RSL·LOCATA 명단·scorer·마스크 | 공개 6M, 독립 Small | 로컬 명단·예측 확보 | 저자 평가 명단과 scorer 제공 | 기존 타임스탬프에 저자 마스크를 결합해 저자 scorer 실행. 진입점은 배포 형식에 의존 |
| Gemma LoRA·projector·공식 SFT·평가 자료 | 공식 24셀 | 로컬 Adam 11,000·G3 8/8 | 저자 자산 제공 | 원본 해시 검증 후 저자 평가 실행. 실행기·형식 미확인 |

아래는 `own/baseline`에서 실행하는 동일 실험의 재개·평가 명령이다. `--until`은 절대 update이며 완료한 상태에서는 추가 update가 발생하지 않는다.

```bash
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=.15 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.artifacts/env/phasecoder-gpu/bin/python
pc=local/by_model/phasecoder
run=audit/phase-learning-20261211
"$py" -IB "$pc/phase_array_transfer.py" --until 4096
"$py" -IB "$pc/phase_progressive_small.py" --until 5120
env JAX_PLATFORMS=cpu "$py" -IB "$pc/phase_room_continue.py" --prepare
"$py" -IB "$pc/phase_room_continue.py" --until 13312
"$py" -IB "$pc/phase_room_continue.py" --scratch --until 8192
"$py" -IB "$pc/phase_native_noisy.py" --until 3072
"$py" -IB "$pc/phase_small_endpoint.py" "$run/native-rooms/weights-13312.npz" locata test dev \
  --archive .artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz --dev-probes "$run/rsl-cache-verification.json" \
  --output "$run/native-rooms/real" --also-native "$run/native-noisy/weights-3072.npz" "$run/native-noisy/real"
"$py" -IB "$pc/phase_small_endpoint.py" "$run/scratch-rooms/weights-8192.npz" locata test dev \
  --archive .artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz --dev-probes "$run/rsl-cache-verification.json" --output "$run/scratch-rooms/real"
"$py" -IB "$pc/phase_pipeline_compare.py" endpoint --folder "$run/scratch-rooms/real" --checkpoint "$run/scratch-rooms/weights-8192.npz"
"$py" -IB "$pc/phase_pipeline_compare.py" endpoint --folder "$run/native-rooms/real" --checkpoint "$run/native-rooms/weights-13312.npz"
"$py" -IB "$pc/phase_pipeline_compare.py" endpoint --folder "$run/native-noisy/real" --checkpoint "$run/native-noisy/weights-3072.npz"
```

## 평가 음원과 저자 명단

Ivan이 보내 준 두 JSONL 파일을 원본 바이트 그대로 보관했다. 경로를 로컬 파일에 연결하면서 원본 순서, 녹음 ID, offset, duration과 화자 수를 유지했다. [원본 manifest](manifests/) · [녹음별 준비 상태](licensed/)

| 평가셋 | 명단 일치 | 명단 길이 합 | 원음 확인 | 참조 RTTM 확인 |
|---|---:|---:|---:|---:|
| DIHARD III Eval, LDC2022S14 | 259/259 | 33.008시간 | 1/259 | 1/259 |
| CALLHOME Part 2, LDC2001S97 Disc 8 | 250/250 | 8.546시간 | 0/250 | 250/250 |

두 manifest의 offset은 모두 0이며 UEM 경로는 없다. CALLHOME 화자 수도 공개 정답과 250개 모두 일치한다. iaab의 공개 RTTM 끝은 46.760초, manifest는 46.410초다. iatf는 각각 63.490초와 33.792초다. 두 파일은 평가 원음을 확보해 시간 기준을 확인할 대상이다. [CALLHOME 대조표](licensed/callhome2/coverage.json)

루트 파일시스템, 별도 NTFS 데이터 볼륨과 프로젝트의 25 GB 백업 아카이브에서 원음을 검색했다. DIHARD 공개 예시 DH_EVAL_0002는 체크섬과 길이 49.3191875초를 확인했다. LDC2001S97 카탈로그의 로컬 예시 SPHERE 파일은 헤더에 switchboard-2로 기록되어 있다. OpenSLR의 SRE2000 정답 압축 파일은 다시 다운로드해 기존 SHA-256과 일치함을 확인했다. 구성물은 RTTM, 화자 수, 구간표와 README다. 두 LDC 배포 페이지와 DIHARD 예시 다운로드 주소는 이 작업 시점에 점검 페이지를 반환했다. DIHARD 주최 측의 대회 라이선스 배포도 종료됐다. [LDC DIHARD](https://catalog.ldc.upenn.edu/LDC2022S14) · [LDC SRE2000](https://catalog.ldc.upenn.edu/LDC2001S97) · [DIHARD 주최 측 FAQ](https://dihardchallenge.github.io/dihard3/faq.html) · [OpenSLR 정답](https://www.openslr.org/10/)

## Nemotron 실행 조건

공식 체크포인트 revision은 `52a432672732425e4c19765b9fec9b5810e6f4ba`이고 SHA-256은 `867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d`다. RTX 5080에서 BF16, batch size 32, `max_batch_dur=3000`, encoder compile 비활성, 공식 지연별 파라미터와 기본 후처리를 사용했다. 3000초 하위 배치 상한은 로컬 16 GB GPU 설정이다. 공개 회의셋은 겹침을 포함하고 collar 0초를 사용했다. CALLHOME 목표 조건은 NeMo collar 0.25초다. 0.64초는 모델 카드 추가 조건이며, 나머지 세 지연은 논문 표 1에 있다. [NVIDIA 논문](https://arxiv.org/html/2611.12246v1) · [모델 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization)

저자 지정 NeMo는 `ca3f93a`, 이번 확인 시점의 main은 `7a9b3ff`다. 매 실행에서 실제 불러온 Sortformer 클래스가 선택한 소스 디렉터리에 있는지 확인했다. 두 버전에서 PyTorch 2.12.0+cu132와 하드웨어는 같다. 소스별 의존성에 맞춰 Lightning은 2.4.0과 2.6.6, Lhotse는 2.0.0a6과 2.0.1을 사용했다. [런타임과 소스 검증](runtime.json) · [저자 커밋](https://github.com/NVIDIA-NeMo/Speech/commit/ca3f93a516ff172e32951928aea6f96a977a7600) · [비교 커밋](https://github.com/NVIDIA-NeMo/Speech/commit/7a9b3ffd953fd47e2ed011c036776a2ea9556407)

AliMeeting Near는 헤드셋 60트랙으로 20개 회의를 혼합했다. NOTSOFAR-1 MHM은 379트랙으로 80개 회의를 혼합해 160개 평가 ID에 연결했다. SoX 14.4.2에서 `sox -R -m track1.wav ... mix.wav`로 PCM16을 생성했다. `-R`은 디더의 난수 시드를 반복 가능하게 고정한다. 시간 정렬과 사후 정규화는 적용하지 않았다. 이전 PCM24 산술평균과의 차이는 PCM16의 1 LSB 단위로 전체 RMS가 두 셋 모두 0.500, 최대가 각각 1.332와 1.430이었다. 채널 선택과 출력 파형의 저자 원본 일치 여부는 미확인이다. AMI MHM은 배포판의 Mix-Headset 파형을 사용했다. [트랙·혼합음별 SHA-256 및 파형 차이](headset-inputs.json)

각 셀은 원음과 공식 강제 정렬 참조를 사용한 녹음별 RTTM에서 독립 채점했으며, NeMo가 출력한 DER와 소수점 표시 정밀도에서 일치했다. 18개는 수치상 확인한 논문 조건의 수다. 두 헤드셋 혼합음에 대해 저자 측 채널 목록은 미확인이다. [32개 전체 조건](nemotron-conditions.csv)

DIHARD 공개 예시 DH_EVAL_0002 한 개에서 30.4 / 1.04 / 0.32 / 0.64초 DER는 각각 16.042 / 15.769 / 14.436 / 15.156%였다. 이 한 녹음의 결과는 표의 259개 전체 점수에서 제외했다.

### 저자 커밋과 main 비교

| main − 저자 커밋 DER (%p) | 30.4초 | 1.04초 | 0.32초 | 0.64초 |
|---|---:|---:|---:|---:|
| AliMeeting Test Near | 0 | 0 | 0 | 0 |
| AMI Test SDM | 0 | -0.000042 | 0 | -0.000084 |
| NOTSOFAR1 MHM | +0.000088 | +0.000088 | +0.000088 | -0.000118 |

같은 manifest와 체크포인트로 측정한 12쌍의 최대 절대차는 0.000118%p였다. 녹음 ID와 지연의 784개 조합 중 RTTM 772개는 바이트까지 일치했다. NOTSOFAR-1의 MTG_32090은 네 지연 모두 main에서 마지막 발화가 30 ms 길어졌다. 이 회의를 가리키는 두 ID가 전체 오류 시간을 60 ms 늘렸다. 0.64초에서는 MTG_32072에 해당하는 두 ID의 오류가 각각 70 ms 줄어 전체 차이의 부호가 바뀌었다. AMI SDM은 EN2002b의 1.04초·0.64초에서 오류 시간이 각각 10 ms·20 ms 줄었다. [달라진 RTTM 줄과 녹음별 오류 시간](paired-session-differences.json)

NOTSOFAR-1 MHM 30.4초 조건을 두 커밋에서 한 번씩 더 실행했다. 각 커밋의 최초 실행과 반복 실행에서 RTTM이 모두 일치했고 커밋 간 DER 차이 +0.000088%p도 반복됐다. [반복 실행 DER 및 RTTM 검산 해시](nsf-repeat.json)

### 헤드셋 혼합과 배치 상한 대조

NOTSOFAR-1의 MHM·SC 두 조건과 네 지연에서 배치 길이 상한을 3,000초에서 NeMo 기본값 36,000초로 바꿨다. 여덟 쌍 모두 RTTM과 DER가 동일했다. 같은 저자 커밋과 같은 순서·길이·참조에서 30.4초 지연의 헤드셋 입력만 이전 PCM24 혼합음으로 바꾸면 다음과 같다. [혼합음 대조 결과](headset-mix-comparison.csv) · [배치별 결과](nemotron-conditions.csv)

| 평가 조건 | 논문 DER | 이전 PCM24 산술평균 | SoX PCM16 | SoX − 이전 (%p) |
|---|---:|---:|---:|---:|
| AliMeeting Near | 6.40 | 6.4101 | 6.4109 | +0.0009 |
| NOTSOFAR-1 MHM | 6.77 | 6.7573 | 7.0297 | +0.2724 |

NOTSOFAR-1 MHM은 두 배치 상한에서 같은 차이가 나왔다. 이 셋의 30.4초 지연에서는 이전 혼합음이 논문과 0.013%p 차이였다. 저자가 사용한 채널 선택과 인코딩은 확인되지 않아 측정값만으로 저자 혼합 방식을 특정할 수 없다. 대조는 위 추론 명령에 `--previous-mix`를 더해 반복할 수 있다.

## PhaseCoder 표 1

MAE는 방위의 원형 절대오차(도), Acc@10은 절대오차가 10° 이하인 비율이다. 두 수치는 녹음별로 구한 뒤 평균했다. LOCATA는 개발·평가 split을 동일 가중했다. 프로젝트의 수치 일치 기준은 MAE ±1°, Acc@10 ±2%p를 동시에 충족하는 것이다.

| 공개 6M | 논문 MAE / Acc@10 | 모델이 방향을 출력한 창 | 채점한 창 | 실측 − 논문 |
|---|---:|---:|---:|---:|
| RSL Test | 11.63° / 82.31% | **11.15° / 82.13%** | 11,841 | −0.48° / −0.18%p |
| RSL Dev | 4.33° / 95.54% | 4.65° / 97.76% | 183,210 | +0.32° / +2.22%p |
| LOCATA, 가장 가까운 활성 화자 | 7.44° / 86.96% | 3.82° / 92.59% | 74 | −3.62° / +5.63%p |
| LOCATA, 수신 에너지가 가장 큰 활성 화자 추정 | 7.44° / 86.96% | 7.46° / 81.93% | 같은 74 | +0.02° / −5.03%p |

공개 6M의 세 셋 모두 이번에 원음에서 다시 추론했다. RSL Dev 고정 창 208,721개 중 앞선 두 실행과 방향 클래스가 달라진 창은 1개였다. 해당 창에서 이전 상위 두 클래스의 확률 차이는 0.00000017이었다. 녹음별 평균을 소수 둘째 자리까지 표시하면 세 번의 결과가 같다. RSL Test에서 외부 WebRTC 검출과 모델 출력을 함께 요구하면 11,054창에서 10.26° / 83.38%다. Test의 두 지표는 모델의 방향 출력만 요구할 때 수치 기준에 든다. 논문은 발화가 검출된 창이라고 기술하며 검출기와 프레임 명단은 공개 자료에서 확인하지 못했다. [RSL Test 재실행](phase-rsl-test.json) · [RSL Dev 재실행 및 두 선행 실행과 비교](phase-rsl-dev.json) · [PhaseCoder 논문 표 1](https://arxiv.org/html/2601.21124v2#S4)

LOCATA의 활성 522창 중 모델이 방향을 출력한 창은 74개(14.18%)다. §5의 지배적 음원 설명을 검토하기 위해 개별 재생 신호에서 8개 마이크까지의 주파수 응답을 추정하고, 번갈아 분리한 1초 블록에 적용했다. 추정에는 예측 방위를 사용하지 않았다. 이 기준으로 출력 창 74개 중 54개가 10° 이내였고, 522개 전체에서 방향 클래스 하나를 고르면 10.08° / 76.35%였다. 기존에 고정한 인과적 이득 보정은 같은 참조에서 출력 창을 467개로 늘렸으며, 8.64° / 79.30%를 기록했다. 무보정 출력을 각 split 내에서 프레임 단위로 합산한 뒤 두 split을 평균하면 8.43° / 77.70%다. 미사용 블록의 혼합음 설명력 R² 중앙값은 0.50으로, 추정한 지배적 화자에는 불확실성이 있다. 공개 Task 2는 15개, 논문은 14개이며 저자의 파일 명단과 다중 화자 대응 규칙은 미확인이다. [원음 추론](phase-locata.json) · [창별 참조와 오차](phase-locata-dominant.json)

고정 창의 시작점이 차이의 원인인지 확인하기 위해 연속 발화 시작점부터 250 ms 창을 다시 만들고 두 모델을 평가했다. RSL Dev는 해시로 확인한 원본 25,919개를 읽었다. 논문에 기재된 개수는 26,199개다. 아래 6M의 외부 화자 수 열은 모델이 무음으로 판정한 창에도 방향을 하나 이상 요구한다. 1.53M은 공개 구조로 2,048 update 독립 학습한 기존 체크포인트다. 저자 공개 가중치는 6M이며 Small의 세 데이터셋 모두 논문 수치와 큰 차이가 남는다. [공식 배포본](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa) · [Small 학습 이력](../phase-learning-20261211/clean-2048/receipt.json)

| 발화 시작점 기준 | 채점 창 수 (외부 / 6M 출력) | 6M 외부 화자 수 | 6M 방향 출력 | 독립 Small 외부 화자 수 | Small 논문 |
|---|---:|---:|---:|---:|---:|
| [RSL Dev](speech-onset-dev.json) | 132,784 / 129,580 | 4.62° / 98.05% | 4.54° / 98.34% | 90.30° / 6.82% | 22.12° / 28.03% |
| [RSL Test](speech-onset-test.json) | 12,286 / 10,878 | 14.70° / 77.18% | 10.25° / 83.42% | 89.63° / 8.02% | 27.77° / 45.73% |
| [LOCATA](speech-onset-locata.json) | 512 / 69 | 11.29° / 67.38% | 4.46° / 93.08% | 87.84° / 3.94% | 12.87° / 40.00% |

### 분모 및 입력 계약 최종 확인

RSL Dev manifest에 서로 다른 TAR 경로 25,919개와 서로 다른 원본 WAV SHA-256 25,919개가 있다. 저장된 녹음별 창 수의 합은 208,721개다. 공개 6M이 방향을 출력한 183,210창으로 계산한 녹음별 macro는 4.65° / 97.76%다. 별도의 WebRTC 기준에서는 활성 160,746창 중 154,679창에 방향이 있다. RSL Test의 대응 수는 11,054/13,135창이다. 논문에 적힌 26,199개와 로컬 원본 목록 간 280개 차이의 이유는 미확인이다. [공개 6M Dev 결과](phase-rsl-dev.json) · [녹음 ID·해시·창 수](../protocol-recovery-20261211/rsl-dev-scoring.npz)

| LOCATA 공개 6M, 기본 decoder | 분자 / 분모 | 실측 |
|---|---:|---:|
| 활성 창에 방향 출력 | 74 / 522 | 14.18% |
| 활성 창에서 방향 무출력 | 448 / 522 | 85.82% |
| 수신 에너지 우세 화자 10° 적중, 출력 창 pooled | 54 / 74 | 72.97% |
| 같은 우세 화자 적중, 전체 활성 창 pooled | 54 / 522 | 10.34% |
| 같은 우세 화자 출력 창, 녹음 macro·split 동일 가중 | 74창 | 7.46° / 81.93% |
| 활성 화자 중 한 명 적중, 전체 활성 창 pooled | 64 / 522 | 12.26% |
| 10° 일대일 대응 후 누락된 정답 화자 | 771 / 835 | 92.34% |
| 10° 일대일 대응 후 대응되지 않은 출력 | 10 / 74 | 13.51% |
| 완전 무음에서 방향 출력 | 0 / 171 | 0% |
| 정확히 두 화자가 활성인 창에서 두 방향 모두 일대일 적중 | 0 / 109 | 0% |

우세 화자 지표는 독립 수신 에너지 참조를 사용한다. 화자별 일대일 적중은 각 활성 화자의 방향을 사용했다. 로컬 입력은 benchmark2 원음 채널 1–8, 배열 중심과 회전 행렬로 변환한 좌표, 250 ms 창의 중앙 타임스탬프에 보간한 정답이다. Task 1 공개 16개 및 Task 2 공개 15개를 모두 사용했다. 저자가 고른 Task 2의 14개 명단과 채널 선택은 미확인이다. 전체 771창 중 78창은 기존 채점 규칙에서 전이 또는 좌표 불확실이고, 이 창을 제외한 활성·완전 무음 창에서 위 비율을 계산했다. [기본 decoder 출력](phase-locata.json) · [우세 화자 추정](phase-locata-dominant.json) · [원본 logits·VAD·좌표](../protocol-recovery-20261211/locata-heads.npz)

12월 12일 기존 저자 메일을 확인했다. Ivan은 SoX 혼합 가능성을 언급했으나 명령과 채널 선택을 확인해 주지 못했다. PhaseCoder 요청에는 수신 회신이 없었고, 사용자는 새로 제공할 수 있는 기관 원음 경로나 저자 자산이 없다고 확인했다. 따라서 헤드셋 6개 논문 조건은 수치 통과, 제한 데이터 6개는 접근 차단이다. 공식 6M RSL Test는 수치 통과이며 Dev와 LOCATA는 두 지표의 동시 공차 기준 미달이다.

## 재실행

아래 명령은 `own/baseline`에서 실행한다. `src`는 지정 커밋을 checkout한 NeMo Git 디렉터리 또는 해당 커밋의 공식 소스 아카이브다.

```bash
py=.artifacts/env/nemotron-official-cu13/bin/python
nm=local/by_model/nemotron
out=audit/ivan-20261212
rev=ca3f93a516ff172e32951928aea6f96a977a7600
src=.artifacts/src/Speech-$rev
"$py" "$nm/nemo_revision_deps.py" "$src" "$rev"
LD_LIBRARY_PATH="$PWD/.artifacts/tools/sox/usr/lib/x86_64-linux-gnu" \
  "$py" "$nm/nemo_sox_headsets.py" .artifacts/data/ivan-sox-20261212 \
  --sox "$PWD/.artifacts/tools/sox/usr/bin/sox"
"$py" "$nm/nemo_revision_eval.py" "$src" "$rev" ali-near 30.4 --root audit/ivan-repeat
"$py" "$nm/nemo_revision_report.py" "$out"
```

동일 조건을 반복하려면 위 추론 명령에서 채널을 `ali-near`, `ali-far`, `ihm`, `sdm`, `nsf-mhm`, `nsf-sc`로, 지연을 `30.4`, `1.04`, `0.64`, `0.32`로 바꾼다. main 비교는 `rev`와 `src`를 함께 바꾸고 해당 리비전의 의존성을 설치한다. NOTSOFAR-1 두 조건에서 모델 카드 예제의 배치 구성을 확인하는 대조 실험은 같은 명령에 `--max-batch-dur 36000`을 더하고 별도 출력 경로를 준다. 검산기는 각 RTTM에서 DER를 다시 계산하고 같은 실행의 NeMo 로그를 대조한다. CSV의 previous_DER는 앞선 실험의 참고값으로, 헤드셋 혼합이나 배치가 다를 수 있다. 동일 입력에서의 버전 차이는 main_minus_pinned_pp에 기록한다.

라이선스 원음을 설치한 경우 다음과 같이 원본 명단을 바인딩한다. CALLHOME은 Disc 8의 해당 ID를 보존한 모노 파일을 지정하고 DIHARD는 LDC 배포 루트 또는 audio와 rttm 폴더를 담은 상위 경로를 지정한다. audio.jsonl은 모든 녹음과 참조가 있을 때 생성된다. 일부만 있으면 sample-only.jsonl로 저장한다.

```bash
"$py" "$nm/nemo_author_manifest.py" callhome2 "$out/manifests/callhome_part2_eval.json" /path/to/disc8 /tmp/ivan-callhome
"$py" "$nm/nemo_author_manifest.py" dihard3 "$out/manifests/dihard3_eval.json" /path/to/LDC2022S14 /tmp/ivan-dihard3
"$py" "$nm/nemo_licensed.py" callhome2 /tmp/ivan-callhome/audio.jsonl --checkout /path/to/git-checkout-ca3f93a --latency 30.4 --output /tmp/ivan-run-callhome
```

이 장비에서 RSL Dev 원본 아카이브는 볼륨 UUID `1897C4D00B061E53`에 있다. 앞선 공식 6M 평가에서는 읽기 전용으로 연결했다. 이번 독립 Small 평가와 공개 WAV 보관을 마친 상태에서는 해당 볼륨을 마운트해 두었다. Dev 재실행 시 `udisksctl mount -b /dev/disk/by-uuid/1897C4D00B061E53 -o ro`로 연결할 수 있다. PhaseCoder 실행기는 배포된 v1 체크포인트 및 원음 해시를 확인한다. 발화 시작점 비교는 RSL에서 WebRTC mode 0의 연속 발화, LOCATA에서 원 배열 VAD 합집합의 연속 발화 시작점부터 250 ms씩 자르고 남은 꼬리를 제외한다. 논문의 발화 검출기와 창 시작 규칙은 미확인이다. 전체 활성 화자 수를 주는 채점과 실제 방향을 출력한 창의 채점을 모두 저장한다. 외부 화자 수를 주는 LOCATA 점수는 원형 각거리로 일대일 대응한 프레임 평균을 사용한다. [PhaseCoder 논문 §4.1](https://arxiv.org/html/2601.21124v2#S4.SS1) · [공식 배포본](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa)

```bash
pc=local/by_model/phasecoder
phase=.artifacts/env/phasecoder/bin/python
env JAX_PLATFORMS=cpu "$phase" -IB "$pc/phase_rsl_public.py" --release models/phasecoder/source --audio-dir .artifacts/data/rsl2019-origin --webrtc-path .artifacts/tools/rsl-vad --output /tmp/phase-test.json
env JAX_PLATFORMS=cpu "$phase" -IB "$pc/phase_locata_public.py" --release models/phasecoder/source --data-dir .artifacts/data/locata --output /tmp/phase-locata.json
env JAX_PLATFORMS=cpu "$phase" -IB "$pc/phase_speech_windows.py" /tmp/phase-onset fixed-dev locata test dev --small audit/phase-pipeline-20261211/training/clean/weights-2048.npz
"$phase" -IB "$pc/phase_dominant_reference.py" /tmp/phase-dominant.json
```
