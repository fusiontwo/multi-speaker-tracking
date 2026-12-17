| 구성요소 | 이전 PASS | 신규 PASS | 최종 PASS | 실제 해결한 문제 | 남은 필수 의존성 |
|---|---:|---:|---:|---|---|
| Nemotron Table 1 | 12/24 | 0 | 12/24 | 기존 공개 DER 24/24 수치 충족 | 5조건 화자 수·headset 입력 계약과 제한 데이터 |
| Nemotron 확장 | 16/32 | 0 | 16/32 | 등록 140셀 중 88셀 측정, 그중 80셀 수치 충족 | DIHARD·CALLHOME 52셀 |
| PhaseCoder 공개 6M | 0/4 | 0 | 0/4 | 기존 prediction 보존 | 저자 명단·마스크·분모·scorer |
| PhaseCoder Small | 0/3 | 0 | 0/3 | 같은 from-scratch AdamW로 50,000회 및 실녹음 평가 | native 방향 일반화, Small 전용 학습 설정과 공식 평가 |
| PhaseCoder Gemma | 0/24 | 0 | 0/24 | 기존 독립 Adam 11,000회, G3 8/8 보존 | 저자 adapter·projector·QA·parser |
| 전체 Practical | 69/126 | 0 | 69/126 | CPU 병목·물리적 무음 오류·연구용 간섭 오검출 개선 | 공식 자산 및 native 성능 |
| 전체 Strict | 35/126 | 0 | 35/126 | 동결 원장 보존 | 기존 기준 |

Table 1과 확장 평가는 겹친다. 140셀은 Nemotron 등록 지표의 측정 범위다. 전체 126개 등록 판정은 기존 원장의 분모를 사용한다.

## 실제 Small 학습

| 학습 경로 | 시작 Update | 종료 Update | Effective Batch | 실제 표본 노출 | 고유 source RIR | GPU 학습 세션시간 |
|---|---:|---:|---:|---:|---:|---:|
| 기존 from-scratch clean | 0 | 2,560 | 512 | 1,310,720 | 7,162 | 0.653 h |
| 같은 AdamW 재개 | 2,560 | 10,000 | 512 | 3,809,280 | 20,714 | 0.422 h |
| 같은 AdamW, 교차 배치 clean | 10,000 | 50,000 | 512 | 20,480,000 | 322,963 | 1.452 h |
| 누적 | 0 | 50,000 | 512 | 25,600,000 | 346,764 | 2.526 h |

신규 47,440회의 유효 노출은 24,289,280개다. 표는 최종 AdamW 이력에 반영된 update를 센다. 중단 후 버린 update의 실제 추가 노출은 확인된 것만 90,112개다. 여기에는 35,600회 이후 64회·8회·104회가 포함된다. 자원 대기시간은 별도로 기록했다. 구간별 RIR 수는 구간 내부에서 중복을 제거했다. 누적 RIR은 모든 단계의 실제 impulse SHA-256을 기준으로 중복을 제거했다. 표본·LR·optimizer count는 각 구간의 모든 step receipt에서 확인했다. 50,000회의 LR은 0.0000997722, Adam count는 50,000이다. Global batch는 32창씩 16회 누적한다. 2,000회 warm-up, cosine 종료 LR 1e-5, horizon 1,500,000회를 유지했다. 50,000회는 공개 encoder clean 670,000회의 7.46%다. Small의 구조는 Appendix H의 256차원·2 heads·FF 256·2 blocks와 일치한다. Small 전용 데이터·스케줄은 저자 확인이 필요하다. [논문 §3.2](https://arxiv.org/html/2601.21124v2#S3.SS2) · [Appendix H](https://arxiv.org/html/2601.21124v2#A8) · [모델/AdamW 검산](checkpoint-chain.json) · [실제 draw 전수 집계](exposure-50000.json)

| Checkpoint | Training Loss | Unseen Array /64 | Unseen Room /188 | Full RIR /192 | Distractor /192 | Noise FPR /384 |
|---:|---:|---:|---:|---:|---:|---:|
| 2,560 | 4.281 | 3 | 4 | 17 | 9 | 100.00% |
| 5,000 | 2.361 | 3 | 10 | 6 | 14 | 100.00% |
| 10,000 | 1.597 | 5 | 3 | 13 | 15 | 100.00% |
| 25,000 | 5.519 | 3 | 11 | 7 | 13 | 100.00% |
| 50,000 | 5.847 | 4 | 6 | 18 | 13 | 100.00% |

Array와 Room은 동일 GPU 수치 정밀도에서 방향을 강제 출력한 Acc@10 적중 수다. Full RIR와 Distractor는 별도 실제 파형 192개에서 no-source 출력까지 반영한 native 적중 수다. FPR은 별도 384개 간섭 단독 창에서 계산했다. 모든 milestone 가중치는 저장 후 독립 프로세스로 불러왔다. 전체 손실곡선 PDF는 Times New Roman을 임베딩해 렌더링했다. [곡선 PDF](learning-curve.pdf) · [모든 측정 지점 CSV](learning-curve.csv) · [검증 원자료](held-gpu/native.npz) · [직접파·초기반사·잔향·간섭](ladder-50000/scores.json)

| Update | Held-room validation CE | 방향 posterior entropy (nats) | Speech coverage | Gradient norm | Parameter update norm |
|---:|---:|---:|---:|---:|---:|
| 2,560 | 9.645 | 미기록 | 100.00% | 미기록 | 미기록 |
| 5,000 | 13.633 | 1.6660 | 100.00% | 17.2666 | 0.0303 |
| 10,000 | 15.280 | 1.4611 | 100.00% | 16.7733 | 0.0285 |
| 25,000 | 8.618 | 3.1677 | 100.00% | 19.9100 | 0.0295 |
| 50,000 | 8.071 | 3.5144 | 100.00% | 17.9467 | 0.0292 |

독립 방의 25,000→50,000회 방향 적중 변화는 -5창이다. 방 단위 paired bootstrap 95% 구간은 -6.7∼+1.2%p다. 50,000회 활성 방향 NLL은 3.790, 균등 37-class 예측은 3.611이다. 검출·고도·거리를 포함한 validation CE와 방향 학습의 변화는 각각 기록했다. 누적 RIR·방·음원 수가 증가해도 실녹음 방향 오차는 아래와 같았다. [5,000회 구간별 추이](room-trend.json) · [방향별 예측 분포](milestones.json)

## 실제 녹음과 논문 Small

단위는 MAE ° / Acc@10 %. RSL은 로컬 250 ms known-count macro, LOCATA는 Task 1·2 로컬 dev/eval equal-split macro다. 위치를 출력한 창의 조건부 점수, 전체 활성 창 기준 지표와 quiet 창은 각 endpoint에 별도로 있다. 저자의 최종 manifest와 mask는 확보되지 않았다.

| 모델 | RSL Dev | RSL Test | LOCATA |
|---|---:|---:|---:|
| 논문 Small | 22.12 / 28.03 | 27.77 / 45.73 | 12.87 / 40.00 |
| Native 5,000 | 90.33 / 6.91 | 89.83 / 7.08 | 83.41 / 6.75 |
| Native 10,000 | 90.24 / 7.01 | 90.53 / 7.03 | 85.22 / 2.94 |
| Native 25,000 | 90.12 / 6.94 | 89.49 / 7.66 | 91.46 / 3.68 |
| Native 50,000 | 90.01 / 6.85 | 90.12 / 7.23 | 64.65 / 7.84 |
| 25,000회 + 학습한 시간·주파수 마스크·GCC-PHAT·음성 검출기 | 8.78 / 82.91 | 29.08 / 65.48 | 11.68 / 62.12 |

연구용 25,000회 모델에서 실제 활성 창 방향 적중은 RSL Test 6,717/13,135, LOCATA 279/522였다. 출력 coverage는 각각 9,197/13,135와 373/522, quiet 오검출은 15/16,659와 0/171이었다. LOCATA 두 화자 109창에서 한 화자를 맞힌 창은 56개였다. 이 decoder는 창마다 우세 방향 하나를 출력한다. 디코더 추가 성능은 공식 Small 점수에 반영하지 않았다. [Dev](speech-mask/dev-scratch/scores.json) · [Test·LOCATA](speech-mask/real-scratch/verified-detection.json) · [단일 WAV 실행 예](speech-mask/clip-example.json)

## 실제 수정과 독립 검증

| 문제 | 최초 원인 | 실제 수정 | 수정 전 | 수정 후 | 독립 검증 |
|---|---|---|---|---|---|
| 학습 규모·음원 shortcut | 좁은 RIR 풀, 동일 음원과 공간 조건의 반복 | 발화 crop을 8개의 서로 다른 공간에 교차 배치하고 방당 8개 실제 source 위치 생성 | 2,560회·7,162 RIR | 50,000회·전체 실제 RIR은 위 표 | AdamW 45개 가중치 배열·전체 draw·실녹음 |
| 과거 발화와 창 경계 | dry 250 ms만 쓰면 앞 발화의 잔향 손실 | 기존 전체발화 합성곱에 해당하는 인과 문맥 유지. 물리적으로 지지되지 않는 창은 정확한 무음 feature로 치환 | dry 선절단의 상대 파형 오차 중앙값 31.7%, 잔여 FFT 위상 존재 | 원래 전체발화와 최대 오차 6.11e-16, 해당 무음 위상 잔차 0 | 실제 발화 24개, dropout 이전 잔향 228회 추적 |
| RIR 생성 대기 | 일부 방의 긴 계산시간 때문에 worker 대기 | 호환 C++ ISM, CPU producer와 GPU 겹치기, worker 8개/블록 6개 동시 처리 | 기존 cold 포함 300–690 samples/s | 아래의 실학습 처리량 | PRA 원본의 192 RIR과 일치, 새 병렬 블록 64 RIR byte 일치 |
| Noisy 오검출 | 실제 혼합에서 no-source supervision의 방향 헤드 오검출이 지속 | train 전용 단시간 음향 검출기, 기존 공간 readout, 별도 train 방에서 임계값 고정 | 독립 48개 방에서 328/384 | 낮은 FPR점 16/384, 높은 recall점 103/384 | 실녹음 quiet와 활성 창, 평가 정답을 fit에 사용하지 않음 |
| 호스트 메모리·재개 | 동시 작업 시 11 GiB 하한 도달 | 비활성 캐시를 해시 검증 후 로컬 디스크로 이전, AdamW와 draw 재생 | 35,600회 저장 후 중단 | 50,000회 도달 | 32,768개 replay 표본과 micro-loss 차이 0 |

모집단 150만 source RIR, 400만 렌더링 슬롯 중 실제 노출은 346,764개 RIR, 1,038,574개 슬롯, 52,280개 방이다. 발화 ID만으로 동일 훈련 자료의 최빈 방향을 고르는 적중률은 10,000회의 66.94%에서 50,000회의 17.33%로 낮아졌다. 같은 방에 속하는 방향 분포와 array/channel별 분포도 전수 집계했다. 배치에 별도 source gain이나 마이크별 normalization·독립 정렬을 사용하지 않았다. 512개 실제 RIR/64개 방에서 거리와 단위 source 에너지는 Spearman −0.720, 직접파 마이크 간 시간차 잔차 중앙값은 0.33 sample이었다. 마이크 간 coherence 중앙값은 150–500 Hz 0.973, 3.5–7.8 kHz 0.426이었다. 64개 새 파형에서 공개 6M과 위상차 추정기는 각각 42/64, 41/64의 방향을 맞혔다. T20·DRR·초기/후기 에너지·wall absorption·지름·truncation도 원본에 포함했다. [음원 교차 분포](exposure-50000.json) · [RIR 물리량](rir-spatial.json) · [PRA 및 공개 6M 대조군](crossed-control.json) · [전체 발화 합성곱](full-utterance.json) · [물리적 무음 재생](null-draws-verified.json)

회전 평균은 25,000회 native의 독립 방 9/188에서 11/188, 미사용 배열 6/64에서 4/64였다. 같은 36개 yaw를 평균해도 두 패널이 함께 개선되지 않았다. 시간·주파수 마스크를 쓴 수정 모델에서는 독립 간섭 패널 두 개에서 broadband 대비 각각 128→132 및 125→130/384였다. 첫 패널 clean은 184→183, 두 번째는 217→210이었다. 방향 학습에 사용한 IRM은 3,840개 training 혼합의 245,760개 관측 시간·주파수 bin으로 적합했다. [회전 평균](rotation-average-25000.json) · [마스크 가중치](speech-mask/mask.npz) · [첫 방 집합](speech-mask/scratch-25000.json) · [독립 방 집합](speech-mask/independent-scratch-25000.json)

## 음성 검출과 방향 추정

기존 noisy 학습의 실제 4,096개 표본은 clean 192, mixed 3,698, distractor-only 194, silence 12였다. 세 head의 distractor-only dense gradient norm은 6.19 / 6.41 / 3.22였다. 원래 73개 간섭 누락의 교정은 유지했다. 독립 패널에서는 dry crop과 RIR 적용 후 양 성분의 전력을 확인해 3개를 다시 추출했다. 아래 각 입력 유형은 384창이며 음성 활성 분모는 768창이다. [학습 gradient 분해](noisy-gradients.json) · [실제 성분 검사](short-speech/valid-directions.json)

| 연구용 noisy 12,288 + decoder | Speech recall | Precision | 간섭 FPR | Silence FPR | 전체 활성 Acc@10 |
|---|---:|---:|---:|---:|---:|
| 기존 native | 92.97% | 68.52% | 328/384 | 0/384 | 16.02% |
| 단시간 검출기·GCC, 낮은 FPR점 | 82.94% | 97.55% | 16/384 | 0/384 | 42.71% |
| 같은 가중치, 높은 recall점 | 95.18% | 87.65% | 103/384 | 0/384 | 47.14% |

원래 83.07%가 관측된 패널은 319/384였다. 같은 패널에서 기본 Silero 검출기를 결합하면 11/384, 학습한 저오경보 검출기는 13/384였고 후자의 전체 활성 방향 적중은 40.23%였다. 위 표의 독립 48개 방에서 낮은 FPR점의 clean/mixed 조건부 MAE는 21.45°/38.68°였다. 같은 저오경보점과 전이 가중치로 실제 LOCATA 325/522, RSL Test 7,436/13,135의 활성 창 방향을 맞혔다. quiet 오검출은 각각 0/171과 15/16,659였다. 모든 수치는 별도 연구용 검출기·공간 readout을 포함한다. 원래 Small head의 문제는 남아 있다. [조건별 확률·entropy 및 적중](short-speech/valid-low-fpr.json) · [높은 recall점](short-speech/valid-scores.json) · [실녹음 동일 방향 재채점](short-speech/real/low-fpr.json)

## 시간·저장 비용

이전 clean 외삽 204 GPU시간은 cold 대기가 크던 구간의 값이었다. 아래 GPU시간은 한 장에서 실행한 **학습 세션 경과시간**이다. 계산 전용 kernel 시간은 nested profiler 데이터에서 구분한다. 샘플당 연산비는 Small에 해당한다.

| 구간 | 실측 samples/s | update | cache fill | cold 대기 | checkpoint |
|---|---:|---:|---:|---:|---:|
| 2,560–10,000 | 2,510 | 44.7% | 3.0% | 48.4% | 0.43% |
| 10,000–50,000 | 3,919 | 68.4% | 5.9% | 20.7% | 0.16% |
| 19,216–23,320 | 2,895 | 48.0% | 3.8% | 37.3% | 0.11% |
| 23,320–50,000 | 4,541 | 79.7% | 7.0% | 8.6% | 0.18% |

128회마다 동기 계측한 5,008개 microbatch의 H2D 4.3초, forward/backward 31.9초였다. 전체 crossed 구간 실제 optimizer는 96.1초, 학습 스레드의 host 배치 대기는 19.4초였다. 블록 79개의 동기 계측은 convolution 0.46초, STFT 0.64초, H2D 0.89초, D2H 0.50초였다. 전체 block 계측에서 dry 발화 seek/decode 128.6초였다. CPU/GPU 중첩 작업은 wall 비율에 중복으로 더하지 않았다. 부분 프로세스 추적의 실제 block-device I/O는 읽기 8.16 GB, 쓰기 5.70 GB다. OS cache·tmpfs traffic은 이 카운터의 disk I/O에 포함되지 않는다. [시간·cache hit/miss 원장](training-cost.json) · [원시 프로세스 계측](process-samples.jsonl)

| 자원 선택 | 처리량과 clean 전체 예상 시간 | RIR·저장 및 승인 |
|---|---|---|
| 현재 RTX 5080, GPU 15%, worker 8 | 전체 crossed 구간 3,919 samples/s → 24.3 h. 50,000회 이후 잔여 22.5 h | 현재 승인 내. 관측한 active RIR 임시 캐시는 약 0.5 GB, 48개 학습 feature 블록은 약 1.78 GB였다. 1블록 64개 RIR. 시뮬레이션·동일 seed 재생성과 bounded 임시 캐시 사용 |
| 동일 GPU, allocator 제한 확대 | 메모리만 늘리면 기준 추정 4,541 samples/s. GPU update 시간이 25% 줄어든다는 가정에서 5,670 samples/s, 16.8 h | 실측 peak allocator 415 MB. 증액은 사용자 승인 필요. 동일 draw·세 head·AdamW 비교 후에만 적용 |
| CPU workers·RAM 추가 | 최종 구간의 cold 대기 8.6%만 완전히 제거한다면 최대 4,969 samples/s, 19.2 h | 파이프라인 producer 기록 3,331블록. 블록별 생성 경과 합 2.82 h는 worker 간 중첩을 포함. 신규 하드웨어 승인 필요 |
| 별도 저장장치에 전량 사전 생성 | 동일 GPU에서 cold 제거 상한은 위와 같고 cache fill·I/O는 남음 | 실제 압축 shard 평균 기준 150만 source RIR 약 132 GB. 전체 생성을 시작하기 전 저장 용도 승인 필요. 현 정책은 임시 캐시 |
| 별도 GPU 또는 2장 | GPU update 구간만 2배 빨라진다는 이상적 가정에서 7,547 samples/s, 12.6 h. 2장 사용 시 GPU시간은 해당 경과시간의 2배 | GPU 종류·통신·새 CPU 공급망 미실측. GPU/예산 승인, 동일 global B512·표본 순서·optimizer 누적 확인 필요 |

별도 장치의 속도는 실측이 없다. 계산값은 명시한 조건부 시나리오다. 이전 noisy B32 연구용 훈련의 1,302 samples/s를 그대로 대입하면 B512×30,000 표본에 약 3.3시간이다. 실제 noisy B512 생성·하드웨어·objective의 end-to-end 비용은 미확정이다. 종전 clean/noisy 401시간을 새로운 실측 총비용으로 치환할 수 없다. [기존 noisy 학습 근거](../closure-20261212/exposure.json)

## 공식 의존성과 배포

- **Nemotron.** 공개 DER은 24/24, 등록 140셀 중 측정 88셀·수치 충족 80셀이다. 미달 5조건은 AliMeeting Near 30.4 s, NOTSOFAR MHM 0.64 s, SC 30.4/1.04/0.32 s다. Ivan의 회의별 ref/pred 수, count 범위·UEM·짧은 슬롯·post-processing 설정과 headset track ID·정확한 mono 명령·resampling·normalization·PCM 또는 prepared hash가 필요하다. R8009_M8028의 reference 2명, prediction 3명, 추가 3.47초를 그대로 보존했다. 사용자 지시로 문의 발송 보류. [기존 문의](../closure-20261212/requests.md)
- **기관 데이터.** 승인된 원음 경로나 기관 수신처가 없다. LDC2022S14 DIHARD Eval 추가 원음 258개와 reference/UEM을 읽을 수 있는 `DIHARD_ROOT`, LDC2001S97 CALLHOME Part 2 원음 250개의 `CALLHOME_ROOT`, 비공개 결과의 `PRIVATE_RESULTS`가 필요하다. 네 latency의 미측정 52셀을 위한 기존 요청문과 명단이 있다. 구매와 발송은 진행하지 않았다. [요청문](../closure-20261212/requests.md) · [DIHARD ID](../ivan-20261212/manifests/dihard3_eval.json) · [CALLHOME ID](../ivan-20261212/manifests/callhome_part2_eval.json) · [실행 명령](../closure-20261212/commands.md)
- **공개 6M.** RSL Dev 4.65°/97.76%에서 Acc@10이 공차를 0.22%p 초과한다. RSL Test 11.15°/82.13%는 수치 충족, 공식 분모 미확인이다. LOCATA 1·2는 7.46°/81.93%, Task 3 중심시각은 10.9829°로 MAE 공차를 약 0.13° 초과한다. 공식 RSL Dev·LOCATA Task 1–3 명단, Task 2의 14개 ID, 250 ms speech-active mask·VAD·no-source·dominant/overlap·timestamp·aggregation·scorer가 필요하다. 기존 prediction으로 재채점할 수 있다. [기존 공식 평가 상태](../closure-20261212/README.md)
- **Small.** 공개 JAX encoder 구조의 독립 from-scratch, 이전 전이/증류, 이번 수정 연구용 decoder의 결과를 별도로 보존했다. 저자 released Small 추론과 paper-faithful 재학습의 확정에는 Small Orbax와 Small 전용 optimizer·sampler·clean/noisy 설정 및 공식 scorer가 필요하다. 저자 문의는 12월 10일 스레드 회신 대기 상태다.
- **Gemma.** 공식 24셀에는 정확한 backbone revision, LoRA·spatial projector, token 배치, generation 설정, T1–T4 질문·reference·parser가 필요하다. 독립 Gemma의 기존 synthetic/RSL 방위 MAE는 7.45°/33.29°, 거리 MAE는 1.17/1.81 m였다. Adam 11,000·G3 8/8과 로컬 24셀은 [기존 패키지](../closure-20261212/README.md)에 있다.

코드·환경·분할 가중치·AdamW 상태·원시 예측과 명령은 아래에 있다. 학습 원음은 각 데이터셋의 원래 취득 조건을 사용한다. 두 동결 manifest의 263개 및 603개 파일과 신규 manifest를 SHA-256으로 검증했다. 누적 50,000회 상태는 final weights와 모든 45개 파라미터 배열이 일치한다. 주 figure는 단일 열 폭, Times New Roman 임베딩, 벡터 PDF를 사용해 최종 렌더의 눈금·범례·축과 잘림을 확인했다. [복원·훈련·평가 명령](commands.md) · [가중치 패키지](package/) · [환경](environment.json) · [신규 해시](SHA256SUMS)


공유 GPU의 실제 board 계측은 44,288~50,000회에서 평균 196.2 W, 32.8 Wh였다. 다른 프로세스를 포함한 장치 값이다. CPU producer와 worker 그룹의 관측 CPU 사용량은 5.02 core-hours, 압축 RIR당 0.085 core-seconds였다. 같은 비용으로 모집단 전체를 1회 생성하면 약 35.3 core-hours가 필요하다. [전력·CPU 원시 계측](hardware-cost.json)

사용자 승인에 따라 14.04 GB의 미완료 Git pack을 보조 드라이브에 보관했다. 복사본 SHA-256을 검증한 뒤 루트의 임시 원본과 별도의 불완전한 임시 객체 19개(3.39 GB)를 정리했다. Git 연결성 검사가 전후에 통과했고 `git count-objects`의 잔여 garbage는 0개였다. 작업 중단 시 재구성 가능한 캐시의 디렉터리 경로는 유지했다. [해시 및 보관 위치](storage-recovery.json) · [캐시 경로·내용 검증](host-cache-handoff.json)

GPU/CPU 검증 weights-10000의 192개 창 중 장치별 생성 입력에서 방향 argmax가 다른 창은 124, 동일 파형에서 124, 동일 feature에서 0개였다. 동일 feature의 활성 방향 적중은 CPU 15/188, GPU 15/188이었다. [장치 교차검증](backend-comparison.json)
GPU/CPU 검증 weights-50000의 192개 창 중 장치별 생성 입력에서 방향 argmax가 다른 창은 150, 동일 파형에서 150, 동일 feature에서 0개였다. 동일 feature의 활성 방향 적중은 CPU 12/188, GPU 12/188이었다. [장치 교차검증](backend-comparison.json)