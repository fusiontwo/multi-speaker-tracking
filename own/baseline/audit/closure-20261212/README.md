| 구성요소 | 공식 구현 | 수치 재현 | 공식 프로토콜 | 최종 Practical PASS | 완료 여부 |
|---|---|---|---|---:|---|
| Nemotron Table 1 | 지정 NeMo·공식 checkpoint | 공개 DER 18/18 | 공개 12조건 확인, headset 6조건 대기, 제한 6조건 미측정 | 12/24 | 미완료 |
| Nemotron 확장 원장 | 동일 | 공개 DER 24/24, 등록 셀 80/140 공차 내 | 공개 16조건 확인, headset 8조건 대기, 제한 8조건 미측정 | 16/32 | 미완료 |
| PhaseCoder 6M | 공식 JAX·공개 checkpoint | 로컬 규칙에서 4조건 중 RSL Test만 모든 등록 지표 충족 | 저자 명단·scorer 미확보 | 0/4 | 미완료 |
| PhaseCoder Small | 공식 구조의 독립 구현, 1,533,253개 파라미터 | 독립 재학습·전이 후보 실측, 공식 가중치 미확보 | 저자 Small 설정·encoder scorer 미확보 | 0/3 | 미완료 |
| PhaseCoder Gemma | 로컬 Gemma·spatial projector | 독립 24셀, 공식 0셀 | 저자 모델·평가 자산 미확보 | 0/24 | 독립 구현 완료, 공식 미완료 |

전체 Practical **69/126**, Strict **35/126**. 이번 작업에서 추가한 공식 PASS는 0건이다. Nemotron의 12·16은 동결된 핵심 DER·입력 계약 판정이다. 공개 88셀 전체를 보면 80셀이 공차 안이고 19/24조건에서 모든 등록 지표가 충족된다. 나머지 52셀은 전체 split 원음 입고를 기다린다. 모수·임계값·점수 반올림·기존 Practical v1.0과 Strict 원장을 유지했다. [동결 원장](../../evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv) · [140셀과 지표별 공차](../completion-20261212/nemotron-card.csv) · [재실행 패키지](commands.md)

### A. 이번 작업에서 실제 해결한 문제

| 문제 | 확인된 원인 | 실제 수정 코드 | 수정 전 | 수정 후 | 독립 검증 |
|---|---|---|---|---|---|
| Nemotron 화자 수 차이의 위치 | 5조건의 저장 가설에서 고유 ID 수가 참조와 다름 | [세션별 RTTM 비교](../../local/by_model/nemotron/nemo_count_sessions.py) | 집계값 8셀 미달 | 660개 조건·회의와 모든 초과·누락 확인 | 고정 NeMo 로그의 mismatch 194건과 ID·ref·hyp 일치 |
| 저자 입력·제한 데이터가 도착했을 때 부분 결과 병합 | 기존 재채점 진입점이 전체 공개 디렉터리 구조를 요구 | [준비 음원 입력](../../local/by_model/nemotron/nemo_revision_eval.py) · [증분 재채점](../../local/by_model/nemotron/nemo_complete_metrics.py) | 대체 입력 경로 제약 | 지정한 조건만 재평가·140셀 병합 | 기존 PCM16 입력 20/20·160/160, 별도 출력에서 140셀·Ali Near 기존값 일치 |
| RSL Test 성능값의 분모 | 출력 11,841창과 WebRTC 활성·출력 교집합 11,054창이 다름 | [기존 저장 원장의 분모 확인](../completion-20261212/rsl-masks.json) | 11.15°를 교집합 점수로 읽을 여지가 있었음 | 전체 출력 macro 11.15°, 교집합 macro 10.26° | 동일 저장 예측, 원음 재추론 0건 |
| LOCATA Task 3 근거 연결 | 이전 문서의 링크에 서로 다른 aggregation이 공존 | [저장 출력·위치 tracker 정렬](../../local/by_model/phasecoder/phase_task3_alignment.py) | 10.98°의 창과 시각 모호 | 동일 439 활성창, 중심값 10.9829165° 복원 | Cartesian/각도 보간과 시작·중심·끝을 대조 |
| Noisy 입력 종류 오류 | 44,385개 예정 혼합창 중 73개에서 간섭 신호 전력 하한 미달 | [실제 표본 replay](../../local/by_model/phasecoder/phase_noisy_draw_check.py) · [같은 조건에서 간섭 crop 재추출](../../local/by_model/phasecoder/phase_reverb_noise.py) | 해당 창이 실제로 clean | 새 noisy 학습의 모든 사용 간섭 신호에서 전력 확인 | [49,152개 원표본·세 head label](noisy-inputs/summary.json) · [새 학습 표본](noisy/) |
| 미사용 방에서 방향 정보가 처음 줄어드는 단계 식별 | 초기반사에서 오류가 발생하고 직접파에서도 미사용 geometry에 취약 | [공통 시간축 acoustic ladder](../../local/by_model/phasecoder/phase_reverb_ladder.py) · [다방위 방 생성](../../local/by_model/phasecoder/phase_multibearing_rooms.py) · [동일 발화·방의 방향쌍 학습](../../local/by_model/phasecoder/phase_multibearing_train.py) | 회전쌍 clean의 독립 방 30/188 | 아래 B·C의 실측 | 별도 발화·방, dEchorate 측정 RIR, 신규 가중치의 실제 녹음 |
| 큰 RIR 저장소와 학습 대기 | 4 worker의 cold 생성 비용과 캐시 hit 비용이 다름 | [필요 채널의 무손실 캐시](../../local/by_model/phasecoder/phase_room_cache.py) · [B512 파이프라인](../../local/by_model/phasecoder/phase_shuffle_train.py) | 전량 사전 저장 시 약 250 GB 요구 | 승인된 임시 캐시와 비동기 생성·bounded feature buffer로 학습 | [동일 30회 update의 파라미터·AdamW·draw 비교](cache-routes.json) |

### B. Small 잔향 일반화 개선

| 모델 | 직접파 /192 | 초기반사 /192 | 전체 RIR /192 | +간섭 /192 | 미사용 방 /188 | 실제 LOCATA MAE / Acc@10 |
|---|---:|---:|---:|---:|---:|---:|
| 공개 6M | 192 | 169 | 165 | 117 | — | 7.46° / 81.93% |
| 기존 무작위 Small | 3 | 2 | 3 | 4 | 13 | — |
| 기존 점진 전이 | 33 | 23 | 26 | 21 | 32 | — |
| 기존 회전쌍 clean | 52 | 40 | 38 | 23 | 30 | 50.59° / 10.56% |
| 기존 noisy | 51 | 48 | 46 | 33 | 33 | — |
| 위상차 추정기 | 174 | 130 | 124 | 98 | — | — |
| 전이 clean 5,120 | 29 | 32 | 29 | 15 | 44 | 38.68° / 9.17% |
| 전이 clean 12,288 | 57 | 34 | 29 | 15 | 35 | 28.95° / 21.00% |
| 전이 noisy 4,096 | 77 | 51 | 42 | 28 | 36 | 29.59° / 19.99% |
| 연구용 clean 20,480 | 56 | 42 | 42 | 28 | 37 | 28.75° / 35.89% |
| 무작위 초기화 2,048 | 9 | 6 | 9 | 9 | 12 | 81.59° / 3.59% |
| 연구용 clean 28,672 | 76 | 55 | 50 | 18 | 37 | 41.82° / 18.90% |
| 연구용 noisy 8,192 | 92 | 49 | 42 | 19 | 43 | 33.29° / 22.63% |
| 연구용 noisy 12,288 | 61 | 46 | 46 | 19 | 36 | 30.67° / 27.43% |
| 무작위 초기화 2,560 | 12 | 12 | 17 | 9 | 4 | 79.75° / 5.67% |

직접파·초기반사·전체 RIR·간섭은 24개 방 × 2개 음원 × 4개 dev-clean 발화, 단계당 192창이다. 표의 정수는 같은 창에서 방위를 강제했을 때 ±10° 적중 수다. 다른 방 188창은 별도 4·6·8채널 native 개발 패널이다. 원래 고정 결과 30/188과 새 학습 프로세스가 읽은 같은 부모 31/188에 한 창 차이가 있어 둘 다 보존했다. 세션 차이의 세부 원인은 미확정이다. 마이크별 도달시각은 이동시키지 않았다. 초기반사는 첫 직접파 도달 후 공통 50 ms, 혼합은 같은 방의 다른 음원 위치에서 ESC-50 fold 5를 +10 dB로 추가했다. [파형 해시·위치·TDOA·레벨·IPD·대역별 coherence](ladder/scenes.jsonl) · [native 출력률·조건부 적중·MAE·entropy·레이어별 probe](ladder/scores.json) · [원시 예측 독립 검산](independent-ladder.json)

회전쌍 모델은 미사용 방의 직접파부터 52/192였고 첫 반사까지 포함하면 40/192로 감소했다. 6M은 같은 입력에서 192→169개, 위상차 추정기는 174→130개다. 서로 다른 방·화자로 검증한 회전쌍 spatial latent의 선형 방위 probe MAE도 26.68→38.00→41.60°였다. 48개 RIR에서 목표 RT60 절대오차가 기존 scalar의 0.0517초에서 보정 후 0.0332초로 줄었지만 공개 6M 적중은 scalar 167, 보정 165였다. 기존 회전쌍 모델은 35→38개였다. 기존 2,304회 동일 scheduler 학습 대조(B→D)에서는 보정 개발 세트 185창에서 9→15개, scalar 개발 세트에서는 8→11개였다. 보정 개발 세트의 방 단위 부트스트랩 95% 구간은 −1.10~+8.15%p다. 물리적 RT60 오차 감소는 확인됐지만 학습 성능의 일관된 개선은 입증되지 않았다. [기존 학습 대조 원자료](../phase-learning-20261211/factorial/paired-effects.json)

dEchorate는 한 실제 방의 3개 표면 구성, 4개 소스, 2개 5채널 선형 배열, 총 24개 SOFA에서 만든 96창이다. 공개 6M의 강제 방위 적중은 29/96, native 출력은 22/96, native 적중은 6/96이었다. 선형 배열에서 거울 방향이 모호한 사례는 거울 등가 방향의 오차도 보관했다. 합성 full과 측정 RIR의 RT60 중앙값은 각각 0.235초와 0.237초였지만 RMS는 0.04524와 0.00174였다. 대역별 coherence 중앙값은 합성 [0.978, 0.825, 0.529, 0.453], 측정 [0.872, 0.593, 0.448, 0.386]이다. 기존 로컬 train의 잔향 RMS 중앙값은 0.0290, RSL Dev/Test는 0.00434/0.00968, LOCATA는 0.00195였다. 알려진 excitation이 없는 실제 녹음에서 마이크 전달함수, 절대 DRR과 독립 noise floor는 식별할 수 없었다. [원 SOFA](https://sofacoustics.org/data/database/dechorate/) · [24개 입력 해시](dechorate-manifest.json) · [측정 데이터 원시 출력](measured/) · [분포와 레이어별 결과](domains.json)

독립 자료로 정한 약 28.3 dB 레벨 차이만 바꾸면 측정 RIR의 공개 6M 출력은 22→96/96, native 적중은 6→33이었다. 새 noisy Small의 출력은 2→59/96이었고 **방위 적중은 두 경우 모두 0**이었다. 같은 합성 full 신호를 낮추면 위상차 추정기의 적중 124/192는 유지됐다. 이 비교에서 입력 레벨은 검출 변화의 원인이지만 Small의 방향 오류까지 설명하지 못한다. 네이티브 공식 평가에는 해당 gain을 적용하지 않았다. [입력·출력별 기록](gain-control/)

층별로 같은 방·배열에서 다른 발화로 위치를 식별하는지, 다른 방에서 발화를 식별하는지, 다른 방·목소리로 반사 단계를 식별하는지 확인했다. 연구용 20,480 clean의 마지막 spatial 표현에서 발화를 바꾼 2지선다 위치 적중은 직접파 182/192, full 157/192, 간섭 123/192다. 이 표현으로 서로 다른 방·음원에서 원래 방/배열을 식별한 full 24지선다 정확도는 58.3%이며, 미사용 방·화자의 배열 간격 MAE는 0.0174 m, 평균값 추정은 0.0193 m였다. 한 방에 한 배열, 한 화자당 한 발화인 설계에서 이들 쌍의 독립 효과까지 식별할 수는 없다. [원시 activation과 출력](final-ladder/) · [발화 교차 판정](independent-final.json)

### C. 실제 학습 진행

| 모델 | 실제 신규 update | Effective batch | Sample exposure | 고유 RIR / 방·geometry | 화자 / 발화 | 실제 GPU 점유시간(h) | 독립 clean 방 /188 · array /64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 무작위 초기화 B512 | 2,560 | 512 | 1,310,720 | 7,162 / 3,584 | 251 / 14,581 | 0.653 | 4 · 3 |
| 전이 clean | 12,288 | 32 | 393,216 | 2,688 / 336 | 251 / 3,072 | 0.039 | 35 · 33 |
| 연구용 distillation clean | 16,384 | 32 | 524,288 | 4,224 / 528 | 251 / 4,096 | 0.078 | 37 · 48 |
| 전이 native noisy | 4,096 | 32 | 131,072 | 2,688 / 336 | 244 / 1,024 | 0.028 | 36 · 40 |
| 연구용 distillation noisy | 12,288 | 32 | 393,216 | 5,760 / 720 | 251 / 3,072 | 0.084 | 36 · 49 |

무작위 초기화 clean은 670,000회 중 2,560회를 수행했고 clean 667,440회와 noisy 30,000회가 남았다. 신규 연구용 clean은 12,288회 전이 부모에서 이어져 로컬 28,672회에 도달했다. 이어지는 연구용 noisy는 AdamW를 새로 초기화했다. Batch 32의 전이·연구 단계는 B512 재학습 진척에서 제외했다.

250 ms sample exposure는 optimizer에 실제 공급한 개수다. paired 방향과 early/full 공유에 따른 중복을 포함한다. 고유 RIR은 방·물리 소스 위치 기준, geometry는 회전 전 기본 배열 기준이다. 방별 파형 해시·발화 ID·crop·dropout·loss·LR은 각 디렉터리의 block/step JSON과 draws NPZ에 있다. 시간은 해당 GPU 학습 세션에서 기록한 경과 시간이며, 초기 모델 로딩과 사전 CPU 생성은 별도다. 최초 회전쌍 부모 21,504회와 분기 전 공통 update는 각 분기의 신규량에서 제외했다. [draw 전수 집계](exposure.json) · [가중치·AdamW 독립 비교](verification.json)

무작위 초기화 모델은 배치 512, micro 32×16, AdamW, warm-up 2,000, cosine horizon 1,500,000과 clean 종료 670,000을 사용했다. 초기 512개 방의 rolling window에서 학습 loss가 7.11(256회)→4.35(1,000회)→3.42(1,372회)로 감소하는 동안 4채널 독립 방의 loss는 7.24→9.25→10.68로 증가했다. 신규 2,048회 이후에는 이전 block 중 48개를 결정적으로 유지해 새 16개와 함께 섞었다. 원래 전체 RIR 목표와 세 head objective를 유지했다. 시간순 population 생성과 국소 섞기, 로컬 ESC-50 및 Small 전용 설정의 미확인은 저자 recipe와의 차이다. [scratch 학습·재개 상태](scratch/) · [논문 encoder 학습 조건](https://arxiv.org/html/2601.21124v2#S3.SS2)

무작위 초기화에서 이전 48개 block을 추가로 섞고 512회를 더 학습했을 때, 독립 방 적중은 12→4/188이었다. 131만 회의 표본 제시에서 사용한 고유 source RIR은 7,162개였다. 이 checkpoint에서 같은 학습을 연장할 실증 근거가 부족해 중단했다. 전이 clean 5,120회의 독립 방 적중은 44/188로 이전 회전쌍의 30/188보다 높았지만 12,288회에는 35/188로 감소했다. 연구용 clean 28,672회는 직접파·초기반사·전체 RIR에서 이전 회전쌍보다 24·15·12창 더 적중했고, 간섭이 있는 창에서는 5개 덜 적중했다. [실제 학습 표본](training-fixture/manifest.json) · [단계별 독립 검산](independent-continued.json)

별도 GPU 프로세스에서 같은 정밀도와 batch로 복원한 독립 방 적중은 무작위 초기화 2,048·2,560회에서 12·4개, 전이 clean 5,120·12,288회에서 44·35개, 연구용 clean 28,672회에서 37개, 전이 noisy 4,096회에서 36개, 연구용 noisy 8,192·12,288회에서 43·36개였다. 여덟 수치 모두 학습 중 개발 평가와 일치했다. CPU 독립 실행의 비교 가능 5개 가중치에서는 각각 GPU 대비 +3, −1, +6, −2, −2창의 차이가 있었다(무작위 2개, 전이 5,120, 연구용 clean 28,672, 연구용 noisy 8,192 순서). CPU/GPU 차이의 세부 원인은 확정하지 않았다. [무작위 초기화 GPU 검증](verified-scratch-gpu/scores.json) · [전이·연구 모델 GPU 검증](verified-transfer-gpu/scores.json) · [CPU 검증](independent-holdout/scores.json)

noisy 원표본은 clean 2,307, 혼합 예정 44,385, distractor-only 2,335, silence 125였다. 실제 혼합에 성공한 44,312창의 SNR은 −5.00~15.00 dB였다. 새 native noisy의 유지 음성 124,508회에서 원발화의 WebRTC mode 0 검출이 25패킷 중 17개 미만인 예가 536회, 전부 비활성인 예가 136회였다. 음성 dropout 및 실제 입출력 전력과 구별해 보관했다. 개발용 384창의 같은 clean 음성에서 기본 clean→noisy의 강제 방향 정확도는 18.23→17.19%, native coverage는 99.74→61.72%였다. distractor-only 오검출은 100→52.60%였다. 검출과 공간 표현이 모두 변했으며 coverage 감소가 더 컸다. [네 유형의 entropy·no-source·검출 및 성능](noisy-pair.json) · [원발화 활동](noisy-dry-activity.json)

### D. 실제 학습 가속

| 병목 | 기존 비용 | 수정 후 비용 | E2E 개선 | 동등성 검증 |
|---|---:|---:|---|---|
| B512 host prefetch, 캐시 준비 상태 | 3,217 / 4,238 samples/s | 3,843 / 5,336 samples/s | 기존 검증 두 건, cold 비용 별도 | 이전 가중치·optimizer hash 일치 |
| cold RIR 생성, 고정된 32개 방 | 2 worker 25.93초 | 4 worker 15.47초 | 생성 구간 1.68배 | 원 RIR 일치 |
| B512 256→286, 한 cold block 전환 | 순차 56.29초 | CPU/GPU 중첩 42.63초 | 프로세스 기준 24.3% 단축 | weights·AdamW·draw·micro loss 동일 |
| 같은 30회 update, cache hit | 순차 56.29초 | 사전 준비 후 19.21초 | 실행 중 65.9% 단축, 사전 준비 비용 별도 | 동일 |
| 디스크 사용 | 기존 계획 약 250 GB | 초기 512방 90.65 MB, 추가 1,024방 171.44 MB | 전량 영구 저장 없이 hybrid 실학습 | 재로딩한 RIR·좌표·소스 데이터 SHA-256 일치 |

CPU 4 worker에서 추가 1,024방의 cold 생성·압축·검산은 1,005.35초였다. 같은 속도를 75만 방에 단순 외삽하면 약 204.5 CPU 작업 경과시간이고, 이전 32방 표본 외삽은 약 101시간이었다. 사전 생성 두 크기 표본의 전체 저장량 외삽은 125.6~132.8 GB다. 현재는 사용자가 선택한 임시 캐시만 사용한다. 세 경로의 혼합 하드웨어 프로세스 실측은 각각 273, 360, 799 samples/s였다. 30회에 한 번의 cold 전환·프로세스 기동·평가가 들어 있다. peak allocator는 세 경우 모두 약 0.40 GB로 15% 상한을 유지했다. GPU 전체 메모리 사용량에는 다른 할당이 포함된다. 다른 장치·batch로의 배속과 최대 가능한 처리율은 아직 미측정이다. [구간별 GPU·host·optimizer 시간](cache-routes.json) · [순수 H2D/forward/backward 기존 계측](../phase-learning-20261211/batch512-components.json) · [실제 학습의 2초 간격 GPU 관측](scratch/gpu-series.csv)

GPU 계산만 외삽할 수 있는 사전 캐시 시나리오에서 clean 670,000회는 30회 update 구간 7.69초 기준 약 47.7시간이다. 기존 B512 noisy 계측 0.161~0.234초/update를 30,000회에 적용하면 1.34~1.95시간이 추가된다. 두 구간을 더한 약 49.1~49.7시간에는 최초 RIR 생성·cold I/O·평가·체크포인트·재개 비용이 빠져 있다. 전체 예상 비용에는 CPU 생성·I/O와 실제 noisy 처리량이 추가로 필요하다.

| 실제 B512 학습 구간 | optimizer update | 250 ms samples/s | 구간 경과(초) | cold 대기(초) | update(초) | AdamW(초) | checkpoint(초) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0→256 | 256 | 300.1 | 436.8 | 396.7 | 33.3 | 1.19 | 0.38 |
| 256→2,048 | 1,792 | 690.2 | 1329.3 | 1121.6 | 187.1 | 5.78 | 1.54 |
| 2,048→2,560 | 512 | 448.8 | 584.0 | 434.4 | 83.6 | 3.04 | 1.48 |

2초 간격 669개 장치 표본의 평균 GPU utilization은 18.1%였다. GPU 사용률 10% 미만 표본은 57.7%였다. 4 worker를 655.8초 관측한 CPU 점유율은 worker당 단일 코어 대비 25.4%였다. 이 구간의 trainer와 worker 물리 디스크 읽기는 426.4 MB였다. 낮은 장치 utilization에는 cold 생성과 다른 프로세스·디스플레이의 영향도 있다. 원시 I/O 및 CPU scheduler 수치와 융합된 STFT·렌더·전송 시간은 별도로 제공한다. [실제 프로세스 카운터](host-profile.json) · [장기 구간 집계](training-cost.json)

| 자원 변경 | 예상 처리량 | 전체 예상 비용 | 필요한 승인 | 검증 근거 |
|---|---|---|---|---|
| 현 RTX 5080·임시 cache | cold 대기 1초 이상 1146 update 구간 468 samples/s | 같은 cold 구간만 반복할 때 clean 약 204 GPU시간. noisy 및 전체 E2E 미실측 | 현재 승인 | 실제 4 worker 및 GPU 학습 |
| 전량 사전 생성 | 준비 후 짧은 전체 프로세스 799 samples/s, 30회 순수 update 구간 약 1,997 samples/s | 사전 CPU 약 101~205시간과 별도 GPU 학습. noisy·저장 I/O를 포함한 전체 비용 미확정 | 영구 cache 용량 승인 필요, 현재 미승인 | 512+1,024방과 3경로 실측 |
| 유료 GPU 추가 | 미측정 | 견적·실측 없이 금액 산출 불가 | 장비·예산 승인 필요 | 현재 cold 대기가 크므로 GPU만 바꾼 효과는 미확정 |

기존 401 GPU시간은 이전 파이프라인 추정이다. 새 경로의 단기 warm throughput이나 특정 cold 경계의 외삽만으로 700,000회 전체가 단축됐다고 판정할 수 없다. 공식 Small checkpoint와 scorer를 받으면 모델 평가에는 남은 from-scratch 계산이 필요하지 않다.

### E. Nemotron 부가 지표

| 미달 condition ID | Metric | 논문·카드값 | 기존값 | 최종값 | 원인 또는 확정된 차이 | 판정 |
|---|---|---:|---:|---:|---|---|
| nemotron-c20512e00ac555e4 | SCA_percent | 90.0 | 95.0 | 95.0 | Ali Near 30.4초, 정답 19/20 대 발표값 환산 18 | 공차 밖 |
| nemotron-c20512e00ac555e4 | speaker_count_MAE | 0.1 | 0.05 | 0.05 | 절대오차 합 1 대 2 | 공차 밖 |
| nemotron-50177f91435ef301 | SCA_percent | 79.37 | 83.75 | 83.75 | MHM 0.64초, 134/160 대 약 127 | 공차 밖 |
| nemotron-50177f91435ef301 | speaker_count_MAE | 0.2062 | 0.1625 | 0.1625 | 절대오차 26 대 약 33 | 공차 밖 |
| nemotron-d1267eb6cffa7388 | SCA_percent | 78.12 | 80.625 | 80.625 | SC 30.4초, 129/160 대 약 125 | 공차 밖 |
| nemotron-d1267eb6cffa7388 | speaker_count_MAE | 0.2188 | 0.19375 | 0.19375 | 절대오차 31 대 약 35 | 공차 밖 |
| nemotron-d0df10fa4fc7e939 | speaker_count_MAE | 0.4062 | 0.39375 | 0.39375 | SC 1.04초, 절대오차 63 대 약 65 | 공차 밖 |
| nemotron-ccbc256f040e31da | speaker_count_MAE | 0.4625 | 0.475 | 0.475 | SC 0.32초, 절대오차 76 대 약 74 | 공차 밖 |

각 녹음의 manifest offset/duration과 겹치는 양의 길이 RTTM 구간의 고유 화자 ID를 센다. 빈 슬롯은 제외되며 짧은 발화도 길이로 걸러내지 않는다. 이 다섯 조건에는 명시적 UEM이 없고 범위 절단으로 사라진 ID가 없었다. 가설·참조의 ID 문자열이 다른 점은 개수에 영향을 주지 않는다. 시간적으로 분리된 예측 ID가 같은 참조와 겹칠 수 있어 각 가설의 길이·최대 대응과 전체 overlap 행렬을 보관했다. 정확도는 개수가 일치한 녹음 수 / 전체 녹음 수, MAE는 녹음별 절대차의 산술평균이다. 고정 scorer를 그대로 썼다. [공식 모델 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization) · [저자 지정 NeMo scorer](https://github.com/NVIDIA-NeMo/NeMo/blob/ca3f93a516ff172e32951928aea6f96a977a7600/nemo/collections/asr/metrics/der.py) · [녹음별 검산](counts.json)

Ali Near는 녹음 한 건이 정확도 5%p이고 1명 오차가 MAE 0.05다. 단 한 건의 오류인 R8009_M8028에서 참조 2명, 예측 3명이고 추가 슬롯은 3.47초였다. NOTSOFAR는 한 건이 0.625%p·MAE 0.00625다. 발표값 자릿수에서 가장 가까운 정수 분자를 역산했으며 녹음별 저자 예측은 아직 미확보다. 고정 공차 SCA ±2%p, MAE ±0.01을 적용했다. 공개 DER 24/24, SCA 21/24, MAE 19/24, 그룹별 DER 16/16이다. 공개 DER 절대차 중앙값 0.030%p, 최대 0.442%p를 유지했다.

### F. PhaseCoder 공식 조건

| 모델·조건 | 논문값 | 최종 실측 | 절대차 | 공식 평가 근거 | 판정 |
|---|---|---|---|---|---|
| 6M RSL Dev · 41534eecf1a97d19 | 4.33° / 95.54% | 4.65° / 97.76% | 0.32° / 2.22%p | 공개 release 25,919개 4마이크, Dev 명단 불명 | 정확도 공차 밖 |
| 6M RSL Test · dc7ab2d6036ceff6 | 11.63° / 82.31% | 11.15° / 82.13% | 0.48° / 0.18%p | 80개 전체, 공식 mask·분모 불명 | 수치 충족, protocol 미확인 |
| 6M LOCATA 1·2 · 5ae45567aeca9d7a | 7.44° / 86.96% | 7.46° / 81.93% | 0.02° / 5.03%p | 8채널, Task 2의 14개 ID·우세 화자·집계 미확인 | 정확도 공차 밖 |
| 6M LOCATA 3 · 43d14d5387a7d3bd | 9.85° | 10.9829° | 1.1329° | 250 ms 중심 및 로컬 mask·aggregation | MAE 공차 0.1329° 초과 |
| Small RSL Dev · 93edd60c57a3e67a | 22.12° / 28.03% | 공식 미측정 | — | 원본 Orbax·Dev 명단 필요 | 미완료 |
| Small RSL Test · 66dee0996bed961e | 27.77° / 45.73% | 공식 미측정 | — | 원본 Orbax·scorer 필요 | 미완료 |
| Small LOCATA · c683d08799e3d716 | 12.87° / 40.00% | 공식 미측정 | — | 원본 Orbax·LOCATA 규칙 필요 | 미완료 |
| Gemma Table 3 | 기존 24셀 원장 | 공식 0/24 | — | 저자 adapter·projector·QA·parser·generation 설정 필요 | 미완료 |

encoder ID에는 공통 접두사 `phasecoder-`가 붙는다. RSL Dev 공개 TAR 26,288개, 발화 격자 25,920개와 4채널 25,919개가 확인돼 있다. 스테레오 예외는 RSL_100_210_F001_30.wav다. 논문의 **train** 26,199와의 279개 차이로 Dev 누락 개수를 판정할 수 없다. RSL Test의 11.15°/82.13%는 저장 CSV에서 **모델이 출력한 창의 recording macro**다. WebRTC 활성과 출력의 교집합으로 같은 방식으로 계산하면 10.26°/83.38%다. 둘의 실제 분모를 구분했다. [기존 mask별 재채점](../completion-20261212/rsl-masks.json) · [논문](https://arxiv.org/html/2601.21124v2#S4.SS1)

| 공개 6M native decoder, 로컬 활동 기준 | 활성 / 출력 / 적중 창 | 출력 조건부 pooled Acc@10 | Speech coverage | 전체 활성 적중률 |
|---|---:|---:|---:|---:|
| RSL Dev | 160,746 / 154,679 / 151,907 | 98.21% | 96.23% | 94.50% |
| RSL Test | 13,135 / 11,054 / 9,250 | 83.68% | 84.16% | 70.42% |
| LOCATA 1·2 | 522 / 74 / 54 | 72.97% | 14.18% | 10.34% |
| LOCATA 3 | 439 / 43 / 34 | 79.07% | 9.80% | 7.74% |

Task 3는 총 743창 중 같은 439개 활성창을 고정해 이동 음원 위치·마이크 pose와 예측을 대조했다. 시작 11.1466°, 중심 10.9829°, 끝 10.9400°, Cartesian 중심 보간 10.9829°로 모두 공차 밖이다. 공식 시각과 mask는 저자 확인 대상이다. 기존의 oracle 또는 강제 방향 MAE, 출력 조건부와 전체 활성 적중률은 서로 다른 질문에 답한다. [tracker/창별 기록](task3.json) · [입고 명단과 저장 출력 결합](../../local/by_model/phasecoder/phase_author_windows.py)

**독립 Small 후보의 실제 녹음 실측.** RSL 값은 로컬 WebRTC 활성창의 강제 방위 recording macro, LOCATA는 known-count equal-split macro다. 오른쪽 3열은 LOCATA native decoder의 실제 판단이다. 공개 시험셋은 관찰된 평가 자료이며 hyperparameter 선택에는 사용하지 않았다.

| 후보 | RSL Dev ° / % | RSL Test ° / % | LOCATA ° / % | native coverage | native 조건부 Acc@10 / 전체 활성 적중률 | 무음 오검출 /171 |
|---|---:|---:|---:|---:|---:|---:|
| [전이 clean 5,120](transfer/real-5120/endpoint.json) | 16.29 / 47.95 | 37.83 / 34.85 | 38.68 / 9.17 | 100.00% | 25.67% / 25.67% | 171 |
| [전이 clean 12,288](transfer/real-12288/endpoint.json) | 18.57 / 42.87 | 42.73 / 25.45 | 28.95 / 21.00 | 100.00% | 32.38% / 32.38% | 171 |
| [전이 noisy 4,096](noisy/real/endpoint.json) | 17.19 / 46.23 | 38.79 / 29.17 | 29.59 / 19.99 | 46.74% | 34.43% / 16.09% | 9 |
| [연구용 clean 20,480](distilled/real/endpoint.json) | 18.46 / 42.53 | 38.60 / 27.45 | 28.75 / 35.89 | 100.00% | 42.53% / 42.53% | 171 |
| [연구용 clean 28,672](distilled/real-28672/endpoint.json) | 13.44 / 56.70 | 39.25 / 26.95 | 41.82 / 18.90 | 100.00% | 30.84% / 30.84% | 171 |
| [연구용 noisy 8,192](distilled-noisy/real/endpoint.json) | 15.84 / 50.23 | 40.14 / 29.01 | 33.29 / 22.63 | 98.47% | 33.85% / 33.33% | 167 |
| [연구용 noisy 12,288](distilled-noisy/real-12288/endpoint.json) | 16.88 / 48.59 | 41.34 / 27.17 | 30.67 / 27.43 | 92.91% | 36.29% / 33.72% | 146 |
| [무작위 초기화 2,048](scratch/real-2048/endpoint.json) | 89.98 / 6.80 | 90.28 / 7.78 | 81.59 / 3.59 | 100.00% | 10.73% / 10.73% | 171 |
| [무작위 초기화 2,560](scratch/real-2560/endpoint.json) | 89.82 / 7.03 | 90.88 / 7.92 | 79.75 / 5.67 | 100.00% | 11.11% / 11.11% | 171 |

동일 합성 개발창에서 연구용 clean→noisy 단계의 clean 강제 방위 정확도는 22.14→20.83%, coverage는 95.31→86.98%였다. distractor-only 오검출은 95.57→82.29%였다. 이 수정은 speech-only 교사와 장면 전체 gain 변화를 함께 적용했다. 각 변경의 단독 인과효과는 식별할 수 없다. [clean·혼합·noise·무음의 paired 평가](distilled-noisy-pair.json) · [별도 프로세스의 독립 패널](independent-holdout/scores.json)

연구용 8,192회에서 같은 dropout을 공유한 결과 음성 부재 예제가 없는 update가 5,447/8,192회였다. 이후 4,096회에서는 32창마다 1~2개씩 부재 예제를 공급해 부재 예제가 없는 update를 0회로 줄였다. 신규 표본의 음성 dropout은 5%로 유지했다(5 update당 8/160). 같은 384창에서 clean coverage 86.98→88.28%, clean 전체 활성 적중 17.97→19.01%, distractor-only 오검출 82.29→83.07%였다. 동일 optimizer에서 새 방과 추가 학습이 함께 진행돼 dropout 분산만의 인과효과는 분리할 수 없다. [후속 개발 측정](spread-noisy-pair.json) · [실제 표본 이력](exposure.json)

모든 신규 후보의 RSL Dev/Test와 LOCATA에서 native 출력 조건부 적중률·coverage·전체 활성 적중률·무음 오검출을 함께 저장했다. [모델·데이터별 수치](exposure.json)

Gemma에서는 기존 Adam 11,000, 내부 G3 8/8 및 로컬 24셀을 보존했다. 기존 synthetic/RSL 방위 MAE 7.45°/33.29°, 거리 MAE 1.17/1.81 m다. Nemotron과 6M은 공식 checkpoint 평가, Small은 from-scratch와 전이 학습, Gemma는 독립 구현 학습의 결과로 각각 기록했다.

### G. 남은 필수 자원 및 외부 의존성

| 미해결 조건 | 필요한 자산 또는 자원 | 사용자 최소 조치 | 확보 후 실행 명령 |
|---|---|---|---|
| Nemotron headset 논문 6·확장 8 | 회의별 입력 트랙·정렬·혼합·resampling·format 또는 준비 mono | Ivan에게 기존 회신에 이어 단일 후속 문의. 선택 사항인 해시는 대조에 사용 | `nemo_revision_eval.py ... --prepared-headsets` |
| Nemotron 부가 지표 8셀 | 해당 녹음의 저자 ref/hyp 개수 또는 RTTM | 같은 문의에 5조건 명시 | `nemo_count_sessions.py`, `nemo_complete_metrics.py` |
| DIHARD III 논문 3·확장 4 | LDC2022S14 Eval 258개 추가 원음·참조 | 기관 계약 확인 후 승인된 읽기 경로 제공 | `run_licensed_split.sh dihard3` |
| CALLHOME 논문 3·확장 4 | LDC2001S97 250개 녹음 | 기관에 기존 250 ID 제공, 실제 배포 위치 확인 | `run_licensed_split.sh callhome2` |
| 6M·Small RSL/LOCATA 평가 | Dev/Test 명단, Tasks 1/2/3 channel·mask·no-source·집계·tracker scorer | PhaseCoder 저자에게 명단과 scorer 링크 요청 | `phase_author_windows.py` 후 저자 scorer |
| Small 3조건·독립 학습 | 공식 Orbax와 Small 전용 optimizer·sampler·clean/noisy 계획 | 같은 후속 문의에 원본 config와 학습 recipe 요청 | `phase_author_small.py`, `phase_small_endpoint.py` |
| Gemma 공식 24셀 | backbone revision, adapter/projector·변경 파라미터, token 배치, 질문·정답·parser, 생성 설정·SFT | 같은 문의에 artifact와 공식 평가 실행 진입점 요청 | 제공된 official scorer 필요. 현재 실행 가능한 것은 로컬 G3 복원 |
| 독립 재학습의 전체 비용 | 임시 RIR cache·RTX 5080 15% 또는 실측된 추가 자원 | 현재 임시 캐시 승인으로 진행. 영구 160 GB 및 유료 GPU 승인 없음 | `phase_shuffle_train.py --mode hybrid` |

[누락 항목만 담은 미발송 문의 초안](requests.md) · [실제 경로와 완전한 명령](commands.md) · [신규 환경 버전](runtime.json) · [추가 결과 및 코드 SHA-256](SHA256SUMS)
