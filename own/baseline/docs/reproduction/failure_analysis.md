# 재현 편차의 원인과 증거

수치는 % 단위의 코퍼스 누적 점수이다. 관측한 차이와 원인 후보를 구분했다. 시험 점수에 가장 가까운 조건을 골라 대표값으로 삼는 절차는 사용하지 않았다.

| 범주 | 확인한 사실 | 아직 확보할 증거 |
|---|---|---|
| Model Architecture | PATSE의 TIGER에 다채널 특징, 이론 위상차, FiLM, 단일 타깃 디코더를 로컬 구현했다. MCA의 NSD와 MC 분리기는 4개 출력이며, 독립 RTM과 최종 시스템이 결여됐다. Beyond DER의 6층 Conformer, TA/EDA, existence head는 직접 구현했다. | 저자 최종 구조·상태 사전과 전 층 동일성. [PATSE](../specs/patse.md) · [MCA](../specs/mca_dcf_ds.md) · [Beyond DER](../specs/beyond_der.md) |
| Missing Training or Adaptation | SpatialNet Small은 20,000혼합 한 epoch, 10,000업데이트다. 최적 개발 epoch 기반 10개 평균에 쓸 후속 epoch가 없다. PATSE는 50 h/6 h 모의 대화가 원 조건이다. MCA의 1,000 h+700 h, SI-SSD, teacher KD와 5 epoch 녹음별 적응은 서로 다른 단계다. 로컬 teacher는 72개 학습 회의, 3 epoch, 2,472회로 학습됐다. Beyond DER의 150 epoch 로컬 미세조정은 80,000 h 초기화를 대체하지 못한다. | 원 생성 명단, 원 RTM·teacher, 수렴 지점과 최종 체크포인트. 동일 로컬 teacher로 실행했던 적응 효과는 별도 실험이다. [학습 로그와 일정](../training_time_audit_ko.md) · [MCA 분기 검증](../../results/metrics/final_implementation_audit/component_controls.json) |
| Checkpoint Mismatch | DiCoW large greedy와 turbo joint는 체크포인트·디코더·마스크·지표가 다르다. Dixtral ASR과 QA의 가중치를 각각 입수했다. DiariZen mono v1/v2와 multichannel의 초기화·훈련 데이터가 다르다. SPATEX는 배포 epoch 85이다. | DiariZen 다채널 최종 학습물과 실험 설정. 공개 검색에서 결과가 없다는 사실만으로 비공개 저장소의 존재까지 판정할 수 없다. [파일별 해시](checkpoint_files.json) · [발행처 조회](public_access.json) |
| Dataset / Annotation Mismatch | LS-EEND의 AMI Headset-Mix 16개에 같은 출력을 두고 정답만 교체하면 DER 21.9240→25.8643이다. 정확한 저자 Kaldi label 디렉터리는 공개 설정에서 로컬 경로다. SPATEX 재생성 시험셋과 원 WAV 사이의 동일성도 입증되지 않았다. PhaseCoder의 기존 LOCATA eval은 보정 이전 이미 열람한 자료다. | 저자 참조·UEM, 시뮬레이터 소스 순서 및 원 평가 샘플. LOCATA 신규 검증은 사전 고정한 task 3 eval 다섯 녹음에서 수행했다. [LS-EEND](../../baselines/ls_eend/README.md) · [신규 고정 조건](phasecoder_holdout.json) |
| Preprocessing | Community-1은 AMI Array1-01, DiariZen v1/v2는 각 저자 정답, LS-EEND는 별도 원 Headset-Mix 8 kHz, MOSS는 8ch 평균 입력이다. MOSS의 같은 공식 split에서 ch0 조건은 cpCER 14.26%였다. 공간 다이어리의 DER은 4ch, GSS 인식은 7ch이다. | MOSS 원 논문 작성 시 체크포인트·로더와 평가 당시 파서 버전. [입력 대조](../rebuild/aishell_channel_comparison.json) · [원 WAV 16개](../../results/reproduction/track_a/ami_original.json) |
| Inference Configuration | NeMo 30.4 s에서 batch 1과 2의 RTTM이 두 AMI 녹음 모두 달라졌다. 같은 진짜 batch 2에서 입력순서를 뒤집어도 일치했다. LS-EEND는 0.5/median off, AMI 최대 4슬롯이다. ArrayDPS는 화자 수를 외부로 받으며 EMA·IVA·FCP·400단계가 필요하다. | 공개 NeMo 표의 정확한 batching/커널. ArrayDPS 실회의 화자 수·분리 실패와 상호 교차한 출력의 원인별 기여율은 분리 추정되지 않았다. [NeMo 해시](../../results/reproduction/track_a/nemo_order.json) · [ArrayDPS](../specs/arraydps.md) |
| Metric / Scoring | 같은 DiariZen v1 출력에서 pyannote 총 collar 0.25 s와 dscore 반폭 0.25 s는 다른 평가다. DiCoW는 EMMA와 5 s tcpWER, MOSS는 화자 순열 cpCER와 시간순 CER다. DOVER의 입력 3개와 정답은 버전 간에 바이트까지 동일하다. 논문 당시 81fd7b2의 결합에서 20.5030%, 후속 0166e2d의 결합에서 19.8647%다. | MOSS의 원 점수와의 잔차, Spatio-spectral 7.535/9.934% 잔차를 특정 scorer로 귀속할 증거. [마스크 채점](../rebuild/ami_diarizen_v1_author.json) · [DOVER-Lap 원문](https://arxiv.org/abs/2011.01997) |
| Randomness / Numerical Differences | EDA가 CPU RNG 한 개를 여러 녹음에서 소진해 같은 회의 결과가 순서에 의존했다. 안정적인 녹음 ID로 만든 generator로 고친 뒤 동일 32 s 녹음의 구간 460개와 존재확률이 모두 일치했다. NeMo의 배치 차이는 관측됐고 원인을 특정 연산자까지 좁히지 못했다. | GPU 종류 간 동일성, 공개 저자 런타임/장치. [실행 전후](../../results/reproduction/track_a/eda_order.json) |
| Compute / Access Constraints | SMS-WSJ는 별도 제공 WSJ0/1이 필요하다. NSF-QA 7,861문항은 공개돼 있으나 이번 환경에 공식 Gemini 2.5 Flash 판정 자격이 없다. 원 MCA 공개 시뮬레이션 999개 TAR 목록만 해도 수 TB다. PhaseCoder의 bin 중심/고도 규약과 PATSE 최종 가중치 공개를 확인하지 못했다. | 원 라이선스·가중치·정답·연산을 구분해 충족해야 한다. [SMS-WSJ 배포](https://github.com/fgnt/sms_wsj) · [공식 QA 평가](https://arxiv.org/html/2606.18134v1) · [원 자산 조사](../sources/original_assets_20261122/index.json) |

## 화자 수와 손실

Beyond DER는 회의 전체 존재확률에서 처음 0.5 이하인 슬롯에서 멈춘다. 기준 TA는 NOTSOFAR 129개에서 전부 6명, α=1/2 로컬 하이브리드는 전부 8명을 냈다. 7번 슬롯의 경계와 잘못된 초기화 분포가 직접 관찰된 현상이다. 원 사전학습의 부재가 가장 큰 훈련 차이다. 손실 함수 자체의 효과에 대한 인과 실험에는 동일 사전학습에서 분기한 비교군이 필요하다. [모델 제어실험](../../results/metrics/final_implementation_audit/beyond_capacity.json) · [학습·손실 대응](../specs/beyond_der.md)

원 사전학습은 화자 수 1~8별 10만 녹음, 약 80,000 h, 220 s crop, 250만 회 × 배치 256이다. 16 kHz mono PCM16 혼합파형만 보관하면 9.216 TB이며, 원천·중간물 및 체크포인트 저장은 별도다. 온라인 합성 시 디스크와 생성 연산 사이의 교환이 가능하다. 기존 검증용 자료는 8개·1.292 h다. [모의 데이터 인벤토리](../../results/metrics/beyond_der_simulation_audit/complete.json) · [실제 GPU 훈련](../../results/reproduction/track_a/beyond_pilot/completion.json)

같은 장비에서 2개씩 방문하는 4·40-update 완료시간은 각각 5.47초와 9.05초였다. 고정 실행 비용을 차감하면 72회 예제에 3.58초이다. 동일 처리량으로 2,500,000 × 256 예제를 처리한다고 가정하면 8,840 GPU시간이다. 이는 8개 장면의 로컬 측정으로 만든 규모 추정이며, 실제 클러스터 측정치는 없다. [동일 조건과 계산](../../results/reproduction/track_a/beyond_compute.json)

PATSE의 로컬 rooms_77 가중치를 고정한 채, 기존 2화자 개발 방의 등록된 4초 창 22개에서 같은 혼합·같은 목표 파형을 사용했다. 각 목표의 정답 방향을 주면 SI-SDRi +7.18 dB, 등록 없이 지배적인 음향 방향 하나만 선택하면 −5.45 dB였다. 같은 방의 창들은 독립 회의가 아니다. 로컬 추출기에 잘못된 대상 방향을 공급했을 때의 관측이다. [쌍별 출력](../../results/reproduction/track_a/patse_directions.json)

등록된 SPATEX epoch 85의 CLI는 `max_n_mics=8`의 슬롯 검사를 실행한다. 논문의 9–10 마이크 외삽에는 해당 슬롯 수를 처리하는 별도 구성과 물리 시험 신호가 필요하다. 8 kHz·2–8ch의 공개 입력 계약은 원 배열에 맞는 SI-SNRi 및 공간 지표로 분리했다. [공식 입력 검사](https://github.com/Wenanzhi/SPATEX/blob/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05/pact/inference.py)

## 원음 입력계와 출력 선택의 영향

DOVER-Lap의 논문 시점 fusion은 원 입력 RTTM으로 재현됐다. 별도로 두 입력계가 공유한 저자 Kaldi 전처리, 원 Mix-Headset 16개와 oracle SAD 2,699구간에서 x-vector 35,236개를 추출했다. 원 2020 overlap detector 가중치·AMI train PLDA·AMI force-aligned RPN 가중치가 남아 있다. 저자의 후속 SDM용 pyannote 2.0 detector와 CALLHOME용 RPN 모델은 각각 다른 마이크/학습 조건이다. [원음 단계 증거](../../results/reproduction/track_a/dover_xvector.json) · [RPNSD 공개 훈련](https://github.com/HuangZiliAndy/RPNSD)

SpatialNet의 동일 10,000-update 모델에서 테스트 54회의 4,479 발화를 원 BLSTM/Kaldi로 채점했다. 에너지 기준 stream 선택 시 overlap 0L/0S/10/20/30/40의 WER는 9.65/9.98/15.12/22.44/30.34/37.77%였다. LibriCSS 원 프로토콜 §3.3.2가 규정한 발화별 최저 WER는 8.55/9.24/14.11/20.30/27.56/34.93%였다. Kaldi align-text로 각 스트림을 4,479발화씩 독립 정렬해 모든 조건의 두 선택 방식 오류 수를 검산했다. 에너지 선택은 로컬 진단 조건이다. [원 프로토콜](https://arxiv.org/pdf/2001.11482) · [발화별 오류 수](../../results/audit_16/confirm_20261125/spatialnet_table_vii/per_utterance.tsv) 정답 기반 출력 선택으로도 높은 중첩의 격차가 남았다. 원 학습 스케줄은 460h source를 읽어 10,010 update까지 optimizer 재개를 검증했다. 10개 epoch checkpoint 평균을 확보하려면 1 epoch = 10,000 update인 현재 조건에서 최소 약 90,000회 추가 update가 필요하다. update당 3.19초를 적용하면 약 80 GPU시간이며 수렴을 보장하는 시간은 아니다. [6조건 집계](../../results/reproduction/track_a/spatialnet_conditions.json) · [실제 재개](../../results/reproduction/track_a/spatialnet_continuation.json)

PATSE의 재구성 학습 계획은 train 3,000개 방/50 h와 dev 360개 방/6 h다. 보존된 71개 훈련 방의 렌더링·업데이트 벽시계 평균은 161.0초였고, 같은 속도로 첫 1회 순회의 나머지 train만 처리하는 데 약 131 GPU 장비 시간이 든다. 평가에 사용한 77개 방 분기는 별도의 6개 방 연속 학습이다. 이 시간 외에 dev와 추가 epoch·수렴 검증, 저자 최종 초기화와 학습 명세 확인이 필요하다. [실측과 산식](../../results/reproduction/track_a/patse_training_budget.json)

DiariZen 다채널 논문의 ChAtt는 mono BASE 모델로 초기화한 후 별도의 공간 attention을 학습한다. 공개 BASE 초기화 381개 state 항목은 고정된 저자 코드에 그대로 들어갔고, 네 fusion layer의 40개 항목이 초기화 파일에 없었다. 원 NOTSOFAR 훈련 회의 MTG_30830의 물리 7채널을 저자 dataset으로 8채널까지 패딩하여 원 PIT powerset loss와 두 AdamW를 두 번 업데이트했다. 녹음과 seed를 고정한 두 프로세스에서 loss 0.012244, 0.045998이 일치했다. 4×399×8×8 attention과 399×11 powerset 출력을 확인했다. 공개 설정은 네 프로세스, 배치 12, 최대 100 epoch, 두 학습률 2e−5/0.001, 검증 loss 주위 5개 가중치의 평균을 요구한다. AMI·AISHELL-4·AliMeeting·NSF·CHiME의 원 다채널 훈련 명단과 최종 ChAtt 가중치는 확보되지 않았다. AMI 14.8%는 논문의 all-channel weighted fusion, VBx, collar 0 조건이다. [유성 프레임 145·388개가 포함된 두 훈련창](../../results/reproduction/track_a/diarizen_mc_speech_2.json) · [ICASSP 2026 다채널 논문](https://arxiv.org/abs/2510.14551)

동일한 MCA 로컬 4-stream separator에 녹음별 추정 활동으로 5 epoch 적응한 NSD 출력을 연결했다. MTG_32000에서 mc_plaza_0의 raw/enhanced 오류는 671/553, mc_rockfall_0은 691/592였다. 각 장치의 분모는 같은 1,431단어다. mc_plaza_0의 기존 비적응 조건은 553/372오류로, 적응이 해당 장치의 최종 인식 결과를 악화시켰다. 활동 출력이 바뀌면서 ASR 구간도 바뀌므로 각 조건 안에서만 같은 crop의 원음/분리음을 짝지었다. [체크포인트·적응·채점 이력](../../results/reproduction/track_a/mca_adapted.json)


Dixtral_QA의 원 80회의에 두 SDM 장치씩 대응시켜 758개 화자별 요약을 생성했다. 동일 예측과 3,790개 공식 참조를 사용하고 단어의 어간 처리만 바꾸면 max-reference ROUGE-L이 38.38에서 40.74로 변했다. 논문은 41.4를 보고한다. 공개 demo의 greedy 생성과 논문의 정확한 decoder 및 tokenizer 설정이 같은지는 확인되지 않았다. 이 실험은 정답 화자 활동을 사용한다. QA의 content·emotion·gender 응답 판정에는 별도의 공식 judge가 필요하다. [예측별 SHA 및 전체 채점](../../results/reproduction/track_a/dixtral_summaries_score.json) · [원 논문 Table 4](https://arxiv.org/html/2606.18134v1)

MCA의 동일 회의·장치에서 네 분리 WAV의 float32 샘플과 649개 활동 구간이 모두 일치했지만 파일 SHA가 달랐다. libsndfile이 float WAV의 PEAK 청크에 실행 시각을 넣었다. float32 WAV writer를 교체하고 원음부터 두 번 더 추론했다. 두 결과에서 네 WAV가 바이트 단위로 일치했고 이전 채점에 쓰인 파형과 샘플 단위로 일치했다. [네 실행의 디코딩 값과 컨테이너 해시](../../results/reproduction/track_a/mca_refactor_repeat.json)

LibriCSS에서는 4,414개 분리 구간 중 두 구간에서 공개 ASR의 pause splitter가 실패했다. 12초보다 긴 신호 중 진폭이 0.001을 넘는 샘플은 각각 853개와 540개여서 에너지 계산에 필요한 1,024개 샘플 창이 없었다. 참조를 열기 전에 오디오만으로 두 건을 식별했고, 같은 원 recognizer에 그 구간 전체를 입력했다. 해당 구간을 포함한 60개 결과에는 이 처리 차이를 명시한다. [전 구간 검사](../../results/reproduction/track_a/gss_splitter_input_audit.json)

Spatio-spectral의 네 채널을 고정한 60개에서 공간 분할, 임베딩 클러스터링, cACGMM 정제 후 누적 DER은 각각 16.082%, 10.236%, 7.535%였다. 저자 Table 2의 세 값은 15.80%, 9.89%, 7.17%다. 약 0.28%p의 차이는 공간 분할 출력에서 이미 나타났고, 그 차이가 임베딩과 정제를 거치며 0.35, 0.37%p가 되었다. 저자가 설명한 대역 제한 재생 스피커는 두 실험에 공통이며 이 잔차 전체의 원인으로 확정할 수 없다. [단계별 채점](../../results/reproduction/track_a/rescore_spatial_paper.json) · [원문 Table 2와 주파수 관찰](https://arxiv.org/html/2506.16228v1)

두 도메인 Beyond DER 학습의 다음 epoch가 시작되지 않은 원인은 기존 체크포인트에 기록된 라벨 생성 파일과 최신 작업 사본의 해시 차이였다. 원래 Git 소스 다섯 개를 해당 프로세스에서 복원했다. 서로 다른 VoxConverse 학습·개발 원음에서 4초씩 사용해 CPU에서 2업데이트 연속 학습과 1업데이트 후 재개를 비교했다. 모델 가중치·버퍼 274개, Adam 파라미터 상태 250개, 난수 상태 및 개발 예측에서 계산한 오류항이 전부 같았다. 이 검사는 재개 경로의 정확성을 확인하며 전체 학습의 성능은 이후의 원음 평가로 판정한다. [원 학습 파일별 해시](../../results/audit_16/confirm_20261125/beyond_joint_two_original_sources.log) · [두 경로의 실제 비교](../../results/audit_16/confirm_20261125/beyond_exact_restart.json)
