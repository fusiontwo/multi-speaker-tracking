# 6종 Multi-Speaker Baseline 독립 구현 감사

2026-11-23 · 기준 코드 `f1759f6ae` · 대상은 여섯 baseline의 현재 가중치와 실제 실행 경로다.

**논문 전체 재현으로 판정할 모델은 없다.** SpatialNet의 로컬 WER, MCA의 비적응 MC 분기 tcpWER, PATSE의 방향 조건부 추출, PhaseCoder의 배포 모델 forward, ArrayDPS의 배포 sampler와 합성 분리에는 각각 직접 검증한 근거가 있다. Beyond DER는 수식이 맞아도 실제 화자 수를 구분하지 못했다. 서로 다른 supervision·경계·분모를 가진 이 결과를 하나의 회의 성능 순위로 사용하면 안 된다.

## 산출물

| 요청 항목 | 확인 위치 |
|---|---|
| Independent Implementation Audit Report | 본 문서의 모델별 판정과 Q1–Q3 |
| Paper-to-Code Mapping | 논문 절·수식, 함수, 현재 행 번호, 실제 연결 또는 제외 이유를 담은 [105개 매핑](../../results/metrics/final_implementation_audit/paper_to_code.csv) |
| Official Implementation Parity | [공식 모듈·중간값·미분·최종 출력](parity.md) |
| Training / Inference Verification | 아래 여섯 실행 기록, [재실행 명령](replay.md), [학습 미분](../../results/metrics/final_implementation_audit/model_gradients.json) |
| Bug Fix Report | [반례·보존 커밋·수정 전후·결과 영향](bug_fixes.md) |
| Checkpoint Validation | [실파일 SHA-256, 용량, state 개수, 비유한값, provenance](../../results/metrics/final_implementation_audit/checkpoints.json) |
| Final Qualification Matrix | 아래 표와 [기계 판독용 CSV](../../results/metrics/final_implementation_audit/qualification.csv) |
| Remaining Limitations | 각 모델의 미재현 조건과 마지막의 [비교 가능 범위](#비교-가능-범위와-남은-제약) |

논문 PDF 여섯 개를 원 배포 주소에서 다시 받아 로컬 PDF와 바이트 단위로 대조했다. 본문, 수록 appendix와 논문이 지목한 선행 알고리즘을 읽었고, 공식 코드가 있는 경우 숫자를 만드는 함수·설정·학습 또는 추론 스크립트의 Git blob도 확인했다. PATSE에서는 저자 데모와 TIGER, MCA에서는 SC DCF-DS·NSD-MS2S·SI-SSD, Beyond DER에서는 EEND-TA/EDA와 선행 Conformer·chunk shuffling을 구분했다. PATSE·최종 MCA·Beyond DER의 저자 전체 구현과 태스크 가중치는 확인하지 못했다. 별도 비공개 supplement, 보고되지 않은 설정, 과거 PASS 문구는 근거에 포함하지 않았다. [원문 다운로드 대조](../../results/metrics/final_implementation_audit/paper_bytes.json) · [공식 자료·버전·소스 해시](../../results/metrics/final_implementation_audit/sources.json)

## 최종 판정표

PASS는 해당 열의 명시된 대상이 직접 검증됐음을 뜻한다. Architecture는 핵심 공식 모듈과 계산, Checkpoint는 명시한 모델 상태의 무결성과 전량 로드, Performance는 적합한 독립 시험에서 목적 지표를 확인했는지를 본다. PARTIAL에는 검증한 부분과 원 방법 간의 구체적인 차이가 있다. BLOCKED는 필수 자원이 없어 목표에 대한 검증을 마칠 수 없는 경우다. Checkpoint의 PASS에는 출처가 명확한 **로컬** 학습 가중치도 포함한다.

| 모델 | Architecture | Training | Inference | Checkpoint | Performance | Reproducibility | 최종 등급 |
|---|---|---|---|---|---|---|---|
| PATSE | PARTIAL | PARTIAL | PARTIAL | PASS | PARTIAL | PARTIAL | VALID LOCAL REPRODUCTION |
| MCA-DCF-DS 전체 | PARTIAL | PARTIAL | PARTIAL | PARTIAL | PARTIAL | PARTIAL | IMPLEMENTED BUT NOT VALIDATED |
| Beyond DER | PARTIAL | PARTIAL | PARTIAL | PARTIAL | BLOCKED | PARTIAL | BLOCKED BY MISSING RESOURCES |
| PhaseCoder | PASS | PARTIAL | PARTIAL | PASS | PARTIAL | PARTIAL | VALID LOCAL REPRODUCTION |
| ArrayDPS | PASS | PARTIAL | PARTIAL | PASS | PARTIAL | PARTIAL | VALID LOCAL REPRODUCTION |
| SpatialNet | PASS | PARTIAL | PASS | PASS | PASS | PARTIAL | VALID LOCAL REPRODUCTION |

### PATSE

**확인한 기능은 방향을 주면 그 화자의 음성을 추출하는 것이다.** 16 kHz 다채널 입력에서 TIGER-Large 설정의 640/160 STFT, 67 band, feature 128, hidden 256, 8개 FFI를 사용한다. 채널별 공유 인코더 → MCFF의 2층 Conv2D/PReLU 변환·채널 평균·concat·fusion·residual·평균 → 모든 mic pair의 cos/sin IPD와 TPD−IPD의 sin/cos → band별 spatial attention → FiLM scale/shift → TIGER separator → 단일 복소 mask/기준 마이크 iSTFT를 따라갔다. 각 모듈이 실제 gradient를 받았다. MCFF kernel·width, 공간 attention의 시간축·2층·4 head·pair 평균, single-target decoder 세부 사항은 공개된 기술로부터 정한 구현 선택이다. [PATSE 원문](https://arxiv.org/abs/2606.29497) · [저자 데모](https://exp-demos.github.io/PATSE-audio-demo/) · [코드 매핑](../../results/metrics/final_implementation_audit/paper_to_code.csv)

학습 예시는 한 source ID에서 위치·far-field pair phase·동일 gain의 mic 0 잔향 target·RIR tail을 포함한 activity mask를 함께 구성한다. 출력 시간축의 silent energy × 0.005와 active negative SNR을 직접 미분했다. 실제 선택된 모델의 encoder, separator, MCFF, spatial encoder, conditioner, decoder gradient norm은 각각 0.132, 2.423, 0.213, 0.569, 2.318, 8.063이었다. 공개 TIGER-speech(revision f0340340)에서 backbone을 초기화하여 로컬 Adam 5e−4로 학습했고 개발 loss가 고른 2,323 update를 사용했다. 최종 PATSE 저자 checkpoint, 논문 50 h/6 h 조건 및 전체 LibriReplay-DOA·TEIDAN Silero-VAD/Whisper 평가는 확보하지 못했다. [학습·gradient](../../results/metrics/final_implementation_audit/model_gradients.json) · [선정 이력](../../results/metrics/four_model_validation/patse/selected.json)

개발 선택에 쓰지 않은 12개 60초 방에서 같은 혼합음에 목표 방향만 바꿨다. 원 dry speech·noise에서 18개 다인/단독 조건의 mix·target·activity를 샘플 단위로 재렌더해 확인했다. 목표 ID를 고정한 SI-SDR에서 2인 12/12, 평균 **+5.75 dB**, 3인 18/18, **+6.88 dB**였다. 1인 통제 6건은 평균 **−1.34 dB**였다. 한 화자라서 출력 선택이 자명한 경우에도 활동 구간 왜곡이 커질 수 있다. LOCATA 한 실제 녹음의 측정 방향으로 네 타깃을 재추론했다. eSTOI는 세 타깃에서 올랐고 한 타깃은 0.0321→0.0302였다. 이 결과에는 목표 DOA가 필요하다. 긴 입력은 4초 창·2초 이동, 로컬 midpoint 절단을 사용한다. [대상별 교차 SI-SDR와 실제 출력](../../results/metrics/final_implementation_audit/patse.json)

### MCA-DCF-DS

**끝까지 검증된 시스템은 비적응 12.8초·4-stream MC-DCF-DS이다.** raw ch0의 추정 x-vector/spectral-clustering prior와 원음 digest를 연결하고 Kaldi FBANK/i-vector → 공개 NSD-MS2S → 7채널 64/16 ms STFT와 6개 signed IPD → NSD 활동도, 기준 magnitude 정규화 및 IPD를 받는 공개 선행 Conformer → 4 speech + noise mask → WTA, speaker SCM, noise SCM, MVDR → enrollment ID를 유지한 overlap 평균 → 추정 RTTM → 주최 측 Whisper-large-v3로 추적했다. SC에서 이전한 18 blocks, width 512, heads 8, FFN 1024, kernel 33은 공개 선행 설정이다. 편성한 4-stream에는 저자 최종 MC 가중치가 없다. 원문 MC는 3초/3인과 12.8초/4인, 20 epochs·1e−4, 1,000 h 및 추가 약 700 h를 보고한다. 로컬 transfer는 12개 train/12개 validation 창, 최대 240 update, 별도 noise 감독을 사용했다. 실제 3인 학습 창에 빈 네 번째 slot을 넣고 순서를 바꾼 뒤 역전파하자 NSD 495개·MC 619개 parameter tensor와 다섯 출력 head에 비영 gradient가 도달했다. [실제 학습 창](../../results/metrics/final_implementation_audit/mca_joint_gradient.json) [원 논문](https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.pdf) · [공개 선행 코드](https://github.com/rywang99/DCF-DS) · [실제 transfer 설정](../../results/metrics/baseline_qualification/mca_spatial_repair/protocol.json)

MTG_32000의 실제 raw → NSD → 분리 재실행에서 56개 창·22,896,216개 T-F 셀 중 noise 승자는 8,943,548개(39.06%)였다. 모든 창에서 서로 다른 화자 mask·SCM·MVDR weight·분리 스펙트럼을 확인했고, 네 최종 PCM이 각각 과거 출력과 정확히 같았다. 1/2/4인 통제는 주어진 enrollment와 초기 단독발화 조건에서 ID가 각각 1/1, 2/2, 4/4로 맞았고 평균 이득은 12.72/18.40/14.25 dB였다. 독립 MTG_32264는 1,591단어·207구간, 780→577 errors, tcpWER **49.03→36.27%**였다. 추가 네 회의는 5,194단어·669구간, 1,963→1,517 errors, **37.79→29.21%**였다. 모든 raw/enhanced crop을 원 slot·sample 경계에서 PCM16으로 재구성하고 organizer normalization과 5초 collar로 재채점했다. 첫 독립 회의의 처음·끝 양쪽 4개 입력은 실제 ASR 단어와 timestamp까지 다시 얻었다. [마스크·PCM](../../results/metrics/final_implementation_audit/mca/mask_diagnosis.json) · [독립 채점](../../results/metrics/final_implementation_audit/mca_tcpwer.json) · [ASR 재실행](../../results/metrics/final_implementation_audit/mca_asr_replay.json)

SI-SSD의 90초/45초, WPE·cACGMM, noise class 제외, .2 VAD 및 NSD overlap 억제, 같은 offset의 다채널 adaptation 합성, 5 epochs·1e−5·KD α=.005, 채널 확률 평균은 **별도 경로**에 있다. 실제 8초에서 WPE+20회 EM과 post 1회 posterior 합의 오차는 3.33e−16. 실제 저장 prior의 940,544셀을 독립 계산했고 7채널 평균 오차는 0이었다. 별도 LibriCSS 로컬 student의 첫 창 logits는 재생 오차 0, 부모 대비 전체 mean absolute logits 차이 76.10이었다. 즉 그 실험에서 적응은 작동했다. tcpWER가 나온 체크포인트는 이 student를 읽지 않으며, 저자의 독립 RTM·teacher·최종 channel fusion을 포함하지 않는다. 논문 최종 시스템의 tcpWER로 인용할 수 없다. [분기와 가중치 대조](../../results/metrics/final_implementation_audit/component_controls.json) · [teacher/student 경로](../../experiments/mca_local_kd_workflow.py)

### Beyond DER

**‘항상 6명’의 직접 원인은 실제 회의에서 existence head의 일곱 번째 확률이 .5 아래로 떨어지는 것이다.** 로컬 TA에는 8개 화자와 stop을 위한 9개 query가 있다. 23차원 mono log-mel, 25/10 ms → subsampling·summary token과 6×256 Conformer(4 heads, FFN 1024, conv kernel 15) → 3층 TA 또는 별도 LSTM EDA → 프레임 embedding과 attractor 내적 → 존재 first-stop, 활동도 threshold → 회의 전체 ID 순으로 확인했다. 첫 .5 동률에서는 멈추며, 9개가 모두 넘는 경우 논문 counting 정의는 9, 방출 가능한 화자 activity는 최대 8이다. 두 경우 모두 재현했다. 순열 완전탐색, ordered existence BCE, gated posterior, speaker별 active/inactive 가중, empty-slot 항, 최종 hybrid loss 및 양쪽 gradient가 독립 계산과 일치했다. 후보 matching domain, padding·dropout·frontend 세부값은 논문만으로 확정되지 않았다. [원문](https://arxiv.org/abs/2609.27315) · [수식·count·ID](../../results/metrics/final_implementation_audit/beyond.json)

| 실제 K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 로컬 기본 TA | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| 로컬 speaker-hybrid TA α=2 | 5 | 6 | 5 | 4 | 1 | 6 | 1 | 1 |
| 로컬 기본 EDA | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |

K별 원 EEND 선행 시뮬레이터로 구성한 한 장면씩을 입력했고 각 체크포인트에 같은 8개를 제시했다. NOTSOFAR 12개 전체 회의를 원음부터 재추론하자 기본 TA가 모두 6을 냈다. 동결된 129개 전체회의 posterior를 다시 채점하면 129/129가 6, 실제로 6명은 14/129, pooled DER는 **67.83%**였다. 등록된 NOTSOFAR 기본 TA는 dev에서 고른 activity .25/existence .5이며, 논문은 양쪽 .5다. 이 활동 임계값은 count를 결정하는 연산에 들어가지 않는다. 별도 16초 입력에서 LibriCSS/NOTSOFAR/MCoRec/WOLF의 count는 6/6/5/4였다. WOLF는 48→16 kHz 명시적 resampling 후 실행한 무정답 진단이다. [129회의](../../results/metrics/final_implementation_audit/real_rescores.json) · [4코퍼스 원음·학습 분포](../../results/metrics/final_implementation_audit/model_gradients.json)

논문의 최종 제안인 hybrid α=2에도 같은 점검을 적용했다. NOTSOFAR 129회의 동결된 existence 확률을 직접 읽으면 α=1과 α=2는 각각 **129/129가 8명**, EDA는 125회가 5명, 4회가 4명이다. 각 가중치마다 전체 길이 회의 5개를 원음부터 다시 실행했고 20회 모두 count가 일치했다. ‘항상 6명’은 기본 TA를 정확히 지칭한다. 제안 loss를 적용한 로컬 모델에서도 회의별 count 분별은 회복되지 않았다. [모델별 분포와 재실행](../../results/metrics/final_implementation_audit/beyond_profiles.json)

장시간 ID도 별도의 오류 원인이다. 12회의 291개 15초 구간에서 같은 full-context 출력에 회의 전체 ID를 적용하면 confusion 191,225 frame, 구간마다 정답으로 재배정하면 85,012 frame이었다. 이 oracle을 정식 DER에 적용하지 않았다. 현재 count head와 encoder에 비영 gradient가 도달하며 합성 capacity 시험에서는 기본 TA만 모든 성공 조건을 만족했다. EDA는 4인 통제에서 3명을 내기도 했다. 그러나 실제 로컬 학습 128그룹은 K=1이 0개, K=6이 46개였다. 과거 모델의 직렬 BN은 물리 배치와 달랐고 현재 paper profile은 이를 교정했다. 두 요인과 사전학습 부재의 인과 기여량은 동일 조건의 저자 backbone 없이는 식별할 수 없다. 원 80,000 h/800,000 mixtures의 공통 사전학습, 동일 fine-tune 구성, 811회 및 crowded 149회 평가 패널이 없다. 로컬 150 epochs, batch 8 누적, Adam 1e−5, dev 상위 10 평균, α=1→2 warm start로 과거 가중치를 설명할 수 있지만 논문의 개선량을 검증할 수 없다. [배치 반례](../../results/metrics/final_implementation_audit/beyond_batch_fix.json) · [합성 capacity 통제](../../results/metrics/final_implementation_audit/beyond_capacity.json)

### PhaseCoder

**공식 forward는 재현됐고, 물리 위치의 해석은 입력·좌표 계약에 의존한다.** 16 kHz 250 ms → Hann STFT 256/hop 128 → magnitude와 phase를 채널축에 concat → mic별 centroid-relative spherical geometry → CLS를 포함한 5층 Transformer(width/FF 256, 4 heads) → 두 256차원 ReLU 투영 → embedding과 azimuth 38, distance 13, elevation 18 클래스다. 원 체크포인트는 현 Orbax에서 State/dict schema 불일치로 그대로 열리지 않았다. 원 array bytes를 그대로 사용하는 metadata 보정으로 native restore와 모든 leaf·출력이 일치했다. 로컬 trainer의 세 head CE 가중 1/1/0.5와 93개 trainable leaf의 gradient를 독립 비교했다. 원문은 512 batch, AdamW, 2,000 warm-up, clean 670k·distractor 30k, stage 1의 1.5M-step decay horizon을 구분한다. 당시의 1.5M RIR·label generator·정확한 stage별 입력 분포는 복원하지 못했다. [논문 및 Appendix](https://proceedings.mlr.press/v306/dementyev26a.html) · [공식 모델·노트북](https://github.com/google-deepmind/phasecoder) · [gradient](../../results/metrics/final_implementation_audit/phasecoder/cli_and_gradient.json)

원문상 mic별 위치와 공개 코드의 frame/mic 순서 차이는 별도 ablation으로 남겼다. azimuth의 공개 notebook 표시식과 로컬 signed grid(−180°+10°k, bin 37은 no-source)는 같은 logits에 다른 물리 각도를 부여한다. **LOCATA 초기 평가에서 방향 반전·no-source를 관찰한 뒤** 개발 녹음 5개에서 signed convention과 공통 gain(whole-recording peak 0.9)을 검토했다. 새 합성 화자/각도 시험 전에는 고정되어 있었지만 LOCATA eval은 이미 결과를 본 코퍼스다. 실행 중 개별 reference 방향으로 출력을 고르지는 않는다. [개발 시점·선택 이유](../../results/metrics/phasecoder_locata_contract_dev/plan.json) · [평가 노출 명시](../../configs/phasecoder_locata_transfer.json)

새 합성 단일음원 ±10°는 32/32, 측정 좌표 LOCATA task 1은 195/208. RSL 80녹음·12,220 활성 frame의 기존 head 결과를 재채점하면 signed의 원 gain 9,107, 공통 peak 9,461, notebook은 각각 22, 40이었다. LOCATA의 공개 distance 표시 중심에 대한 유한 출력 조건부 MAE 0.912 m(206/208). Elevation의 head 값은 검증했으나 정확한 저자 학습 bin 경계가 없어 물리 고도 MAE는 BLOCKED다. 임의 각도·거리로 채우지 않았다. 이 측정은 localizer 전체 평가 패널이나 LLM 태스크 재현과 다르다. [합성·실제 frame 원시값](../../results/metrics/final_implementation_audit/phasecoder/results.json) · [좌표별 채점](../../results/metrics/final_implementation_audit/phasecoder/physical_tasks.json)

### ArrayDPS

**배포된 anechoic EMA의 고정 1-trial 분리 경로는 공식 CLI와 일치했다.** 8 kHz로 채널을 공통 resample·동일 길이 pad → reference mic 0의 IVA projection 및 warm initialization → EDM prior의 denoised virtual sources → blind FCP 다채널 RIR 추정과 likelihood guidance → 400-step posterior sampling → 원 길이에서 FCP 재추정 → reference-channel source image/virtual stream 출력이다. 6층 waveform U-Net의 encoder 채널 256/512/1024/1024/1024/1024, 후반 attention, bottleneck, 대칭 decoder와 434 EMA를 확인했다. 학습은 65,536 samples, 8 kHz, Adam 1e−4, batch 16, 60k마다 ×0.8, EMA .9999, 840k steps다. 배포 파일의 step은 0-based 839999. 실제 torch 학습·재개 오류를 수정했고 저자와 같은 전체 prior 재학습은 수행하지 않았다. [논문 Algorithm 2·Appendix C–E](https://proceedings.mlr.press/v267/xu25f.html) · [공식 저장소](https://github.com/ArrayDPS/ArrayDPS) · [학습 재검증](../../results/metrics/final_implementation_audit/array_train.json)

논문과 실행 코드의 σmin(1e−6/1e−4), churn(30/5), STFT hop(64/128), reference guidance weight(1.3/0.3)가 다르다. 배포 코드가 읽지 않는 CLI 인자, 원문의 guidance 식/의사코드 간 해석 차이는 그대로 표시했다. 기존 requires_grad 수정은 공식 loader와 같은 parameter graph를 보존했고, 독립적인 4가지 mode 중 freeze 여부가 첫 guidance를 바꿨다. 세 장면·6개 정렬된 mic-0 clean source image에서 분리 순열은 **채점할 때만** 정했다. 평균 SI-SDR은 mixture **−0.13**, IVA **4.04**, posterior **7.42 dB**였고, 512-tap BSS Eval SDR은 **0.06, 6.58, 9.05 dB**였다. 이 숫자는 reconstruction loss가 아닌 개별 source와의 비교다. 화자 수 2가 주어졌고, 공식 benchmark 드라이버가 지원하는 GT-SDR 기반 재시도는 고정 1회로 제거했다. [직접 공식 CLI](../../results/metrics/final_implementation_audit/arraydps/scene0/release_pair.json) · [타깃별 수치·순열](../../results/metrics/final_implementation_audit/arraydps/scores_v3.json)

실회의 두 코퍼스는 정답으로 정한 2인 구간과 화자 수를 사용한 조건부 시험이다. release graph로 저장한 36구간 전사를 독립 순열 편집거리로 모두 재채점했고, 각 코퍼스의 첫 구간은 PCM 생성부터 동일 Whisper까지 재실행했다. LibriCSS 409단어에서 cpWER 250→553 edits(61.12→135.21%), NOTSOFAR 259단어에서 160→235 edits(61.78→90.73%). LibriCSS에서는 삽입이 80→301, NOTSOFAR에서는 대체가 23→93이었다. 원 음성에서 없던 반복 전사 및 짧은 누락을 직접 확인했다. 고정 ASR의 입력 파형이 바뀌었을 때 생긴 손실이며, 실회의 동기화된 clean source image가 없어 음향 왜곡과 ASR의 민감도가 각각 몇 %를 설명하는지는 식별할 수 없다. [실제 PCM·전사·I/D/S](../../results/metrics/final_implementation_audit/real_array.json)

### SpatialNet

**로컬 10,000-update Small의 LibriCSS WER 22.38%는 평가 전사 없이 출력을 고른 결과다.** 동기화된 7채널 → FFT 512/hop 256 → ch0 크기 기준 주파수별 normalization → 실수/허수 14 feature → NBSS Small(8층, 96 hidden, FFN 192, squeeze 8, 4 heads) → 두 복소 stream의 역정규화·iSTFT. 각 block의 두 frequency group conv와 shared full-band, 시간 attention, convolutional FFN, residual과 LN/GN을 공식 함수 그대로 확인했다. 논문 LibriCSS용 주파수/시간 kernel [3,5]와 7채널 task 설정을 썼다. 공개 범용 YAML은 [5,3], 6채널·FFT 256·negative SI-SDR이고, 과제의 저장된 저자 YAML은 없다. 학습은 clean-100+360 LibriSpeech, REVERB noise, gpuRIR, empty stream을 허용하는 PIT negative SA-SDR, Adam .001, batch 2, epoch decay .99, clip 5다. 실제 로컬 1 epoch/20,000 mixtures를 사용했다. 논문의 best epoch 기준 10개 평균, 특정 room simulator 설정, 수렴한 Small/Large 가중치는 재현하지 못했다. [원 논문](https://arxiv.org/abs/2307.16516) · [공식 NBSS](https://github.com/Audio-WestlakeU/NBSS) · [실제 학습 설정](../../results/metrics/spatialnet_full_source_recovery/protocol.json)

테스트는 54개 녹음·9개 parent·4,479개 **release 제공 발화 경계**였다. 모든 발화를 raw PCM에서 다시 분리했다. 4초 창·2초 overlap에서 화자 순서를 맞춘 뒤 두 stream의 제곱합이 큰 쪽을 먼저 선택하고, 별도로 두 출력을 같은 BLSTM/Kaldi(LMWT 15, WIP .5)로 디코딩했다. 40개 batch의 두 파형 SHA·선택·두 전사가 기존과 행별 일치했다. 원본 전사 파일과 96,585 단어를 다시 대조했다. energy 규칙은 **21,613 edits / 96,585 = 22.3772%**, 원음 보존 전사는 **25,550 = 26.4534%**. 정답으로 두 전사 중 편집거리가 작은 것을 고른 진단은 **19,798 = 20.4980%**이며 정식 값에서 제외했다. 제공 경계나 dev 원본 발화 공유도 중요하다. dev와 원 발화 ID가 겹치지 않고 이전 216개 시험 발화도 제외한 3,361개/73,129단어에서는 **22.60%**다. 원음 제어군은 저장 전사를 재채점했으며, 이번에 ASR까지 새로 실행한 것은 10k의 두 출력이다. [전체 재실행](../../results/metrics/final_implementation_audit/spatial_test.json) · [release 파일로 직접 재채점](../../results/metrics/final_implementation_audit/spatial_release_score.json)

## 비교 가능 범위와 남은 제약

| 평가에 사용할 조건 | 사용 가능한 비교 | 필요한 정보와 제약 |
|---|---|---|
| LibriCSS, 제공 발화 경계, 동일 BLSTM/Kaldi | SpatialNet 10k energy WER, 원음 WER | 전사 oracle은 진단 열. 54녹음은 9개 parent에 묶인다. 이 값으로 연속회의 검출 성능을 추론할 수 없다. |
| NOTSOFAR 동일 추정 RTTM, 동일 large-v3·5초 collar | 원음과 로컬 비적응 MC의 paired tcpWER | 독립 RTM·저자 teacher·최종 적응을 갖춘 MCA의 논문 결과와는 다른 조건이다. |
| 알려진 array geometry·목표 방향 또는 clean image | PATSE의 target SI-SDR, PhaseCoder의 물리 각도, ArrayDPS의 source-image SI-SDR | 서로 다른 출력 목적과 조건. PATSE는 DOA, ArrayDPS는 K와 구간, PhaseCoder는 채널별 좌표와 판독식이 필요하다. |
| MCoRec·WOLF | 실제 입력에 대한 제한된 forward 및 가용 label 범위의 진단 | MCoRec 중앙 mono에는 배열 IPD가 없다. WOLF의 이 감사 입력에는 검증 가능한 화자별 정답·좌표·동기화 clean image가 없다. 물리 성능이나 분리 SDR을 만들지 않았다. |
| 원 논문 결과 | 모델별 확인된 공식 부품과 프로토콜 차이만 병기 | Beyond DER의 80kh pretraining, 최종 MCA/RTM, PATSE 저자 가중치와 평가 세트, PhaseCoder 학습 label/gain 및 원 패널, ArrayDPS 전체 SMS-WSJ·Spatialized WSJ0-2Mix, SpatialNet 수렴·평균 가중치가 남아 있다. |

### Q1. 원 논문의 핵심 알고리즘이 실제 코드에 정확하게 구현됐는가?

공식 수치 기준이 있는 PhaseCoder encoder/heads, ArrayDPS release sampler, SpatialNet network의 핵심 계산은 해당 범위에서 확인했다. PATSE와 Beyond DER는 명시적 수식 및 공개 선행 구조까지 확인했다. MCA는 분리와 적응의 부품을 각각 확인했지만 평가 모델의 call graph는 최종 저자 시스템을 포함하지 않는다.

### Q2. 실제 가중치와 추론 경로가 목적에 맞게 동작하는가?

SpatialNet의 음성 인식, PATSE의 2·3인 방향 선택, MCA 로컬 분기의 화자별 분리·인식, PhaseCoder의 조건부 방위각, ArrayDPS의 알려진 참조 신호 분리에는 직접적인 양성 결과가 있다. PATSE 1인, ArrayDPS 실회의 ASR, Beyond DER 실제 count에는 반례가 있다. Beyond DER는 연구용 실패 대조군으로만 사용할 수 있다.

### Q3. 구현 오류와 자원 제약으로 남은 차이는 무엇인가?

프레임화, checkpoint 지정, prior 학습·재개의 구현 문제는 수정하고 반례를 재실행했다. 별도로 원 논문과 공개 코드가 다른 경우(PhaseCoder geometry, ArrayDPS schedule, SpatialNet 범용 YAML), 저자 자료가 없는 경우, 로컬 학습 규모와 선택 규칙이 다른 경우를 구분했다. 특히 Beyond DER가 6명에서 멈추는 계산 위치는 확인했지만 그 가중치가 형성된 원인을 하나로 단정할 근거는 없다. [수정 이력](bug_fixes.md) · [수치 대조](parity.md)
