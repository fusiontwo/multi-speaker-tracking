# 다중화자 Baseline 재현 평가

2026-11-23 · 동결 가중치 · 로컬 재현과 전이 평가

여섯 모델의 실행 경로를 확인했다. SpatialNet과 MCA의 로컬 MC 분기에서는 기존 음성과 동일한 디코더로 측정한 회의 인식 개선을 재현했다. PATSE와 ArrayDPS에서는 알려진 방향 또는 화자 수를 주었을 때 합성 참조에 대한 추출·분리 효과를 확인했다. PhaseCoder는 공식 가중치의 forward를 재현했고, 개발 결과로 정한 판독식의 물리적 방위각 정확도를 측정했다. Beyond DER는 수식·기울기 검증을 통과했지만 현재 체크포인트로는 논문 성능을 재현할 수 없다. 어느 행도 저자 논문 전체의 재현 완료로 판정하지 않았다.

최종 구현 판정과 정정 범위는 [독립 구현 감사](../../docs/final_audit/report.md)에 정리했다.

## 감사 기준과 변경

기준 커밋은 `41b77abb9`, 보존 커밋은 `9d803d44c`다. 두 트리와 활성 코드의 역방향 참조를 확인한 후 SCOPE 패키지·테스트, 실행 스크립트, 엔드포인트 설정에 해당하는 23개 추적 파일만 활성 트리에서 제거했다. 호스트의 사용자 서비스·크론과 실행 프로세스에서도 SCOPE 작업을 확인했다. 분석 시점에 비활성화할 SCOPE 서비스는 없었다. 실패 예측과 실험 로그는 [보존 결과](../scope)에 남아 있다. 공통 어댑터를 원본에서 다시 실행해 기존 세션·문제 목록과 파일 해시가 일치하는지 검사했다. [데이터 목록](dataset_inventory.json) · [원본·공식 저장소 식별자](sources.json)

재실행 과정에서 다음을 고쳤다.

| 항목 | 최소 재현과 수정 | 영향 재검증 |
|---|---|---|
| MCA SC 초기화 | 출력 위치가 저장소 밖의 임시 디렉터리이면 클러스터링 후 메타데이터를 쓸 때 `relative_to(ROOT)`에서 예외가 났다. 상대경로를 일반적으로 계산하도록 수정했다. | 같은 NOTSOFAR 구간에서 재실행했고, 원래 대표 회의의 4개 파형을 종전 PCM과 대조했다. |
| PATSE 감사기 | 임시 방 파일 목록을 glob으로 읽으면 빈 캐시도 빈 평가 집합으로 기록할 수 있었다. 등록된 방과 2화자 방의 단일 화자 대조군 파일을 명시적으로 요구하도록 고쳤다. | 빈 캐시의 종전 실행은 합성 타깃 0개로 보고서를 썼고 수정 후에는 예외와 함께 출력 생성을 중단했다. 완전한 입력에서는 등록된 12개 방과 6개 대조군, 36개 타깃을 재생했다. |
| MCA 입력 선택 | 7채널 추론 진입점이 NOTSOFAR 이름을 하드코딩했다. 실제 7채널 LibriCSS 어댑터를 선택할 수 있게 했다. 기본값과 모델 연산은 기존과 같다. | LibriCSS의 등록된 18개 회의 구간에 전체 회의 추정 enrollment → 동일 MC → 공통 ASR을 적용했다. |

CPU 테스트 234개 통과, 환경 의존 테스트 1개 skip. CUDA 회귀 테스트 14개 및 전용 JAX 환경의 테스트 1개 통과. 테스트 수와 별도로 공식 입력·중간값·최종 파형·실제 예측을 대조했다. [실행 로그](validation) · [23개 파일과 의존성 검사](cleanup.json)

## 모델별 6개 판정 축

| 모델 | Architecture fidelity | Implementation correctness | Checkpoint validity | End-to-end inference | Quantitative performance | Reproducibility |
|---|---|---|---|---|---|---|
| PATSE | 공식 TIGER와 논문 기반 MCFF·공간 조건기·단일 타깃 디코더 | 방향 부호, FiLM, active/silent 미분, TIGER gradient 검증 | 부분 학습 로컬 가중치 | 정확한 방향과 배열 좌표 필요 | 아래 고정 방향·각도 실험 | 방·음원·시드·가중치 기록. 저자 PATSE 가중치·디코더 세부 부재 |
| MCA-DCF-DS | SC/NSD → 18-block MC Conformer → speech/noise mask → MVDR. 전체 적응 시스템 부분 재현 | 특징·18개 블록·입력/투영 gradient·4개 파형 확인 | 공개 SC 전신에서 전이한 로컬 MC | 회의에서 추정된 enrollment와 RTTM, 4개 지역 슬롯 → 전역 ID | NOTSOFAR 원래 RTTM 조건 및 두 코퍼스의 공통 구간 | 모델·NSD·SC 초기값 해시, 선택 epoch, 채점 경계 보존. 저자 RTM/teacher/student 미확보 |
| Beyond DER | 원문·선행 논문에서 TA 및 EDA 구성, 주 평가는 TA | PIT·existence first-stop·gated/hybrid·기울기·배치 BN 검사 | 로컬 가중치, 저자 공통 초기값 부재 | 전 회의 activity·count·ID 추론 | NOTSOFAR 기본 TA DER 67.83%, 129/129에서 6명. 제안 hybrid α=2는 129/129에서 8명 | 원시 posterior와 임계값 동결. 저자 성능 미재현 |
| PhaseCoder | 공식 JAX 인코더와 세 위치 head·embedding | 공식 복원 경로의 95개 leaf와 네 출력 일치, gradient 확인 | 공개 원본 OCDBT | 좌표가 식별된 배열에서 추출·decoding | 실제 방위각 및 별도 화자 식별 probe | 모델·좌표 순서·gain·bin convention별 기록. 고도 정답 bin표에 불확실성 |
| ArrayDPS | 공식 prior·IVA·blind FCP·조건부 sampler | release CLI와 guidance·파형 직접 대조 | 공식 EMA | 8 kHz, 알려진 K, 400단계 전체 | 합성 분리 개선, 실제 구간 cpWER 악화 | 코드와 논문 설정 차이 고정. 전체 원 논문 코퍼스/5회 시행 미재현 |
| SpatialNet | 공식 NBSS Small의 교차대역·협대역 블록 및 STFT | 8개 블록, 입력 미분, 손실, 파형 검증 | 원 소스 코퍼스를 이용한 로컬 10k 체크포인트 | 발화 경계에서 energy 선택, 연속 추론은 별도 stitch | LibriCSS 4,479개 발화 WER 22.38% | 4,479개 × 두 출력 파형·ASR을 원음부터 재생하고 release 원문으로 재채점. 저자 가중치 부재 |

각 함수의 현재 파일·줄, 원문 절, 계산, 실행 여부, 검사 자료를 90행으로 대조했다. 원문 PDF·텍스트 해시와 공식 Git HEAD를 확인하고, 표의 각 심볼은 현재 소스의 AST에서 해석했다. 전체 시스템에 들어가지 않는 MCA 함수는 별도 단계로 표시했다. [수식–코드 대응표](equation_code.csv) · [가중치와 설정](weights.csv)

### PATSE

입력은 동기화된 16 kHz 4채널 음성과 타깃의 단위 방향, 미터 단위 배열 좌표다. 대역별 음향 특징을 MCFF가 채널 평균으로 융합한다. 모든 마이크 쌍에 대해 관측 IPD와 이론 위상차로 공간 특징을 만든 뒤 공간 인코더가 생성한 scale/shift를 오디오 특징에 적용한다. 공유 TIGER separator와 단일 타깃 디코더가 마이크 0의 타깃 파형을 복원한다. 실제 TIGER 입력 [1,67,128,32]에서 forward, 입력과 파라미터 미분의 최대 절대차가 모두 0이었다. Eq. 7 위상 오차 1.8×10⁻¹⁵, 활동 인지 손실의 독립 파형 미분 오차 1.2×10⁻¹⁶ 미만이었다. 원 논문은 반지름 0.032 m, 50 h/6 h 훈련·검증, LR 5×10⁻⁴, 4 s/2 s 창을 사용한다. 로컬 2,323-update 가중치는 저자 최종값을 대체하지 못한다. MCFF 내부 폭·커널과 단일 출력 디코더는 명시된 로컬 구현 선택이다. 실제 활동 마스크·방향·동일 게인의 mic-0 이미지를 함께 검사했다. 2/3화자 방에서 30/30 타깃이 요청한 화자와 가장 높은 SI-SDR를 보였고, 평균 개선은 +5.75/+6.88 dB였다. 단일 화자 6개 대조군은 평균 −1.34 dB였다. [원 논문](https://arxiv.org/abs/2606.29497) · [방별 결과](patse_directions.csv) · [TIGER 미분](validation/tiger_gradient.json) · [조건별 조립 상세](../../docs/specs/patse.md)

### MCA-DCF-DS

16 kHz, FFT 1024/hop 256. 추정 SC enrollment로 40-bin fbank·i-vector·prior를 NSD-MS2S에 넣고, 고정 ID에 중첩 창의 posterior를 누적한다. 각 12.8초 창에서 활동 4개, 정규화된 기준 채널 크기 1개, 부호 있는 IPD 6개를 513주파수에 걸쳐 결합한다. Conformer(폭 512, 18층, 8 heads, FF 1024, kernel 33)가 4개 speech 및 noise mask를 내고, WTA mask → SCM → 저자 전신 MVDR → ID별 합성을 수행한다. 대표 회의 56개 창, 22,896,216 TF 셀의 단계별 출력을 검사했다. 잡음이 이긴 셀은 8,943,548개였다. 보존된 4파형과의 차이 0, 입력 STFT/활동/투영 파라미터 미분 차이는 모두 9×10⁻⁹ 미만이었다. 고정 ID가 있는 1/2/4화자 대조에서 SI-SDR 개선 +12.72/+18.40/+14.25 dB. 로컬 transfer는 20 epochs·240 updates·LR 10⁻⁴, dev 선택 epoch 16. 논문 RTM 적응은 별도로 700 h 시뮬레이션, teacher/student 및 5 epochs·10⁻⁵을 사용한다. SI-SSD/cACGMM, prior 정리, 데이터 합성·KD·확률 평균 코드는 독립 모듈이다. 평가한 체크포인트의 학습 계보·최종 forward에서 저자 적응과 채널 융합은 구현 완료로 인정할 수 없다. [원 논문](https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.pdf) · [공식 전신](https://github.com/rywang99/DCF-DS) · [마스크 검산](validation/mca/mask_diagnosis.json) · [독립 미분](validation/mca_gradient.json)

원래 추정 RTTM에 같은 organizer Whisper Large-v3를 적용한 4개 회의에서는 5,194단어 중 1,963→1,517편집, tcpWER 37.79→29.21%였다. 삽입 854→703, 삭제 602→549, 치환 507→265, 기존 중복 판정쌍 588→147이었다. 아래의 참조로 자른 공통 구간 전사는 입력 경계·ASR·채점법이 다르다. [회의별 원시 재채점](validation/real_rescores.json)

### Beyond DER

[B,T,23] log-Mel → strides 2·5 → summary vector와 6개 Conformer → T 프레임으로 복원한다. 256차원, 4-head, FF1024, kernel 15. TA는 summary로 조건화한 query 9개와 3개 decoder layer, EDA는 셔플된 프레임과 LSTM을 사용한다. 프레임과 정규화된 attractor의 내적으로 activity logits를 구한다. existence가 처음 0.5 이하가 되는 위치에서 중단하고, 동률·모든 슬롯 양성도 확인했다. PIT의 BCE 비용·ordered existence와 α=2, β=1 gated loss의 수치 차이 2.22×10⁻¹⁶, 두 gradient 차이 4.2×10⁻¹⁷ 이하였다. 원문 fine-tuning은 Adam 10⁻⁵, batch 8, 150 epochs, dev 상위 10개 평균이다. 로컬 학습은 원저자 공통 사전학습 약 80k h와 과거 배치 BN 통계를 복구하지 못했다. 존재 임계값은 0.5, NOTSOFAR dev가 선택한 activity 임계값은 0.25. 129개 회의 중 실제 6명은 14개였다. 12개 회의의 291개 15초 창에서 동일 posterior를 유지하고 GT 매핑만 바꾸면 혼동률이 36.35→16.16%로 감소했다. 창을 다시 추론한 별도 oracle은 15.06%였다. [원 논문](https://arxiv.org/abs/2609.27315) · [실제 추론·단위 수식](validation/beyond.json) · [물리 batch 대조](validation/beyond_batch_fix.json)

### PhaseCoder

16 kHz [B,4000,M]에서 FFT 256/hop128로 [B,33,129,2M] magnitude/phase를 만든다. 프레임 인코딩과 순서 있는 마이크 기하를 넣고 5개 Transformer를 거쳐 azimuth 38, distance 13, elevation 18, embedding 256을 낸다. 마지막 no-source bin은 별도로 센다. 95개 텐서와 네 출력이 공식 loader와 정확히 같았다. Orbax에는 스키마 메타데이터만 보완했다. 동일 JIT 모드에서 특징 입력 및 좌표 gradient 차이 0. 공식 배열 token 반복과 frame-major 시험 구현은 198개 중 164개 geometry index가 다르며, 주 결과는 공식 순서를 따른다. 원래 670k+30k steps, batch 512, 가중 분류 목적의 학습은 재실행하지 않았다. [공식 저장소](https://github.com/google-deepmind/phasecoder) · [모델과 학습 원문](https://proceedings.mlr.press/v306/dementyev26a.html) · [복원](validation/phasecoder/native_restore.json) · [미분](validation/phase_gradient.json)

LOCATA의 종전 eval 결과에서 방향 반전과 no-source를 관찰한 후 dev에서 signed 판독과 공통 gain을 정했다. 그 뒤 고정한 규칙의 단일 음원 방위각 ±10° 성공은 새 합성 32/32, 이전에 노출된 측정 좌표 195/208이었다. [좌표 선택 이력](../../configs/phasecoder_locata_transfer.json) 외부 RSL의 80개 녹음·12,220개 활성 프레임에서 원래 입력 gain은 9,107개, 전 채널 공통 peak 정규화는 9,461개 성공했다. 같은 raw logits에 notebook 표시 각도를 적용하면 22개다. LOCATA 거리의 공개 표시 중심 기준 조건부 MAE는 0.912 m(206/208 방출)였다. 고도 head의 수치 일치와 방향 반응은 검사했지만 학습 label의 정확한 bin 경계가 없어 공식 고도 MAE는 미확정이다. 지정 네 코퍼스의 특징 probe에는 물리 위치 정답이 없다. [원시 head와 좌표](validation/phasecoder/results.json) · [gain·거리 판독](validation/phasecoder/physical_tasks.json)

### ArrayDPS

8 kHz 다채널 혼합을 padding하고 공식 EMA prior, warm IVA, blind FCP, 조건부 guidance와 400단계 posterior sampling을 실행한다. 샘플링 후 padding을 제거하고 기준 마이크의 source image를 복원한다. 입력 K는 제공되며 출력 순열은 정답과 최적 일대일 대응으로 채점했다. 공식 드라이버와 같은 입력에서 11개 중간 score digest 및 기준 이미지가 일치했다. 논문 Appendix와 release는 σmin(10⁻⁶/10⁻⁴), churn(30/5), hop(64/128), reference weight(1.3/0.3)에서 다르다. 아래 값은 release 설정이며 예전 parameter graph 결과는 제외했다. 합성 3장면·6타깃의 SI-SDR 평균은 −0.13→7.42 dB, 512-tap filtered SDR는 0.06→9.05 dB였다. 같은 두 출력이라도 실제 회의 단어 삽입이 늘 수 있다. 데이터셋 전체 논문 점수나 최상의 5-trial 결과를 의미하지 않는다. [공식 저장소](https://github.com/ArrayDPS/ArrayDPS) · [원 논문](https://proceedings.mlr.press/v267/xu25f.html) · [공식 CLI 직접 대조](validation/arraydps/scene0/release_cli.json) · [타깃별 계산](array_sdr.csv)

### SpatialNet

동기화된 [B,7,L]을 FFT 512/hop 256으로 변환해 기준 mic의 크기로 정규화하고 RI를 [B,F,T,14]로 배열한다. Small 8층, hidden 96, FF192, squeeze8, 4 heads. frequency conv → shared full-band → frequency conv → per-frequency temporal attention → conv FFN 순서로 residual을 적용하고, 복소 출력 2개를 역정규화·iSTFT한다. 감독 학습은 simulation의 두 화자 이미지와 PIT negative source-aggregated SDR을 사용했다. 동일 가중치에서 공식 블록 출력·입력 미분 차이는 0이었다. 로컬 1 epoch·20,000 mixtures·10,000 updates를 동결했다. 16 kHz 7채널 LibriCSS task 설정과 공식 저장소의 8 kHz 기본값을 구분한다. 시험 시 제공된 경계 안에서 파형 에너지로 출력을 선택한다. [공식 구현](https://github.com/Audio-WestlakeU/NBSS) · [원 논문](https://doi.org/10.1109/TASLP.2024.3357036) · [공식 블록과 미분](validation/spatial_parity.json)

동일한 원래 BLSTM/Kaldi ASR에서 54개 테스트 녹음, 9개 독립 parent, 4,479개 발화·96,585단어. 원음 25,550편집(26.45%, 95% CI 24.41–29.24), energy 21,613편집(22.38%, 20.63–24.55), 참조 전사를 본 출력 oracle 19,798편집(20.50%, 18.85–22.64). 최종 감사에서 4,479개 모두 원음부터 분리·디코딩한 결과 두 파형 SHA·energy 선택·두 전사가 발화별로 일치했다. 원음 제어군의 전사는 보존 결과를 재채점했다. [전체 재실행·원문 검산](../metrics/final_implementation_audit/spatial_release_score.json) [발화별 원문·전사·출력 선택](libricss_asr.csv.gz) · [불확실성](observation_checks.json)

## 지정 코퍼스와 평가 가능 범위

| 코퍼스 | 로컬 구조·분할 | 라벨과 제한 |
|---|---|---|
| LibriCSS | dev 6/test 54 mini-session, 16 kHz 7채널, 8명, 6개 조건/parent | 5,023개 시간·화자·전사. Clean stem의 화자 ID 확인, raw와 1초 길이 차이 및 가변 지연. mic-0 clean image/정렬 미확정. 채널별 XYZ·타깃 DOA 미확정 |
| MCoRec | 56 train/25 dev/67 test, 16 kHz 단일 중앙 마이크 | train/dev의 VTT와 공통 UEM, 화자별 활동·텍스트. Test는 참가자 명단만 있음. 주석의 긴 중첩 때문에 VTT 간 겹침을 실제 동시 음성으로 단정하기 어려움 |
| NOTSOFAR | 72/36/129회의, 16 kHz. 온전한 원거리 기기 2,107개 중 765개가 7채널, 나머지는 mono | 각 devices.json의 기기·채널 순서와 동일 길이 확인. 명목 4.25 cm 반경 배열. word timing과 화자 ID 있음. 실회의 target DOA·aligned clean image 부재. 가까운 착용 마이크는 clean reference로 사용하지 않음 |
| WOLF | 미분할 14게임, 48 kHz. 282개 mono 중 중앙 동기 8채널 뷰 14개 구성 | 원래 게임 길이로 8.77 h. 주문된 mic 좌표, 로컬 화자 시간·전사·DOA·clean 정답 부재. pair descriptor만 측정 |

시간별 화자 수는 참조/가설/평가 구간의 경계를 합친 이벤트 시계에서 동일 화자의 중복 활동을 합쳐 계산했다. LibriCSS test UEM 32,727.23 s 중 3,159.00 s가 두 명 이상이다. NOTSOFAR test는 48,011.72 s 중 13,500.55 s, MCoRec dev VTT는 9,081.69 s 중 8,472.18 s이다. 화자별 시간·recall과 전체 동시 화자 수 시계열을 공개한다. [분할·장치 목록](dataset_inventory.json) · [화자별 시간](speakers.csv) · [시간별 동시성](concurrency.csv.gz) · [원자료 제약](../../docs/datasets.md)

| 모델 | LibriCSS | MCoRec | NOTSOFAR | WOLF |
|---|---|---|---|---|
| PATSE | N/A 타깃 DOA | N/A mono·DOA | 실회의 N/A 타깃 DOA | N/A geometry·DOA |
| MCA MC | 등록된 18개 구간, 전체회의 enrollment | N/A mono | 4개 전체 회의 tcpWER 및 등록된 18개 구간 | N/A 목표/전사 |
| Beyond DER | test DER 91.34%, 54녹음, native activity 0.5 | dev DER 70.44%, test roster 일치 12/67·MAE 1.31명 | test DER 67.83%, 129회의, dev 동결 0.25 | N/A 화자 시간 |
| PhaseCoder | N/A 채널–좌표 대응 | N/A mono | 12,778개 test 발화 화자 probe, 물리 DOA N/A | N/A 채널–좌표 대응 |
| ArrayDPS | 18개 등록 구간 cpWER | N/A mono | 18개 등록 구간 cpWER, 별도 공식 simulator source images | N/A 화자 수·채점 참조 |
| SpatialNet | 전체 발화 WER 및 등록된 18개 2화자 구간 | N/A mono | 18개 구간 cpWER, 별도 simulator source images | N/A 채점 참조 |

각 test는 이번에 이미 분석된 자료다. 기존 dev 규칙·체크포인트를 그대로 적용했다. 새로운 실제 독립 코퍼스 점수는 없다. 추가 PATSE 실험은 미리 고정한 새 방 기하에 대한 시험이며 기존 음원 풀을 재사용했다. [각도 실험 등록](bearing_plan.json)

## 동일 구간 인식과 발화별 정합

LibriCSS와 NOTSOFAR에서 기존에 등록된 두 화자 구간 각 18개를 전부 사용했다. GT는 구간 구성·채점 및 ArrayDPS의 K=2에 사용된다. 입력이 7채널인 경우에도 ArrayDPS release 전이 조건은 등록된 실제 채널 subset을 따른다. 원음과 모든 출력에 8 kHz 대역, 동일 Whisper-large-v3-turbo, CPU int8, beam 5, 언어 en, VAD off, 이전 텍스트 조건 off를 적용했다. 원음 36개 전사는 새 추론과 기존 전사가 모두 일치했다. 한 구간당 한 번 cpWER 최적 슬롯 배정을 하고 같은 화자의 단어를 원래 발화 ID에 되돌렸다. 일부 구간은 발화 일부만 포함한다. 남는 출력의 삽입도 cpWER 분자에 포함했다. 단어 편집 수와 참조 단어 수가 각 원래 채점과 일치하는지 검산했다. [입력·예측 로그](matched) · [발화별 로그](matched_turns.csv.gz) · [남는 슬롯의 삽입](unassigned_insertions.csv) · [전체 회의 기준 MCA ID](mca_fixed_identity.csv)

| 코퍼스 | 행동 | 참조 단어 | cpWER (95% cluster CI) | 신규 exact / 기존 exact 손상 |
|---|---|---:|---:|---:|
| libricss | Mic 0 | 409 | 61.12% (48.5–72.1) | 0 / 0 |
| libricss | Mic 1 | 409 | 60.15% (47.2–72.1) | 1 / 0 |
| libricss | ArrayDPS | 409 | 135.21% (87.6–209.6) | 1 / 3 |
| libricss | SpatialNet | 409 | 71.64% (57.6–83.3) | 6 / 0 |
| libricss | MCA MC | 409 | 118.58% (51.2–231.8) | 15 / 0 |
| notsofar | Mic 0 | 259 | 61.78% (50.2–73.9) | 0 / 0 |
| notsofar | Mic 1 | 259 | 57.14% (44.7–70.6) | 4 / 1 |
| notsofar | ArrayDPS | 259 | 90.73% (83.6–96.7) | 2 / 6 |
| notsofar | SpatialNet | 259 | 81.08% (71.1–90.8) | 2 / 1 |
| notsofar | MCA MC | 259 | 54.05% (36.8–72.3) | 10 / 1 |

LibriCSS의 MC는 참조 발화 단위로 15개를 맞혔으나 458개 삽입 중 378개는 참조에 대응하지 않는 추가 슬롯에서 나왔다. 남는 슬롯의 삽입이 없어야 한다는 조건을 더하면 15→3개, NOTSOFAR는 10→5개다. 같은 회의 ID의 시간 coverage까지 확인하면 각각 3개와 4개다. [추가 슬롯 민감도](stricter_recovery.csv) · [중복·편집 내역](word_diagnostics.csv)

구간별 중앙 추가 처리시간은 LibriCSS에서 mic1 2.75 s, SpatialNet 5.91 s(RTF 0.98), ArrayDPS 88.17 s(RTF 14.86)였다. NOTSOFAR에서는 2.73, 5.58(RTF 1.40), 78.11 s(RTF 19.53)였다. MCA는 전 회의를 처리하고 해당 crop을 디코딩하는 데 중앙값 48.27/44.94 s를 청구했다. 실측 최대 CUDA separator 메모리는 같은 순서의 두 코퍼스에서 SpatialNet 276/275 MB, MCA 1,038/1,038 MB, ArrayDPS 2,238/1,969 MB였다(십진 MB). 별도 4초 NOTSOFAR 구간 MTG_32342에서는 각 행동을 새 프로세스에서 차례로 실행해 모델 로딩부터 전사 직렬화·종료까지 측정했다. mic0 6.60 s, mic1 6.52 s, SpatialNet 9.50 s, 전체회의 MCA 35.17 s, ArrayDPS 57.02 s였다. 다섯 가설이 대응하는 원래 가설과 완전히 일치했다. 호스트 파일 캐시는 유지됐고 1회씩 측정했다. [직접 측정](latency)

기존 별도 입력·가중치 조건의 등록 연산자 계수는 SpatialNet Small CUDA 약 90.7 GFLOP, ArrayDPS 400-step 약 195.6 TFLOP이다. 입력 형상과 측정 범위가 달라 정책 비용에는 실제 시간을 사용했다. [측정 원자료](matched_cost.csv) · [프로파일](../metrics/native_compute)

공통 점수와 보고서의 실제 회의 tcpWER·전체 LibriCSS WER는 분모와 경계, ASR이 다르다. cpWER에서는 다른 모델이 동일 화자의 올바른 단어를 냈는지 확인할 수 있지만, 구간 사이의 ID 유지에는 전체 회의 평가가 필요하다. [가중치·원천·실행 명령·측정 정의](reproduction.md) · [연구 관찰 보고서](research_observation_report.md)
