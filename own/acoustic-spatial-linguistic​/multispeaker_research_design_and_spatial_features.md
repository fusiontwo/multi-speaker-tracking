# 다중화자 음성 복원 연구 설계 및 16채널 Spatial Feature 기술 가이드

> 작성 기준: 2026-11-16  
> 연구 목표: 8~10인 이상 대화에서 겹침, 음성 누락, 화자 혼동을 Acoustic Identity, Spatial Information, Audio-Language Modeling 관점에서 분리 분석하고 통합 복구 전략의 필요성을 검증한다.

## 0. 핵심 결론

1. **세 가지 정보는 서로 다르다.** (A) 화자 음색/임베딩, (S) 채널 간 위상·시간·공분산 등의 공간 정보, (L) 대화 문맥과 언어 정보는 각각 독립적인 baseline과 공통 과제에서의 fusion ablation을 구성해야 한다.
2. **16채널 PCM이 자동으로 '방향 컬럼'이 되는 것은 아니다.** 각 채널에 섞인 음성을 동기화된 상태로 STFT 처리하고, 서로 다른 마이크의 복소 스펙트럼을 비교해 IPD, ILD, GCC-PHAT, 공간 공분산을 계산한다. 방향(DoA)은 이러한 특징에서 *추정하는 결과*다.
3. **Audio-Language Model(ALM)은 LLM 기반일 수 있다.** 오디오 인코더와 LLM을 결합한 speech/audio LLM은 텍스트 LLM과 달리 파형에서 음색·억양·타이밍 등 비언어 정보를 이용할 수 있다. 단, 자연어 응답을 생성하는 능력은 다채널 spatial separation 또는 독립 waveform 분리 능력과 다르다.
4. 시스템 논문을 지향한다면 전체 평균 DER·WER뿐 아니라 **누락 발화 복구율, 기존 발화 손상률, worst-speaker error, 처리 시간/예산**을 함께 보고해야 한다.

---

# Part I. 논문 수준 실험 설계

## 1. 연구 문제 및 가설

**Problem:** Robust Multi-speaker Speech Recovery and Speaker Attribution under Overlapping Speech.

- **RQ1 (Identity):** 발화 길이, 음색 유사도, 동시 화자 수, 상대 음량에 따라 embedding·diarization·TSE가 어떻게 실패하는가?
- **RQ2 (Spatial):** 공간적 분리가 가능할 때 IPD·TDOA·공분산·beamforming이 단일 채널 대비 얼마나 개선하며, 화자 위치가 근접하거나 움직이면 어떻게 변하는가?
- **RQ3 (Language):** 문맥 또는 원음 접근이 ASR 누락·화자 할당 오류를 얼마나 개선하며, hallucination을 발생시키는가?
- **RQ4 (Fusion):** 동일한 발화에서 오류 패턴이 얼마나 보완적인가? confidence-aware selective recovery가 가능한가?

**가설:** 공간이 잘 구분되면 acoustic identity가 비슷한 화자를 보완할 수 있다. 공간이 근접하거나 이동해 공간 추정이 불안정하면 음색 단서가 중요해질 수 있다. 대화 문맥은 화자 할당과 transcript 교정에 유용하지만 실제 음향 증거가 없는 발화를 만들어낼 위험이 있다. 모두 검증해야 할 가설이지 확정된 결과가 아니다.

## 2. 데이터셋별 역할

| Dataset | 주요 특성 | 1차 역할 | 제한 및 주의 |
|---|---|---|---|
| Idiap WOLF | 8~12명 게임 대화, 개별 음성·마이크 배열 | 10인 맥락, 화자 ID, LLM correction | 세션/화자 leakage 확인, 원본 채널 및 주석 조사 |
| LibriCSS | 8명, 7채널 원형 배열, 0S/0L/10/20/30/40% overlap | CSS, overlap sensitivity, spatial ablation | 자연 대화라기보다 재생 기반 음성, 8명이 동시에 말하는 데이터로 오해 금지 |
| CHiME-8 NOTSOFAR | 실제 회의, 7채널 장치, 학습·평가 프로토콜 | real-meeting separation, ASR, diarization | 공식 평가와 oracle 비교 구분, 장치 사용 규정 확인 |
| RealMAN | 32채널, 이동/정지 음원 및 공간 주석 | 이동 DoA, tracking 및 enhancement | 본래 단일 이동 음원을 이용한 실측 데이터; 원본을 10인 혼합으로 취급 금지 |
| CHiME-9 MCoRec | 최대 8명·최대 4개 동시 소그룹 대화, 오디오·비디오 | 극심한 overlap, 언어 문맥 및 conversation grouping | 일반 16채널 배열과 동일시 금지; audio-only ablation 별도 |
| 자체 UMA-16 | 16채널 배열 + 10개 분산 스피커 | 기하 제어, RIR 합성, sim-to-real | 동시 USB 재생 미검증 조건을 정식 multi-speaker ground truth로 사용 금지 |

**공개 데이터 benchmark 점수는 공식 프로토콜을 그대로 재현**하고, 공통 cross-dataset 분석에서는 명시적으로 재정의한 지표를 사용한다.

## 3. 실험 A: Acoustic Identity / Diarization / TSE

### A1. Speaker Embedding Robustness

- 입력: clean enrollment 음성 및 통제 혼합 음성, 단일 채널.
- 모델: ECAPA-TDNN, TitaNet 등 공개 embedding encoder.
- 독립 변수: 전체 세션 화자 수 N=2,4,6,8,10; 동시 화자 수 K=1,2,3; 발화 길이 0.5/1/2/4/8초; SIR -10/-5/0/+5/+10 dB; overlap 0/20/40/60/80%; clean embedding similarity 분위수.
- 동일 speaker pair와 clean reference를 사용한 paired comparison.
- 지표: verification EER, minDCF, same/different cosine margin, embedding drift(보조), unknown speaker detection.
- 주의: 혼합 embedding이 특정 화자를 대표한다는 가정은 성립하지 않으므로 drift는 목표 화자가 지정된 조건에서 의미를 부여한다.

### A2. Acoustic-only Diarization

- Baseline: VAD→ECAPA embedding→AHC, pyannote Community-1, SortFormer(모델이 지원하는 화자 수 제한 명시).
- Known vs unknown speaker count를 분리.
- 평가: DER=Miss+FA+Confusion, JER, speaker count error, ID switches, overlapped speech recall; 주 평가 0-ms collar/overlap 포함, 공식 벤치마크 지표 병기.
- Slice: 발화 길이, 발화량 불균형, overlap, 활동 화자 수, domain/session.

### A3. Voice-conditioned Target Speaker Extraction

- 혼합 파형 x(t), 등록 음성 r_s(t) → target estimate ŝ_s(t).
- Baseline: blind single-channel separation vs VoiceFilter/SpeakerBeam 계열 target-conditioned extraction.
- Enrollment 1/3/5/10초, target present/absent, SIR -10~+10dB, K=2/3.
- 평가: SI-SDRi, target WER, leakage, target-absent false extraction.
- **필수:** absent-target negative controls를 포함하여 다른 화자의 음성을 대상 화자로 잘못 생성하는 위험 확인.

## 4. 실험 B: Spatial Information

### B1. 배열 자체 검증

- 10개 스피커를 순차 재생하며 각 화자의 측정 RIR, channel level, TDOA/GCC, IPD consistency, DoA error를 기록.
- 변수: 각도 간격 36/72/108/144/180도, 거리 0.3/1/2m, static/moving, room, SIR.
- 30cm 배치는 near-field 효과가 있을 수 있으므로 far-field steering vector 모델의 가정을 검증.
- 결과: DoA confusion matrix, error distribution, angular recall.

### B2. Spatial Separation

| ID | Method | Spatial cue | Purpose |
|---|---|---|---|
| S0 | fixed/reference single microphone | 없음 | 공통 입력 baseline |
| S1 | Delay-and-sum | 기하학/지연 | 기본 필터링 효과 |
| S2 | MVDR | steering+interference covariance | 적응형 간섭 억제 |
| S3 | single-channel separator | 없음 | 모델 용량만으로 얻는 이득 |
| S4 | multi-channel neural separation / SpatialNet 계열 | 채널 간 관계 학습 | 학습된 공간 처리 |
| S5 | neural mask + MVDR | mask-conditioned covariance | 신경망/beamformer 융합 |

- Oracle DoA/mask와 estimated DoA/mask 분리.
- 16/8/4/2ch, mono duplicated 16ch, magnitude-only, interchannel phase perturbation, geometry-aware mismatched channel mapping을 ablation.
- geometry-independent 모델의 단순 channel permutation은 통제력이 없을 수 있으므로 입력과 sensor geometry의 관계를 명확히 정의.
- 비교는 동일 음향 혼합, 동일 signal target, 가능한 동일 backbone/학습량/예산.
- 지표: SI-SDRi, WER, target leakage, runtime, peak memory.

### B3. Spatial Diarization/Tracking

- 구조 P: multichannel separation → embedding → clustering.
- 구조 Q: DoA track → acoustic embedding association → global speaker ID.
- 실험: 유사 음색·큰 각도 차이 vs 서로 다른 음색·근접 방향, 화자 위치 교차, 위치 이동.
- 지표: DER Miss/Confusion, ID switch count, localization error, trajectory continuity.
- RealMAN 단독으로는 실제 multi-speaker diarization을 직접 평가할 수 없으므로 moving DoA와 인공 혼합 실험을 구분.

## 5. 실험 C: 언어 모델

### C1. Text-only LLM Diarization Correction

- Acoustic model → ASR transcript+timestamps+speaker labels+confidence → text LLM → 수정된 화자 ID.
- 문맥 None/현재 발화/±2 utterances/±5 utterances; confidence 추가; ablation에 shuffled/unrelated/oracle context.
- 첫 평가에서는 timestamps 및 transcript 고정, speaker re-attribution만 허용하여 원인을 분리.
- 지표: speaker-attributed WER, word diarization error(WDER), DER confusion, 수정 precision 및 damage rate.

### C2. 누락 발화 탐지/복구

- Controlled error injection: missing utterance, swapped speaker, merged speakers, fragmented speaker, ASR errors, false insertion.
- Real error evaluation: 실제 음향 파이프라인이 생성한 오류만 따로 평가.
- Task 분리: missing-utterance detection vs speaker attribution vs content recovery.
- hallucination을 방지하고 평가하기 위해 abstain과 음향 재검증 선택지를 제공.
- 주요 대조군: no context, correct, shuffled, unrelated context.

### C3. Audio-Language Model(ALM) 직접 입력

- Audio encoder + language model 등의 구조에서 오디오 자체를 입력, 텍스트 또는 모델이 지원하는 다른 modality 출력.
- 예: Qwen2-Audio, Qwen2.5-Omni. 버전·입력 채널 수·최대 오디오 길이·다중화자 지원·출력 형식을 실험 시점에 확인.
- 실험: mono audio → ALM; mono audio+ASR → ALM; spatially enhanced/separated audio → ALM; text-only LLM; oracle transcript upper-bound.
- 중요: 일반적인 ALM에 16개 채널을 이어 붙여도 배열 geometry를 자동으로 이해한다고 가정하면 안 된다. 원음이 mono로 downmix되면 interchannel spatial cues가 손실된다.
- 평가: WER, cpWER/SA-WER, overlapped-word recall, speaker-count accuracy, ungrounded content rate, latency, energy.

## 6. 실험 D: Factorial Complementarity

A=acoustic identity, S=spatial, L=linguistic context. 동일한 최종 과제(예: speaker-attributed ASR)에서 None, A, S, L, A+S, A+L, S+L, A+S+L의 **8개 정보 접근 조건**을 정의한다. 서로 다른 구현의 모델 용량·학습 데이터가 다를 경우 '정보의 순수 인과적 효과'라고 단정하지 않는다. 가능한 공통 backbone에서 feature removal ablation을 병행한다.

핵심 분석: 오류 집합의 교집합/차집합, 각 조건에서의 conditional recovery, oracle selective routing upper bound, 비용 대비 이득, 처리 후 기존 정답 손상.

## 7. 데이터 생성과 split

1. Tier 1: 공개 real recordings, 공식 split 및 metric을 존중.
2. Tier 2: clean speaker tracks + 측정 RIR + 잡음으로 생성한 통제 synthetic multichannel mixture.
3. Tier 3: 실제 UMA-16 synchronized recording, 개별 음원 및 동시 재생 여부 검증.

### 변수 정의

- N: 세션 전체 화자 수.
- K(t): 시간 t에서 활성 화자 수.
- O_total: 전체 시간에서 K(t)>=2인 비율.
- O_speech: 발화가 있는 시간 중 K(t)>=2인 비율.
- SIR: target 대 competing speech 에너지 비율, 정의된 측정 구간과 reference 채널 명시.

기본 factorial: N={4,8,10}, K={1,2,3}, O={0,20,40,60%}, SIR={-5,0,+5 dB}, 5회 이상 speaker pairing 반복. K=1에서는 SIR을 적용하지 않는 등 무효 조합 제거. 반복 횟수는 pilot variance와 통계적 검정력에 따라 조정.

### 재생 검증 Gate

- 디지털 장치 enumerate 또는 write success는 실제 출력 증거가 아니다.
- 각 스피커에 구별되는 식별 코드/검증용 시퀀스를 재생하여 모든 출력의 도착 여부 확인.
- 출력 SPL·상대 지연·channel indexing·PCM sample clock·dropout·clipping 확인.
- 현재 USB 허브에서 같은 분기 동시 출력이 검증되지 않았으면 그 조건의 녹음은 정식 K-speaker ground truth에 넣지 않는다.
- 대안: 단일 스피커를 위치별로 순차 재생해 RIR를 추정한 후 디지털 영역에서 다채널 혼합. 이를 measured-RIR synthetic mixture로 표기.
- Target 정의: dry source와 reference-microphone image를 구분하고 SI-SDR reference를 명시.

### Split 및 통계

- Session-disjoint, speaker-disjoint, room-disjoint, geometry-disjoint, cross-dataset generalization을 구분.
- 동일 세션 발화는 상관관계가 있으므로 paired session-level/cluster bootstrap CI, 필요하면 mixed-effects model 이용.
- 주 outcome과 overlap 정책, word matching, confidence calibration, test decision rule을 개발 데이터에서 사전 고정.

## 8. 주요 지표

| Level | Metric | Why |
|---|---|---|
| waveform | SI-SDRi, STOI, PESQ (appropriate target) | 재구성/명료도/음질 |
| spatial | angular error, Recall@10/20°, false localization | 위치 추정 |
| diarization | DER Miss/FA/Confusion, JER, ID switches | 발화 및 ID 오류 |
| recognition | WER, cpWER/SA-WER, overlap recall | 화자 포함 인식 |
| recovery | Utterance Recovery Recall | 기존 누락 발화 중 복구 |
| safety | Damage Rate / unsupported insertion rate | 정상 발화 손상 및 환각 |
| system | RTF/latency/compute/memory | 실제 배포 타당성 |

**Recovery 정의를 미리 명확하게 할 것:** 정확한 화자 ID, 시간 중첩 임곗값, 발화별 WER 기준 등을 만족해야 성공한 발화로 계산. Worst-speaker WER는 최소 발화량 조건과 하위 분위수 평균 오류를 함께 보고.

## 9. 권장 Figure와 순서

- Fig 1. Speaker count / overlap / duration에 따른 acoustic-only 오류.
- Fig 2. UMA-16의 measured DoA confusion matrix.
- Fig 3. 각도 차이 × voice embedding similarity 조건별 acoustic/spatial 비교.
- Fig 4. Correct/shuffled/unrelated/no context에 따른 LLM 수정 성능.
- Fig 5. A/S/L 개별 및 결합 ablation.
- Fig 6. Recovery–Damage–Compute trade-off.

실행 우선순위: (1) LibriCSS mono vs multichannel CSS, (2) NOTSOFAR acoustic-only diarization, (3) WOLF 10인 embedding 분석, (4) WOLF/NOTSOFAR LLM/ALM correction, (5) UMA-16 RIR/physical verification, (6) fusion and system-level evaluation.

---

# Part II. 16채널 PCM → Spatial Feature를 정확하게 만드는 방법

## 10. 첫 단계: raw 데이터의 생김새

UMA-16로 16 kHz로 1초를 녹음했다고 가정하자. raw `audio`는 일반적으로 다음 2차원 배열이다.

```text
audio.shape = (16000 samples, 16 microphones)

sample_idx | mic_00 | mic_01 | ... | mic_15
0          | 0.012  | 0.009  | ... | 0.005
1          | 0.011  | 0.012  | ... | 0.006
...        | ...    | ...    | ... | ...
15999      | ...    | ...    | ... | ...
```

이것은 아직 *spatial feature*가 아니라 **동기화된 16개 관측 신호**다. 각 채널에는 여러 화자가 모두 섞여 있다. 마이크 채널의 값 하나가 특정 화자나 특정 방향을 뜻하는 것은 아니다.

중요한 전제: 채널별 시간 샘플이 공통 clock으로 동기화돼야 한다. 채널별 독립 resample이나 시간 이동을 적용하면 TDOA/IPD를 파괴한다. 녹음 전 AGC·AEC·channel mixing 설정도 확인한다. 원본 PCM32 정수라면 장치의 유효 bit depth와 scale을 확인해 float로 변환한다.

## 11. 두 번째: 각 채널에 같은 STFT 적용

예시 설정: `sample_rate=16000`, `n_fft=512`, `win_length=512`, `hop_length=160`, Hann window, no padding/no boundary. 32 ms 창을 10 ms 간격으로 이동한다.

각 채널 x_m[n]의 STFT:

\[
X_m(f,\tau)=\sum_{n=0}^{L-1}x_m[n+\tau H]w[n]e^{-j2\pi fn/N_{\mathrm{FFT}}}.
\]

1초 16,000샘플에서 창을 데이터 안에만 두면 `T = floor((16000-512)/160)+1 = 97` 프레임, 양의 주파수 bin은 `F=257`개다.

```text
raw audio           : [samples=16000, microphones=16]
STFT complex tensor : [frames=97, frequencies=257, microphones=16]
X[t, f, m]          : complex64, e.g. 0.17 - 0.09j
```

**포인트:** STFT 자체가 공간 방향을 계산하지는 않는다. 단지 16개 채널을 동일한 시간·주파수 좌표 위의 복소수 스펙트럼으로 정렬해준다. 마이크 *간의 관계*를 계산하는 다음 단계부터 spatial feature가 나타난다.

## 12. 세 번째: 진짜 Spatial Feature를 계산

### 12.1. IPD (Inter-channel Phase Difference)

기준 mic_00과 다른 mic_m의 상대 위상:

\[
\Delta\phi_{0m}(t,f)=\arg[X_0(t,f)X_m^*(t,f)].
\]

위상은 ±π에서 감기므로 모델 입력은 `cos(IPD)`, `sin(IPD)`를 권장한다. 0번을 기준으로 1~15번을 비교하면 15쌍 → 30개 실수 feature. 모든 마이크 쌍이면 C(16,2)=120쌍 → 240개 실수 feature.

단일 time-frequency bin에서 한 화자가 우세하면 해당 화자의 방향에 따른 패턴이 보일 수 있지만, 겹침/반사음 환경에서는 IPD가 곧바로 특정 화자 방향에 대응하지 않는다.

### 12.2. ILD (Inter-channel Level Difference)

\[
\operatorname{ILD}_{0m}(t,f)=20\log_{10}\frac{|X_0(t,f)|+\epsilon}{|X_m(t,f)|+\epsilon}.
\]

기준 채널 15개 값이 추가된다. 마이크 gain 보정, 거리, 음장, 반사음에 민감하다.

### 12.3. GCC-PHAT / TDOA

스펙트럼의 normalized cross-power로 두 마이크의 cross-correlation을 만들고 최대값의 시간 지연을 찾는다.

\[
R_{ij}(\ell)=\mathcal{F}^{-1}\left(\frac{X_i(f)X_j^*(f)}{|X_i(f)X_j^*(f)|+\epsilon}\right)[\ell]
\]

출력은 `(microphone_pair, time_window, candidate_lag)`의 상관 곡선 또는 각 쌍별 peak lag (`samples`/`seconds`)일 수 있다. 15개 기준 마이크 쌍 또는 전체 120쌍 사용. **여러 화자 overlap이면 peak 하나가 올바른 음원 방향을 나타내리라는 보장이 없다.**

### 12.4. Spatial Covariance Matrix (SCM)

각 `(f,t)`에서 16차원 복소 채널 벡터 `x=[X_0,...,X_15]^T`를 만든다.

\[
R_x(f)=\frac1T\sum_t x(f,t)x(f,t)^H, \quad R_x(f)\in\mathbb C^{16\times16}.
\]

- 모든 주파수에 대해 `SCM.shape = [257,16,16]`, complex.
- 실험적으로 `R_x`에는 모든 음원과 잡음이 섞여 있다.
- target/interference SCM은 target mask를 추정하고 가중 평균하거나, oracle source image를 통해 따로 구성해야 한다.
- MVDR의 steering 및 noise SCM 추정에는 추가 처리 필요.

### 12.5. DoA (Direction of Arrival)

DoA는 `X` 자체의 명시적 컬럼이 아니다. 여러 채널 사이의 시간차/위상차와 **알려진 실제 마이크 좌표**를 사용해 SRP-PHAT, MUSIC, neural localization 등을 통해 `azimuth_deg`, 필요 시 `elevation_deg`/`distance_m`를 추정하는 *상위 출력*이다.

- 예: `frame_idx=25, azimuth_deg=72.4, confidence=0.73` (설명용 가상값).
- 동시에 3명이 말하는 구간은 방향 후보가 3개일 수 있고, 정확히 3개가 검출된다는 보장도 없다.
- 마이크 어레이가 평면이면 전후/상하 ambiguity를 검토해야 한다.
- UMA-16의 정확한 마이크 좌표·채널 indexing은 **실측 및 제조사 문서로 검증**한 값을 사용해야 하며 임의의 4x4/42mm 가정을 코드에 하드코딩하지 않는다.

## 13. Spatial feature의 '컬럼'은 정해져 있나?

**아니오. Spatial feature는 고정 CSV 스키마가 아니라 학습 모델에 전달하는 다차원 텐서다.** 분석용 CSV로 펼칠 수 있지만 이는 저장 표현일 뿐이다.

### 예시 설계 1: Reference-channel IPD + spectral magnitude

```text
one row = one (frame, frequency) bin

frame_idx,frequency_hz,
logmag_m00,...,logmag_m15,          # 16 features
cos_ipd_00_01,...,cos_ipd_00_15,  # 15 features
sin_ipd_00_01,...,sin_ipd_00_15   # 15 features
```

- Feature dimension `D=16+15+15=46`.
- Metadata `frame_idx`, `frequency_hz` 2컬럼까지 CSV에 포함하면 전체 48컬럼.
- 1초 예시: `(97,257,46)` 텐서; flatten CSV는 `97×257=24,929` rows.
- ILD까지 추가하면 `D=61`, CSV 전체 63컬럼.
- 모든 120쌍에 cos/sin IPD를 쓰면 `D=16+240=256`, CSV 전체 258컬럼.

### 예시 설계 2: Geometry-aware feature

| Column group | Dimension (example) | Origin |
|---|---:|---|
| `logmag_m*` | 16 | 각 채널 음향 에너지 |
| `cos_ipd_00_*` | 15 | 상대 위상 |
| `sin_ipd_00_*` | 15 | 상대 위상 |
| `ild_00_*` | 15 | 상대 에너지 |
| `mic_xyz[m,3]` | 16×3 별도 메타 | 보정된 마이크 위치 |
| `tdoa_pair_*` | 15 또는 120, 시간창별 | 상대 지연 추정 |
| `doa_candidates` | 가변 길이 | downstream localization output |

고정된 음원 수 K를 가정하지 않는다면 DoA 후보는 리스트/별도 트랙 테이블로 저장한다. 시간-주파수 텐서와 프레임별 TDOA 및 세션별 geometry를 억지로 하나의 거대한 CSV로 결합할 필요는 없다.

### 예시 설계 3: Complex STFT 직접 학습

`Re(X), Im(X)` → `[T,F,32]`; 신경망이 interchannel 관계를 직접 학습. 모델 종류에 따라 [B,2M,F,T] 등으로 배치한다. 별도 hand-crafted IPD feature 없이도 spatial learning 가능하지만 공간 정보가 잘 학습됐는지는 feature ablation으로 검증한다.

## 14. 실제 숫자 한 개로 IPD를 계산해 보기

특정 주파수·시간 프레임에서:

- Mic 0: `X_0 = 1 + 0j` → 위상 0°.
- Mic 1: `X_1 = 0 + 1j` → 위상 +90°.
- `X_0 * conj(X_1) = -1j` → `IPD_01 = -90°`.
- `cos(IPD_01)=0`, `sin(IPD_01)=-1`.

이 숫자 하나만으로 음원 방향을 알 수는 없다. 여러 주파수, 여러 마이크 쌍, 알려진 마이크 위치, 반사음 영향 등을 종합해야 방향이 추정된다.

## 15. 실제 실행 가능한 Python 전처리 예시

다음 코드는 *이미 동기화된* `audio` (`float32`, shape `[samples,16]`)가 있다고 가정한다. SciPy의 `stft`로 complex STFT를 만든 다음 기준 0번 마이크에 대한 IPD와 optional ILD, global mixture covariance를 계산한다.

```python
import numpy as np
from scipy.signal import stft

SR = 16000
N_FFT = 512
HOP = 160
EPS = 1e-8

def extract_spatial_features(audio: np.ndarray):
    assert audio.ndim == 2 and audio.shape[1] == 16
    assert audio.shape[0] >= N_FFT
    # audio shape: [samples, mic]
    # scipy.signal.stft with axis=0 returns [frequency, mic, frame]
    freqs, frame_times, z = stft(
        audio.astype(np.float32),
        fs=SR,
        window="hann",
        nperseg=N_FFT,
        noverlap=N_FFT-HOP,
        nfft=N_FFT,
        boundary=None,
        padded=False,
        axis=0,
    )
    # z shape: [F, M, T]; move to [T, F, M]
    X = np.transpose(z, (2, 0, 1)).astype(np.complex64)
    assert X.shape[-1] == 16

    logmag = np.log(np.abs(X) + EPS)              # [T,F,16]
    cross = X[..., :1] * np.conj(X[..., 1:])     # [T,F,15]
    phase = np.angle(cross)
    cos_ipd = np.cos(phase)                       # [T,F,15]
    sin_ipd = np.sin(phase)                       # [T,F,15]
    ild_db = 20 * np.log10(
        (np.abs(X[..., :1]) + EPS) /
        (np.abs(X[..., 1:]) + EPS)
    )                                             # [T,F,15]

    features_46 = np.concatenate(
        [logmag, cos_ipd, sin_ipd], axis=-1
    ).astype(np.float32)                         # [T,F,46]
    features_61 = np.concatenate(
        [features_46, ild_db], axis=-1
    ).astype(np.float32)                         # [T,F,61]

    # Mixture SCM: average over all time frames (non-stationarity 주의)
    scm = np.einsum("tfm,tfn->fmn", X, X.conj()) / X.shape[0]
    return freqs, frame_times, X, features_46, features_61, scm

# 사용 예시:
# audio = ...  # [16000,16] ndarray, synchronized channels
# freqs,times,X,feat46,feat61,scm = extract_spatial_features(audio)
# print(X.shape, feat46.shape, feat61.shape, scm.shape)
# (97,257,16) (97,257,46) (97,257,61) (257,16,16)
```

**구현 주의:** 위 `axis=0` 입력에서 SciPy `stft`의 실제 출력 `[257,16,97]`를 확인했다. 라이브러리 버전 변경 시 shape를 다시 검증할 것. `window`, `center/padding`, amplitude normalization을 train/eval에서 일치시킨다. 고정한 sample rate로부터 Hz bin을 계산한다.

### 핵심 디버깅 체크리스트

1. 채널 하나를 여러 번 복제하면 IPD는 (잡음/수치오차가 없을 때) 0으로 가야 한다.
2. 독립적으로 샘플 시프트를 주면 GCC peak와 주파수별 IPD가 예측 가능하게 바뀌어야 한다.
3. 마이크 번호 순서를 뒤바꾸면 physical coordinate mapping도 함께 갱신해야 한다.
4. 동일한 단일 음원을 방향만 바꿔 재생하면 spatial feature와 추정 DoA가 체계적으로 변해야 한다.
5. 2명 이상이 동시에 말하면 bin마다 dominant source가 바뀌므로 하나의 '정답 IPD'를 상수로 강요해서는 안 된다.
6. STFT 실수부·허수부가 일부 모델의 입력으로 직접 사용되는지, 또는 phase/level feature가 명시적으로 계산되는지 논문별로 구분한다.

---

# Part III. Text LLM vs Audio-Language Model

## 16. 오디오 언어 모델도 LLM인가?

**많은 경우 그렇다. 그러나 'audio-language model'과 'LLM'은 완전히 같은 용어가 아니다.**

- **Text-only LLM:** 텍스트 토큰 → Transformer language model → 텍스트 토큰.
- **Audio-language model (LLM 기반):** raw waveform/log-Mel/audio tokens → audio encoder/adapter → LLM → 텍스트 응답(또는 추가 audio decoder). 예: Qwen2-Audio.
- **End-to-end multimodal audio generation model:** audio encoder, language model, audio tokenizer/decoder가 결합되어 텍스트와 음성을 생성할 수 있음. 예: Qwen2.5-Omni.
- **Audio-language model이라는 폭넓은 범주:** 반드시 거대 autoregressive text LLM을 backbone으로 사용할 필요는 없으므로 기술적으로 모든 ALM이 LLM인 것은 아니다.

SpeechLLM, AudioLLM, Multimodal LLM(M-LLM), ALM 등의 표현은 논문마다 범위가 달라 모델 구조를 함께 기술해야 한다.

## 17. Audio-Language Model이 더 많은 것을 할 수 있는가?

오디오 원음이 보존된 상태라면 **예, 입력 가능한 정보 종류가 더 많다.** 텍스트 전사로 사라지는 요소를 활용할 수 있기 때문이다.

| 능력 | Text-only LLM (ASR 기반) | Audio-Language Model (원음 기반) |
|---|---|---|
| 대화 의미/순서 추론 | 가능 | 가능 |
| 발화 내용/누락의 문맥적 추정 | 가능 | 가능 + 실제 청각 단서 활용 가능 |
| 목소리 음색·높낮이·억양 | 원래 텍스트엔 없음 | 모델이 학습한 범위에서 사용 가능 |
| 웃음/중얼거림/말 끊김/발화 겹침 | 별도 태그 없으면 대부분 소실 | 원음으로 일부 접근 가능 |
| 겹친 음성의 직접 multi-speaker ASR | 원음 미접근 | 시도 가능, 성능 검증 필요 |
| 16마이크 간 IPD/DoA 활용 | 불가능(추가 수치 입력 제외) | 보통 mono 입력이어서 불가능; 명시적 multichannel 지원 필요 |
| 화자별 독립 파형 waveform 생성 | 불가능 | **일반 ALM은 보장하지 않음**; separation 모델 필요 |
| sample-accurate timing/diarization | 외부 timestamp 의존 | 전용 훈련/출력 설계 없으면 보장 안 됨 |

입력 정보가 많다는 것과 항상 성능이 더 좋다는 것은 다르다. ALM이 겹침에서 인식 못 하는 발화를 TSE 또는 multi-channel CSS가 더 잘 복구하는 경우도 충분히 가능하다.

## 18. 연구에 맞는 5-way comparison

| Condition | Audio? | Spatial? | Language? | Purpose |
|---|---|---|---|---|
| T0: ASR + text LLM | ASR 결과만 | 없음 | 있음 | 순수 문맥 수정 |
| T1: raw mono → ALM | mono waveform | 없음 | 있음 | 음향+문맥 결합 |
| T2: raw mono + ASR → ALM | mono waveform | 없음 | 있음 | ASR 외부 힌트 효과 |
| T3: beamformed mono → ALM | spatial 처리된 mono | 전처리에 반영 | 있음 | 공간 전처리 이득 |
| T4: separated tracks → ALM | 화자 후보별 waveform | separator에 반영 | 있음 | 명시적 분리+언어 결합 |

**공정성:** T4는 이미 별도 separation 모델을 사용했으므로 T1과는 모델 성능뿐 아니라 전체 파이프라인의 computation/latency도 함께 비교한다. T3/T4의 separation error가 ALM으로 어떻게 전파되는지도 측정한다. 향후 true multichannel audio-language model을 사용할 때는 센서 좌표와 채널 수를 입력받도록 훈련되었는지 확인해야 한다.

### 특별 추천: '말을 실제로 들었는가?' counterfactual

1. 동일한 overlap 원음 제공.
2. 정답 transcript를 일부 단어만 바꿔서 misleading textual hint로 제공.
3. ALM이 오디오와 충돌하는 잘못된 텍스트를 그대로 따르는지 확인.
4. clean isolated source ASR과 청취 가능성/근거를 비교.
5. Grounded Correct, Ungrounded Insertion, Missed, Wrong-speaker Attribution을 분리 기록.

이는 ALM의 오디오 기반 판단이 단순 언어 prior에 의해 덮이는지를 평가한다.

## 19. 최종 아키텍처 방향(후속 연구)

```text
16ch synchronized PCM
   ├── [spatial encoder] IPD/GCC/SCM, DoA, beamforming
   ├── [identity encoder] voice embedding, TSE target score
   └── [audio-language branch] acoustic semantics, overlap/turn cues
                         ↓
                  confidence / risk estimator
                         ↓
        {skip, spatial filter, TSE, ALM re-decode, fusion}
                         ↓
          target tracks + timestamps + transcript
```

**주의:** 이것은 설계 가설이다. 실제 최종 모델은 앞선 독립 실험에서 각 분기의 조건부 이득과 손상 위험이 측정된 뒤 결정해야 한다. LLM을 모든 구간에 사용한다는 전제를 피한다.

---

# 참고문헌 / 확인 가능한 리소스

- WOLF corpus: https://www.idiap.ch/en/dataset/wolf
- LibriCSS / CSS background: https://pmc.ncbi.nlm.nih.gov/articles/PMC8240467/
- CHiME-8 NOTSOFAR baseline: https://www.chimechallenge.org/challenges/chime8/task2/baseline
- RealMAN repository: https://github.com/Audio-WestlakeU/RealMAN
- MCoRec baseline: https://github.com/MCoRec/mcorec_baseline
- pyannote speaker-diarization-community-1: https://huggingface.co/pyannote/speaker-diarization-community-1
- SpatialNet, *IEEE/ACM TASLP* (2024): https://arxiv.org/abs/2307.16516
- *Enhancing End-to-End Multi-channel Speech Separation via Spatial Feature Learning* (2020): https://arxiv.org/abs/2003.03927
- Qwen2-Audio Technical Report (2024): https://arxiv.org/abs/2407.10759
- Qwen2.5-Omni Technical Report (2025): https://arxiv.org/abs/2503.20215
- *When Large Language Models Meet Speech: A Survey on Integration Approaches* (ACL Findings 2025): https://aclanthology.org/2025.findings-acl.1041/
- *Audio-Language Models for Audio-Centric Tasks: A Systematic Survey* (2026): https://pubmed.ncbi.nlm.nih.gov/42955771/

> 본 문서는 연구 설계안이다. 모델 성능·예시값·추천 조건은 실측 결과가 아니다. 최종 벤치마크에서는 데이터셋 공식 평가 규정과 모델 버전·라이선스·입력 채널 제한을 재확인한다.
