"""Render reports from executed artifacts. Unexecuted requirements stay explicit."""
import json,csv
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]
def j(p):return json.loads((R/p).read_text())
def write(name,text):(R/'reports'/name).write_text(text.strip()+'\n')
def table(df):
 return '| '+' | '.join(map(str,df.columns))+' |\n|'+'|'.join(['---']*len(df.columns))+'|\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))
h=j('results/hardware_analysis.json');dev=j('results/audit/devices.json');b=j('results/baseline_summary.json');ctrl=pd.read_csv(R/'results/control_comparison.csv');cand=pd.read_csv(R/'results/candidate_ranking.csv');cost=j('results/candidate_inference_cost.json')
devtable='\n'.join(f'| {i} | {d["properties"]["alsa.card"]} | `{d["properties"]["device.bus_path"]}` | 미측정 |' for i,d in enumerate(dev))
hsummary=table(pd.DataFrame(h['summary'])[['concurrent','present','valid','valid_devices']])
write('00_environment_and_geometry_audit.md',f'''# Environment / geometry / concurrency audit

**판정: 현재 연결의 10-source 동시 출력 gate는 FAIL이다.** 개별 10/10과 동시 3/10은 서로 다른 검사 결과다. 장치가 OS에 보이거나 `aplay`가 exit 0인 것만으로 음향 출력을 인정하지 않았다. 케이블 재연결 도중 얻은 첫 실행은 `results/audit/interrupted/INVALIDATED.json`과 함께 보존하고 분석에서 제외했다. 재열거 후 검사를 새로 실행했다.

## 실제 확인한 환경

Ubuntu, Linux 7.0.0-42, Ryzen 7 9800X3D (8 cores / 16 threads), RAM 약 60 GiB, RTX 5080 16,303 MiB, NVIDIA driver 580.178.04. 장치/드라이버/ALSA stream 원문은 [environment.json](../results/audit/environment.json), 검사 뒤 상태는 [post_h00.json](../results/audit/post_h00.json)에 있다. 녹음은 UMA16v2 direct ALSA S32_LE, 16 channels, 16 kHz; USB 스피커 출력은 direct ALSA S16_LE stereo 48 kHz. Probe는 명시적으로 48→16 kHz resampling하여 상관 검출했다. PipeWire volume과 direct hardware playback level은 동일하다고 가정하지 않았다.

UMA의 16채널 capture controls를 검사 동안 활성화하고 unity attenuation으로 맞춘 뒤 원래 mixer 상태로 복원했다. 원래 활성 채널은 1-based 3,5,12,14였다. 각 실행의 mixer backup과 raw PCM 검증은 `results/audit/*_validity.json`에 있다. USB capture attenuation이 독립 analog pre-ADC gain이라는 증거는 없다. 디지털 gain 또는 beamforming weights를 analog gain으로 부르지 않는다.

## 원형 배치의 증거 수준

사용자가 **중앙점에 UMA 중앙을 맞추고, 중심에서 30 cm 및 36°마다 표시한 위치에 10대를 놓았음**을 확인했다. 이 배치 설명은 보존한다. 다만 실제 acoustic center 좌표의 실측은 아니다. `theta_i=theta_0+i*36°`, nominal `p_i=(0.30 cos(theta_i),0.30 sin(theta_i),z_i)`이며 z는 미측정이다.

물리적 0°, 보드 방향, 실제 microphone channel↔position, USB↔angle, speaker acoustic center 높이·거리, 전면까지 거리, 중앙 지향 여부, SPL, 방 크기·반사물·잔향은 **미측정**으로 유지한다. [geometry.json](../data/geometry.json)의 null을 임의 값으로 채우지 않았다. [제조사 설명서](https://www.minidsp.com/images/documents/UMA-16%20v2%20User%20Manual.pdf)의 nominal 4×4 / 42 mm 배열은 시뮬레이션에만 사용했다.

| USB index | 현재 ALSA card | USB path | 물리 Speaker 0–9 대응 |
|---|---|---|---|
{devtable}

ALSA card 번호는 재연결 후 변할 수 있다. 동일 serial을 갖는 장치들이므로 USB topology path로 재열거한다. 이 표의 index를 0°,36° 등의 물리 angle로 취급하면 안 된다.

## EXP-H00 — 실행한 검증

가설: 현재 연결에서 requested source가 모두 동시 출력된다. 고정 변수: 현재 케이블/스피커 위치, 출력 형식, probe level, 16채널 녹음. 조작 변수: 동시 장치 수, 장치 조합, 실행 순서, probe 종류. Baseline: 각 장치 단독. 지표: 독립 acoustic code의 네 반복 검출, 마지막 반복의 timing residual, playback exit code.

주 검사: 장치별 서로 다른 band-limited random code, digital peak 0.08. 동시 marker 6,8.5,11,13.5초; 앞 3개로 offset/drift를 맞추고 마지막 marker는 독립 검증. 원본 code NCC >0.15가 네 번 모두 성립하고 held-out residual <4 ms일 때 유효하다. 초기 noisy response-template 분석은 진단 파일로 보존하고 primary detector와 혼동하지 않았다.

{hsummary}

추가 대조: 같은 하위 branch의 [0,1]은 staggered open에서도 1/2였다. [0,4], [0,7], [4,7]은 2/2; [0,4,7]은 세 반복 모두 3/3이었다. 특정 세 장치에 대한 짧은 검사이며 임의의 3대나 장시간 안정성을 보장하지 않는다. 단독 녹음을 선형 합산한 detector positive control은 10/10 code를 검출했다. 이는 실제 10-source overlap 녹음이 아니다.

독립 frequency control: 각 장치에 서로 다른 두 주파수의 tone burst를 두 번 보냈다. 단독은 10/10. 10대 동시 두 반복에서 검출 장치는 각각 [3,5,8], [1,5,8]이었다. 네 tone 모두 local SNR >10 dB 및 단독 대비 >−20 dB인 경우 검출로 정의했다. 누락 장치의 최소 burst power는 단독 대비 약 −28~−59 dB; 검출 장치는 약 0~−0.5 dB였다. 단순 random-code detector 실패만으로 현상을 설명하기 어렵다. [독립 분석](../results/hardware_tone_analysis.json)

검출된 random-code runs의 offset은 약 206~281 ms, fitted drift는 −62.5~−12.5 ppm, 마지막 marker residual은 −0.104~0.229 ms였다. **7.5초 범위의 추정치**이며 long-duration oscillator characterization이 아니다. 방 propagation/host start/wakeup이 offset에 섞인다. 끊김 없는 장시간 재생이나 physical cabinet별 routing을 확정하지 않았다.

USB descriptor에는 cascaded Terminus single-TT hubs가 보인다. branch별 성공 패턴은 topology 관련 원인을 의심하게 하지만 대역폭, hub firmware, power, scheduling 중 원인을 분리하지 못했다. 물리 개입 없이 특정 원인으로 단정하지 않는다. 재생 동시성 수정 자체는 speech algorithm contribution이 아니다.

## EXP-01 — 실행한 부분 및 미실행 부분

10개 장치의 단독 16채널 응답, channel RMS, sample-resolution inter-channel delay, relative transfer feature를 저장했다. 앞 두 steady markers로 만든 response template과 뒤 두 markers 사이 device classification은 20/20이었다. **같은 장치·같은 code·같은 방**이므로 speaker hardware coloration/code bias/geometry가 섞여 있다. 이 수치를 일반적인 angular separability로 해석하지 않는다.

실측 acoustic center 및 microphone mapping이 없어 angle별 DOA error, calibrated DRR, direct-path transfer, 실제 near-field vs far-field 성능은 미확정이다. Source/room response를 포함하는 relative transfer estimate를 measured steering vector라고 부르지 않는다. Nominal free-field 계산에서는 plane-wave의 centered delay 최대 차이 13.13 μs, 4 kHz phase 18.91°, channel amplitude range 3.80 dB였다. 이것은 실제 방의 측정치가 아니다.

![Geometry and measured responses](../plots/geometry_and_responses.png)
![Concurrent codes](../plots/h00_concurrency.png)
![Tone control](../plots/h00_tone_control.png)

## 계속 진행하기 위해 필요한 물리 정보

현재 연결에서 실제 10-source speech overlap은 생성하지 않는다. 검증된 [0,4,7] subset pilot, sequential calibration, simulation, 자연 회의는 별도로 진행할 수 있다. 10대가 모두 검증되면 케이블을 옮길 이유가 없다. **현재는 아직 그 조건이 성립하지 않는다.** 다음 원인 분리 대조는 스피커 위치를 유지한 채 index 1 (USB path 끝 `4.4.3.1.1.2`) 하나를 독립 PC USB 포트로 연결하여 index 0과의 동시 출력을 재검사하는 것이다. 이는 사용자가 물리적으로 수행할 때만 가능하다; 아직 수행되었다고 보고하지 않는다.

Geometry 검증에는 물리 0° 기준 사진/기록, 보드 방향, 10개 USB path↔위치 대응, 각 acoustic center 높이·거리와 방 치수가 필요하다. 미측정 값이 남으면 nominal-known-geometry 결과로만 범위를 제한한다.
''')
base_table=table(pd.DataFrame([dict(system=k,**v) for k,v in b.items() if k in ['legacy','strong']]).round(5))
write('02_failure_characterization.md',f'''# Strong baseline / failure characterization

**기존 약한 baseline의 누락 상당수는 더 강한 diarization으로 줄었다. 남은 실패는 곧바로 missing acoustic speech라고 부를 수 없다.**

## 데이터와 지표

Level C: ICSI Bns001, Bro007, Btr001, Bed016 각각 120–180초와 480–540초. 4회의, 8×60초, 총 480초, 완전히 포함된 reference utterance 245개. 회의 ID와 시작 시각을 ASR 결과 관찰 전에 고정했다. 기존 419개 발화 windows와 겹치지 않는다. 다만 speaker-independent 또는 room-independent가 아니며 모델 사전학습/diarization 학습 corpus와의 중복을 완전히 배제하지 못했다. 이후 controller cross-fit 분석에 사용했으므로 이 windows를 새 controller의 최종 held-out test로 다시 쓸 수 없다.

Reference utterance는 ICSI 전사 segment의 완전 포함 구간이다. Activity event는 화자 무관 시간 활동; speaker candidate는 예측 diarization ID; matched transcript는 scorer에서 activity Hungarian mapping과 word time ±0.1초에 따라 일대일 할당한 단어열이다. Activity coverage <50%를 segmentation miss 진단으로 사용한다. Empty matched transcript는 이 매칭에서 단어가 0개인 경우로, VAD miss나 capture failure와 동일하지 않다. Success는 normalized utterance WER ≤0.2. Recovered는 baseline 실패→성공; harmed는 baseline 성공→실패; net은 둘의 차이다. 새 화자 오탐은 별도 inventory metric이 필요하다.

cpWER는 speaker별 concatenation과 최소 permutation으로 계산하고 unmatched stream insertions도 포함한다. 경계에 걸친 reference의 전체 transcript를 짧은 crop의 정답으로 사용하는 오류를 피하려고 lexical UEM에서 경계 segment 및 이를 가로지르는 완전 발화를 재귀적으로 제외했다. 따라서 cpWER는 **203개 reference, 1,027 words**이고 utterance 진단의 245와 분모가 다르다. UEM은 평가기에만 제공했다. 공식 CHiME score라고 주장하지 않는다. DER/JER는 10 ms grid, collar 0, overlap 포함. 실제 SA-WER와 transcript-matching 진단을 혼동하지 않는다.

## EXP-04 — 고정 모델 비교

가설: 강한 overlap-aware system에서도 실패가 남는다. 고정: 동일 4개 table mic, GSS 20+1 iterations / 10 s context / WPE off, Whisper large-v3-turbo beam5, 동일 UEM. 변경: 기존 Silero–ECAPA 단일 label diarization vs 공개 DiariZen WavLM large s80 md-v2 powerset/VBx. DiariZen batch만 4로 줄였고 threshold를 evaluation data에 맞추지 않았다. 0.2초 미만 예측 segment는 두 pipeline 모두 제외했으므로 short-utterance 실패의 대안 설명이다.

{base_table}

빈 전사 감소의 meeting-cluster bootstrap 95% 구간(strong−legacy)은 {b['empty_rate_delta_cluster_bootstrap95']}이다. 독립 cluster는 4개뿐이므로 확정적 일반화나 유의성 남용은 피한다. Speaker inventory 및 speaker-window WER 원자료는 `results/baselines/*`, [speaker_errors.csv](../results/speaker_errors.csv)에 있다. 작은 word count의 speaker WER는 100%를 넘을 수 있다.

이 baseline은 최신 공개 overlap-aware 구성의 실제 실행이며, 모든 CHiME-8/TS-SEP/PATSE 최고 시스템의 재현이나 2026 SOTA 인증은 아니다. ICSI 입력은 4채널이며 UMA의 16채널 실험과 구별한다. DiCoW의 별도 공통 구간 평가 결과는 아래 추가 절에 기록한다.

## EXP-05 — 오류 근거와 Oracle 분해

{table(pd.DataFrame([b['oracle_keep_inclusive']]).T.reset_index().rename(columns={'index':'intervention',0:'success_with_keep'}))}

모든 행은 원래 결과를 유지하는 keep을 포함한다. 고정 ch0 + GT timing도 실제 timing은 oracle이다. Predicted activity GSS 행은 scorer-matched speaker identity까지 사용하므로 pure timing ablation이 아니다. GT activity GSS와 channel oracle은 서로 다른 비중첩 intervention이며 차이를 인과적 additive 효과로 더하면 안 된다. Finite action oracle의 117−78=39개 추가 성공은 최대 이 bank의 진단 headroom이다. 실제 후보 discovery/정책 성능이 아니다.

실패 근거 분류: {b['failure_categories']}. 분류는 success를 먼저 판정하므로 activity miss 5개 중 일부가 recognition success일 수 있다. Physical capture failure는 이 데이터로 판정하지 않았다. 빈 전사의 speaker inventory miss, attribution, separation, ASR 원인이 분리되지 않으면 ambiguous로 남겼다. 단순 insertion count를 음향적 hallucination의 확정 판정으로 사용하지 않았다.

정답 발화별 모든 후보 transcript/cost는 `results/oracles/`, 발화별 실패·GT 개입은 [oracle_decomposition.csv](../results/oracle_decomposition.csv)에 저장했다. 정답은 scorer 및 명시적인 oracle intervention에만 사용했다. Deployable action bank는 예측 segment로 다시 실행했다.

![Baseline failure](../plots/strong_baseline_failure.png)
![Speaker errors](../plots/per_speaker_error.png)
![Oracle decomposition](../plots/oracle_decomposition.png)

Novelty implication: 기존 419개 발화의 큰 oracle gap으로 새 알고리즘을 정당화하는 주장은 채택하지 않는다. 남은 실패가 있어서 연구 필요성을 검토할 수 있으나, 해결되지 않은 새 문제인지 판단하려면 더 강한 target-conditioned baseline과 새 회의·화자·방의 평가가 필요하다.
''')
cr=cand[(cand.target=='empty_matched_target')&(cand.fp_budget_per_minute==1)][['method','retrospective_recall_at_fp_budget','auc']]
write('03_llm_and_spatial_motivation.md',f'''# Acoustic / LLM / spatial motivation experiments

**현재 screen에서 LLM이 작은 acoustic predictor보다 낫다는 근거가 없다.** 일반적인 LLM 전체의 무효성까지 입증한 것은 아니다.

## EXP-06/07 — 후보 진단 및 문맥 대조

4회의 8분을 고정 2초 tile 240개로 나누었다. Strong baseline에서 empty-matched reference의 midpoint가 들어간 tile은 34개(43개 utterance가 일부 tile에 함께 존재); activity coverage <50% target tile은 5개다. 이는 **matched-empty 진단 ranking**이며, raw acoustic speech 존재 label이나 새 speaker discovery benchmark가 아니다.

Acoustic inputs: baseline activity fraction, 4-channel Silero VAD union, unexplained union fraction, channel disagreement, log mean power. Residual은 waveform source subtraction residual이 아니라 **활동 union 차이**다. 따라서 결과를 16채널 phase/DOA spatial evidence의 검증으로 확대할 수 없다. LLM 입력은 예측 transcript/turn/time과 선택적 acoustic summaries뿐이고 GT text/timing/identity label은 입력하지 않았다. 문맥은 15초 이전부터 해당 tile에 겹치는 predicted segment까지다. 전체 segment가 tile 이후까지 이어질 수 있어 offline analysis이며 online latency 주장이 아니다.

Acoustic learned predictor는 StandardScaler + balanced logistic regression C=1, leave-one-meeting-out 4fold. LLM은 로컬 next-token YES/NO conditional likelihood로 re-listen priority를 점수화한다. 이 점수는 calibrated probability가 아니며 transcript를 생성하지 않는다. 실행 모델별 prompt, token, time은 `results/llm*`에 보존한다. Qwen2.5-3B-Instruct는 로컬에서 이미 보유한 공개 checkpoint로 실행했으며 최신 최강 LLM의 대리물이 아니다. 추가 Qwen3 결과는 실행 완료된 경우에만 표에 들어간다.

{table(cr.round(5))}

공정한 동일 false-alarm cap 비교는 **retrospective ROC operating point**다. Test label을 threshold 선택에 사용한 이 숫자를 deployable operating performance로 보고하지 않는다. 학습 회의에서만 threshold를 정한 방법의 실제 held-out false-alarm/recall은 [candidate_calibrated_thresholds.csv](../results/candidate_calibrated_thresholds.csv)에 별도로 있다. Learned predictor의 deployed threshold에는 nested calibration이 추가로 필요해 해당 주장을 하지 않았다.

Negative controls: 같은 문맥의 utterance text shuffle, 다른 회의 문맥, 가짜 acknowledgement 삽입을 실제 실행했다. Natural silence와 short-utterance가 포함되어 있지만 human-labelled “semantically plausible silence” 또는 새 hallucinated audio corpus를 구축한 것은 아니다. 모델의 정답률과 semantics gap만으로 음성 존재를 판단할 수 없다. False discoveries는 이 screen에서는 false positive **tile**이며 false speaker births가 아니다. Incremental recovered utterances는 ranking만으로 측정되지 않는다.

추론 비용 원자료: [candidate_inference_cost.json](../results/candidate_inference_cost.json). 모든 4-channel VAD 비용은 약 {cost['acoustic_vad_seconds']:.3f}초. LLM branch는 acoustic feature 비용과 자신의 inference 비용을 모두 내야 한다. Tokenization과 GPU synchronization을 포함했다. 문자열·chat-template 생성 시간은 별도 계측하지 않아 이 LLM timing은 전체 end-to-end 비용의 하한이며, one-time load는 metadata에 별도 기록했다. 무료 로컬 inference만 사용했다.

![Candidate recall](../plots/candidate_recall_comparison.png)
![False discovery vs recall](../plots/candidate_false_discovery_recall.png)

## EXP-02/08 — nominal 공간 모델 screen

Level A: 제조사 nominal 4×4 42 mm microphones, z=0, source radius 30 cm, 두 source의 각도차 36/72/108/144/180°. 동일 5 source pairs를 모든 각도에 사용했다(25 mixtures). Headset excerpt는 완전 무잡음 clean speech가 아니며 residual leakage 가능성을 보존했다. 동일 RMS source, exact 1/r spherical propagation, fractional delay, 낮은 additive Gaussian noise, **반사·잔향 없음**. 입력과 평가 reference는 target microphone-0 image다.

Single channel, far-DAS16, near-DAS16, near-DAS4 corners, target와 interferer 모두 정답 steering을 쓰는 oracle LCMV16을 실제 실행했다. 마지막 방법을 deployable MVDR나 learned separation으로 부르지 않는다. Target-reference WER에서 interferer의 단어는 오류다; speaker-attributed full-conversation WER가 아니다. 이 실험에서 near-field 알고리즘의 실제 UMA 우위를 확정할 수 없다.

![Nominal separation](../plots/nominal_angular_separation.png)
![Nominal ASR](../plots/nominal_angle_vs_asr.png)

EXP-08의 실제 회의 채널 제어는 다음 보고서의 raw energy1 / GSS energy2 / static GSS4 action bank다. UMA static16 vs dynamicK의 강한 physical speech baseline 결과와는 구별한다. 새 speaker가 알려지지 않은 상태의 extraction은 이 bank에서 실행하지 않았다.

Novelty implication: 소규모 predictor를 넘는 LLM 고유 이득은 미확인이다. 공간 필터링 자체의 이득과 동적 제어가 정적 강한 baseline을 이기는지는 별개의 가설이다. 실제 각도 mapping이 없는 상태에서 DOA error 그래프를 만들지 않았다.
''')
ct=ctrl[ctrl.extra_budget_fraction==1][['policy','recovered','harmed','net','cpwer','cost_seconds','budget_valid']]
write('04_joint_optimization_results.md',f'''# Joint spatial–neural control — executed screening result

**이 action bank와 학습 정책에서는 joint controller의 우월성을 입증하지 못했다.** 이를 새로운 co-optimization algorithm의 성공으로 보고하지 않는다.

## EXP-08/09/10 — 실제 실행 조건

Level C ICSI 4회의/8분, strong baseline이 출력한 204개 predicted segments. GT 시간으로 crop하지 않았다. Spatial axis: highest-energy raw channel 1개, highest-energy 2개를 고르는 GSS, static all4 GSS. Neural axis: 같은 Whisper large-v3-turbo beam1 또는 beam5. 이는 좁은 decoding-control screen이며 큰/작은 서로 다른 ASR, TSE, re-segmentation, 16채널의 전체 action space가 아니다. Energy selection은 target-specific SNR이 아니므로 interferer를 고를 수 있다.

All4+beam5는 기존 baseline과 동일해 keep이 0 추가 비용으로 우선한다. 나머지 5개 action은 실제 재실행하고 waveform/ASR 비용을 기록했다. 예측 feature는 segment duration, ASR logprob/no-speech, word density, predicted overlap, energy statistics뿐이다. 각 action이 전체 scene transcript를 바꿨을 때의 marginal recovery/harm은 **평가기에서만** 계산하여 training labels로 썼다.

Policy: StandardScaler + Ridge(alpha=10), leave-one-meeting-out 4fold. 목적 label은 recovered−2×harmed. B1은 spatial만, B2는 beam만, B3는 개별 spatial effect와 AI effect의 합, B4는 spatial–AI pair별 value 직접 추정이다. 같은 features와 folds를 사용했다. B3_independent는 개별 효과의 합을 예산 scheduler에서 비교하는 factorized baseline이다. 더 엄격한 B3_separate_choice도 실행했다: spatial axis와 AI axis 각각에서 먼저 최대 이득 행동을 독립 선택한 뒤 결합하며, scheduler는 그 조합을 바꾸지 않는다. B4는 interaction을 표현할 수 있지만 model capacity 차이가 남는다. 이 단순 회귀를 새 알고리즘이라 주장하지 않는다.

## +100% 추가 baseline runtime cap 결과

{table(ct.round(5))}

전체 0/+10/+25/+50/+100%는 [control_comparison.csv](../results/control_comparison.csv), 선택 행동과 추정/실제 비용은 [control_traces.json](../results/control_traces.json)에 있다. 비교는 동일 upper budget cap이며 양의 predicted value가 없으면 남은 예산을 쓰지 않는다. 따라서 실제 spent가 같다는 뜻은 아니다. B5는 GT로 local marginal utility를 알고 고르는 **heuristic oracle**이며 action 상호작용을 고려한 exact budgeted optimum/upper bound가 아니다. 앞 보고서의 GT-timed 117 oracle과 분모 및 정보 조건이 다르다.

정책은 test action의 future runtime으로 rank하지 않고 train meetings의 보수적 cost profile을 사용한다. 선택 후 실제 action runtime을 합산하여 meeting별 cap 위반을 검증했다. 위반 row는 `budget_valid=false`로 표시하고 fixed-budget 비교에서 제외한다. 전체 action bank 생성 비용은 oracle label 구축의 offline 비용이며 deployment overhead로 숨겨 넣거나 0으로 간주하지 않는다. 배포 trace에는 feature/policy time과 선택한 spatial/ASR runtime을 포함한다. 이 정책에는 LLM이 없으므로 LLM 비용은 0이며, 별도 LLM 실험이 무료라는 뜻은 아니다. B4_confidence_accept에는 추가 confidence 비교 비용을 포함한다.

이것은 **실제로 측정한 action runtime의 trace replay**다. Live scheduler wall-clock, enqueue/network delay, online p95/p99, CUDA allocator peak 통합 측정은 아니다. CSV의 p95/p99는 selected action runtime 분포다. CPU/GPU 주요 inference는 순차 실행했지만 clock state/caching 변동이 남는다. CUDA kernel FLOPs와 GPU energy를 동일 비용 단위로 검증한 것은 아니다.

## EXP-11/12/13의 해석

Joint policy와 random/confidence의 harmed utterances가 실제로 발생했다. 현 단계에서는 acceptance와 abstention이 우선 연구 대상이다. B4_confidence_accept는 같은 ASR의 logprob이 낮아지지 않고 no-speech probability가 높아지지 않을 때만 교체한다. 추가 비용을 이미 사용한 뒤 기각하므로 비용을 회수하지 않는다. +100%에서 1건 복구/2건 손상으로 순이득은 −1이었다. 이는 같은 모델의 confidence 대조이며 독립 음향 검증이 아니다. 독립 acoustic verifier, READ와의 직접 비교, LLM verifier, false-speaker rejection은 아직 실행되지 않았다. 기존 speaker ID만 처리하므로 이 bank의 new-speaker additions=0은 구조상 결과이며 unknown-speaker 안전성을 검증하지 않는다.

Budget sweep은 수행했으나 작은 bank/4회 cross-fit으로 의미 있는 개선을 입증하지 못했다. Worst-speaker WER는 CSV에 진단값으로 저장했지만 worst-speaker allocation policy나 rare/late-speaker controlled experiments는 실행하지 않았다. 평균과 최악 성능 중 어느 것을 우선할지 새 모델 학습을 하기 전에 유효한 recovery utility가 필요하다.

![Budget versus recovery](../plots/budget_vs_recovery.png)
![Recovery versus damage](../plots/recovery_vs_damage.png)

Alternative explanations: 4회의 학습 표본 부족, confidence calibration 실패, source/segment 간 utility 상호작용, coarse five-action bank, beam search가 지배적 AI 차이를 만들지 못함, energy selection의 interferer bias. 이 결과로 모든 joint control을 불가능하다고 결론내릴 수 없지만 **현재 구현의 novelty/성능 개선 주장은 기각**한다.
''')
print('reports 00,02,03,04 written from results')
