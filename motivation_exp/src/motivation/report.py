"""Generate deliverables from completed measurements; never invent missing values."""
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,dump,provenance

def mdtable(df):
    def fmt(x):return f'{x:.4f}' if isinstance(x,(float,np.floating)) else str(x)
    return '| '+' | '.join(map(str,df.columns))+' |\n|'+'|'.join(['---']*len(df.columns))+'|\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))

def main():
    summary=json.loads((ROOT/'results/summary.json').read_text());u=pd.read_csv(ROOT/'results/utterances.csv');sc=pd.read_csv(ROOT/'results/scenes.csv');sp=pd.read_csv(ROOT/'results/speakers.csv')
    ac=pd.read_csv(ROOT/'results/actions.csv');budget=pd.read_csv(ROOT/'results/budget.csv');db=pd.read_csv(ROOT/'results/deployable_budget.csv')
    pred=json.loads((ROOT/'results/recoverability_prediction_metrics.json').read_text())
    fact=pd.read_csv(ROOT/'results/factorial.csv') if (ROOT/'results/factorial.csv').exists() else pd.DataFrame()
    physical=pd.read_csv(ROOT/'results/physical_actions.csv') if (ROOT/'results/physical_actions.csv').exists() else pd.DataFrame()
    env=json.loads((ROOT/'results/audit/environment.json').read_text());matched=json.loads((ROOT/'results/audit/playback_matched.json').read_text())
    capture=json.loads((ROOT/'results/audit/capture_validity.json').read_text())
    compared=sc.pivot(index='scene',columns='method',values='cpwer');diff=(compared.gss-compared.raw).values
    rng=np.random.default_rng(2026);ci=np.quantile(rng.choice(diff,(10000,len(diff)),replace=True).mean(1),[.025,.975])
    dur=u.groupby(pd.cut(u.duration,[0,.5,1,2,5,100]),observed=True).agg(utterances=('id','size'),vad_recall=('detected','mean'),empty_transcript=('baseline_empty','mean')).reset_index()
    utterance_perf=pd.DataFrame([dict(condition=k,success=int(u[k].sum()),total=len(u)) for k in ['baseline_success','o1_success','o2_success','o3_success']])
    policy=db[db.ratio.isin([1,1.1,1.25,1.5])].groupby(['ratio','policy'])[['cpwer','recovered','harmed']].mean().reset_index()
    ftab=fact.groupby('cell')[['cpwer','der']].mean().reset_index() if len(fact) else pd.DataFrame()
    st=ROOT/'reports';st.mkdir(exist_ok=True)
    (st/'environment_audit.md').write_text(f'''# Environment audit — 2026-11-05

## Completed and verified

- 작업 디렉터리 `{ROOT}`는 시작 시 비어 있었다. 상위 Git HEAD: `{env['git_head']}`. 기존 변경·삭제가 많아 상위 파일은 수정하지 않았다. 새 소스와 결과의 hash를 함께 보존한다.
- 기존 `../uma-channel-manipulation/uma_recorder/capture.py`, `alsa.py`, `audio.py`의 캡처·sample 검증을 재사용했다. `../play_10_speakers.py`의 USB sink discovery와 USB 경로 정렬도 재사용했다. 기존 playback은 sample 동기화를 보장하지 않는다고 스스로 명시한다.
- AMD Ryzen 7 9800X3D, 8 cores/16 threads, RAM 약 60 GiB, RTX 5080 약 16 GiB, driver 580.178.04. PyTorch 2.14.1+cu130의 sm_120 지원과 실제 CUDA inference 확인. 초기 여유 디스크 약 87 GB.
- UMA16v2 `hw:CARD=UMA16v2,DEV=0`, USB UAC2 capture endpoint: S32_LE, 16ch, advertised 24 significant bits, 16 kHz 지원. PipeWire 기본 source는 48 kHz였으므로 실험 캡처는 direct ALSA 16 kHz를 사용했다.
- 최초 mixer에서 활성 채널은 **3, 5, 12, 14**뿐이었다. 각 검증 시 16개 채널을 0 dB로 활성화하고 이전 mixer 값을 복원했다. output mixer는 변경하지 않았다.
- 최초 10초 캡처: **{capture['frames']} frames × {capture['channels']} channels @ {capture['sample_rate']} Hz**, clipping 0, 완전 동일한 채널 쌍 0. 기존 recorder의 PCM hash와 mono deinterleave sample 일치 확인. `results/hardware/*/metadata.json`, `capture.log`, `report.txt`에 원본이 있다.
- USB Jieli UACDemoV1.0 **10개**가 각각 ALSA card와 PipeWire sink로 인식된다. 각 장치는 48 kHz, stereo S16_LE만 advertise한다. 같은 serial 문자열이 반복되므로 USB bus path로 식별한다. UMA와 playback의 sample rates는 서로 다르며 녹음 중 resampling은 하지 않았다.
- 동일 WAV의 paired 대조에서 **개별 출력 10/10**, **10개 동시 출력 3/10**의 probe가 음향적으로 검출됐다. 검출된 동시 장치는 0-based { [r['device'] for r in matched['rows'] if r['concurrent']==10 and r['detected']] }. 모든 출력 명령은 정상 종료. 이는 OS device enumeration과 실제 독립 음향 출력의 차이를 보여준다. 원인을 USB bandwidth 하나로 단정하지 않는다.
- 사용자 배치: UMA 중앙, 10개 스피커가 아주 가까이 모인 대략적인 원형, 공용 연구실 테이블. 거리·각도는 미측정. 검증된 sequential speech replay는 rotation 0, 3의 두 source-device mapping에서 각 10발화의 marker를 통과했다.

## Partially tested / constraints

- 단일 USB endpoint의 interleaved frames와 파일 분리 보존은 확인했다. 물리 마이크 번호→보드 좌표 대응, 채널별 전자/음향 phase calibration은 미검증이다. 공개 4×4 42 mm 좌표는 Level A 시뮬레이션에서만 사용한다.
- 최대 수분 길이 캡처만 실행했다. 시간 단위 안정성, 실제 USB packet loss 부재, 장시간 oscillator drift는 입증하지 않았다. WAV 샘플 개수만으로 이를 입증하지 않는다.
- 보정 offset은 host buffering + acoustic propagation을 포함한다. 4-marker 보정은 앞 3개 fit, 마지막 1개 holdout; 실패한 장치의 drift 추정값은 결과로 채택하지 않는다. Speech replay는 2-marker fit이므로 잔여 오차를 독립 검증한 것으로 취급하지 않는다.
- ALSA에는 채널별 `Mic Capture Volume` −127…0 dB와 mute가 노출된다. [제조사 매뉴얼](https://www.minidsp.com/images/documents/UMA-16%20v2%20User%20Manual.pdf)은 digital MEMS/PDM→PCM 구조를 설명한다. **채널별 아날로그 preamp gain 제어는 확인되지 않았다.** USB attenuation, 소프트웨어 digital gain, beamforming weight를 구별한다. 광고된 24 bits와 실제 하위 byte 패턴이 다르므로 32-bit WAV를 32-bit ADC 정밀도로 해석하지 않는다.
- 기존 ICSI 약 40 GB, AMI subset 약 847 MB. ICSI download log는 1,001개 중 1,000개 완료, Bdb001/chanE.sph 누락. 이번 회의에는 영향 없음. 자연 10화자 회의는 있지만 10명 모두의 clean source는 없다.
- 설치·실행: Silero VAD, SpeechBrain ECAPA + spectral clustering, public GSS 및 WPE, Whisper large-v3-turbo CT2. 전체 TS-SEP/CHiME challenge recipe, overlap-aware diarization, neural TSE는 실행하지 않았다. [문헌/availability 표](literature_review.md) 참조.

## Blocked

현재 연결에서 **10개 상시 출력 스트림을 사용하는 유효한 physical overlap scene**. 같은 WAV 대조 결과 때문에 해당 자료를 10화자 speech recovery 지표로 평가하지 않았다. 다음 물리 작업은 일부 USB 스피커를 다른 host USB controller/root bus로 분산 연결하고 동일 대조를 재실행하는 것이다. 사용자 손으로 연결 변경이 필요하다. 이 조치가 문제를 해결한다는 보장은 아직 없다.

## Reproducibility

`results/audit/environment.json`, `artifact_hashes.json`, `physical_layout.json`, `playback_matched.json`, `playback_scaling.json`에 원본 증거. Python/패키지 snapshot은 `requirements.lock.txt`. 실행 방법은 [README](../README.md). 외부 유료 API·cloud compute·대규모 학습은 사용하지 않았다.
''')
    (st/'motivation_experiments.md').write_text(f'''# Motivation experiments — 실제 실행된 exploratory screen

## 1. Research Questions

H1 화자별 실패 집중, H2 추가 처리로 복구 가능, H3 같은 예산의 선택적 처리 우위를 각각 검증한다. 높은 평균 정확도에서의 불균형은 이번 baseline의 평균 오류가 충분히 낮지 않아 입증하지 못했다. Level A/B/C 결과를 분리한다.

## 2. Experimental Setup

Level C: ICSI 4개 실제 회의, 8×120초, **419발화 / 2,966 reference words**, 구간당 3–9명. 원본 10명 회의 Buw001의 일부도 포함되지만 10명 모두가 해당 120초 안에서 발화하지는 않는다. 모든 구간 exploratory. 4회의 room은 동일 ICSI 환경이므로 4개의 독립 room으로 세지 않는다.

Level A: 10명의 annotation상 isolated headset 발화를 조합, 2/4/6/8/10명 × 2 seeds × 2 overlap parameters = 20 scenes, 3,000 signal-processing rows, prespecified 96 ASR evaluations. 자연 문맥은 보존되지 않는다. seed 29와 image-source reflections가 결합되어 room 효과를 분리할 수 없다.

Level B: 매우 가까운 원형 배치, 16ch 실제 캡처. 동일-WAV individual/concurrent 대조 및 10-source sequential replay 두 mapping. 상시 10-stream replay는 validity 실패. synthetic isolated replay를 자연 10명 회의로 주장하지 않는다.

평가 규칙·Oracle 경계·matching·bootstrap은 [metric_protocol](metric_protocol.md), 소스 실행 방법은 [README](../README.md). 관찰되지 않은 STOI/PESQ, 온라인 end-to-end latency, 실제 ADC clock gain 등을 채워 넣지 않았다.

## 3. Baselines

실행: raw table mic + Silero/ECAPA spectral diarization + Whisper; 4-table-mic cACGMM GSS(20+1 iterations, ±10s context) + 같은 ASR; WPE+GSS를 사용한 2×2 oracle intervention; mic K=1/2/4/8/12/16 fixed/random/energy/oracle-SNR subset + oracle-geometry delay-and-sum; 동일 모델 local re-decoding; predicted candidates에서 max-energy raw-channel fallback; conditional budget Oracle.

초기 AHC pilot은 과도한 speaker fragmentation을 보여 정식 결과에서 제외하고 `results/pilot_ahc/`에 보존했다. 이후 SpeechBrain 공식 spectral clustering을 고정 설정으로 사용했다. 이 선택도 exploratory이므로 test 성능으로 주장하지 않는다. 표준 구성요소를 실행했지만 전체 2026 SOTA DASR의 재현은 아니다.

Scene-macro cpWER raw **{summary['cpwer_by_method']['raw']:.2%}**, GSS **{summary['cpwer_by_method']['gss']:.2%}**. Paired 차이 **{diff.mean():+.2%}**, scene bootstrap 95% CI [{ci[0]:+.2%}, {ci[1]:+.2%}]. CI가 0을 포함하므로 이 작은 표본에서 GSS의 평균 우위를 확정하지 않는다. cpWER는 unmatched hypothesis streams의 insertions까지 포함한다.

## 4. Failure Characterization

VAD miss **{summary['vad_misses']}/419**, matching 후 empty transcript **{summary['baseline_empty']}/419**. 두 개는 다른 사건이다. Speaker attribution·separation·ASR 원인을 관찰만으로 강제 분리하지 않고 ambiguous category를 남겼다. DER/JER/estimated-speaker count는 `results/scenes.csv`, speaker별 word 수·WER는 `results/speakers.csv`에 있다.

{mdtable(dur)}

짧은 발화는 이 표본에서 누락이 많지만 발화량·overlap·위치·speaker가 통제된 causal 효과는 아니다. `plots/01_speaker_count_missed.png`는 자연 데이터의 관찰 strata이며 controlled speaker-count scaling이 아니다. [화자 분포](../plots/02_speaker_wer.png), [overlap](../plots/03_overlap_missed.png), [오류 taxonomy](../plots/07_failure_types.png), [평균/최악](../plots/11_average_worst.png).

## 5. Dynamic Microphone Processing Analysis

Level A scalar digital gain×2의 SI-SDR 변화 최대 {summary['digital_gain_max_sisdr_delta']:.3g} dB: 수치 정밀도 수준. 독립적인 spatial recovery 수단으로 scalar gain을 주장할 근거가 없다. 96개 ASR subset은 K별 16개 발화로 작고 nested samples다. `results/synthetic.csv`에서 K=1 평균 WER 0.410714, K≥2는 0.285714로 동일했다. 이 결과만으로 모든 환경의 channel selection이 불필요하다고 결론내리지 않는다.

Signal quality는 K·subset에 따라 변하지만 ASR 이득과 동일하지 않다. Selection runtime과 DS runtime을 따로 기록했다. 실제 GCC-aligned sequential replay 결과는 `results/physical_actions.csv`에 있는 경우에만 보고한다. Spatial identifiability는 동일 위치/작은 각도에서의 oracle-geometry DS sanity check로 `results/spatial_limits.csv`에 저장했다. 실제 UMA 보드 좌표·room을 검증한 한계 실험은 아니다.

**이 결론의 반례도 보존했다.** 실제 ICSI의 분산된 4개 table microphones에서는 같은 oracle interval 기준 fixed ch0/1/2/3 성공수가 179/178/168/187이고, 발화별 oracle channel 선택은 229/419이다. 즉 평가 데이터에서 사후 선택한 best fixed channel 대비도 42발화 headroom이 있다. Compact UMA simulation의 작은 K headroom을 분산 microphone 환경까지 일반화해서는 안 된다. Oracle channel의 4회 ASR 탐색 비용은 무료가 아니다. `channel_oracle_summary.json`, `channel_confidence_rerank.csv`를 함께 본다.

Level B sequential replay는 20 source-device pairs, 420 실제 ASR actions를 측정했다. 단순 GCC-DS의 microphone count가 커질수록 ASR가 단조 개선되지 않았다. `physical_actions.csv`의 best channel은 test-set 사후 선택이며 deployable selector가 아니다. 이 조건은 overlap가 없어 multi-speaker spatial separation의 충분한 반증도 아니다.

**Source-only 대조:** 10개 재생 원본을 직접 ASR에 넣은 평균 WER는 23.72%, 성공 6/10이다. Synthetic ASR subset의 두 원본 평균 WER는 28.57%로 K≥2 결과와 같다. 따라서 flat-K 결과는 추가 microphone 이득을 식별하기에 충분히 어려운 acoustic screen이 아니었을 가능성이 크다. Source-only 결과는 측정된 비교점이며 이론적 성능 상한이 아니다. 실제 물리 데이터의 best fixed mic가 source-only보다 낮은 WER를 보이는 경우도 있다. 이 negative control은 “channel selection 불필요” 결론의 강도를 낮춘다.

## 6. Oracle Recovery Analysis

성공은 reference WER≤20%. O1은 실패한 정확한 구간만 알고 ch0 재인식, O2는 모든 정답 화자 활동으로 GSS, O3는 baseline을 포함한 유한 action 집합에서 정답 WER 최소 선택이다. O1/O2는 원래 성공한 발화를 유지한다. 개선 gap은 action family 차이도 포함하므로 순수 causal contribution으로 해석하지 않는다.

{mdtable(utterance_perf)}

기존 실패 **{summary['baseline_failed_utterances']}개** 중 O1/O2/O3 복구는 **{summary['recoveries']['gain_o1']} / {summary['recoveries']['gain_o2']} / {summary['recoveries']['gain_o3']}개**. O3는 empty transcript {summary['baseline_empty']}개 중 **{summary['recovered_from_empty']}개**를 성공으로 바꾼다. 실패 기준 recovery CI는 `results/summary.json`에 별도 저장했다.

조건을 더 맞춘 비교: oracle interval ch0 ASR 성공 **179/419**, oracle speaker GSS 성공 **196/419**. GSS가 성공으로 바꾼 36개와 실패로 바꾼 19개를 모두 보존했다. 단순 평균 +17개만 보여 주면 손상을 숨긴다.

동일한 WPE+GSS+ASR backend의 2×2 실험 결과(완료 파일 기준):

{mdtable(ftab) if len(ftab) else '아직 완료된 factorial 수치 없음.'}

`oracle_vad`는 union 활동만 제공하고 speaker 추정은 유지한다. `oracle_speaker`는 정답 speaker intervals를 predicted VAD와 교차시킨다. `oracle_both`는 둘 다 제공한다. VAD oracle의 효과가 scene마다 달라 segmentation이 embedding clustering을 바꾸는 상호작용을 고려해야 한다. [Oracle plot](../plots/09_oracle_recovery.png), [factorial](../plots/15_oracle_factorial.png).

8 scenes의 paired reduction bootstrap은 `factorial_paired_ci.csv`에 있다. Speaker 정보를 고치는 개입의 평균 cpWER 감소는 약 17.93 percentage points, scene-bootstrap 95% CI 약 [10.18, 25.62] pp였다. VAD만 고치는 평균 감소의 CI는 0을 포함한다. 이는 현재 baseline의 speaker 정보 개선을 우선 검증할 근거지만, 최신 overlap-aware 모델에도 동일하다는 증거는 아니다.

## 7. Budget-Aware Processing Analysis

전체 action table 구축에 추가로 측정한 inference는 **{summary['action_exploration_seconds']:.2f}초**이다. 이것을 실제 정책이 무료로 얻는 정보로 간주하지 않는다. O4는 발화당 가장 저렴한 성공 action을 선택하고 비용순 정렬하는 binary-recovery 최적해이며, 무제한 O3와 다른 조건이다.

`results/budget.csv`: oracle candidates/GT speaker GSS 조건에서 uniform-order, random, confidence, oracle-overlap, out-of-fold failure/recoverability predictors, budget Oracle를 비교. 선택한 policy를 실제 deployed discovery라고 주장하지 않는다. [조건부 budget plot](../plots/10_compute_recovery.png).

`results/deployable_budget.csv`: **GT 없는 predicted segments**만 대상으로 confidence/energy/random/chronological 순서로 raw fallback을 실행한다. 실제 측정한 action time trace로 deadline까지 완료된 작업만 반영하고 미완료 비용도 기록한다. 학습된 action controller가 아니라 한 가지 fallback에 대한 negative control이다. 다음 표의 recovered/harmed는 scene당 평균이며 random은 30 seeds다.

{mdtable(policy)}

모든 candidate에 fallback하면 전체 **{int(summary['deployable_all_fallback']['recovered'])}개 복구 / {int(summary['deployable_all_fallback']['harmed'])}개 손상**이다. 저예산에서 confidence가 항상 chronological/random을 이긴다는 증거는 없다. 따라서 H3 일반 가설을 지지한다고 할 수 없다.

Feature logistic model, leave-one-meeting-out, hyperparameter search 없음: failure-risk AUC {pred['risk']['roc_auc']:.3f}, recoverability AUC {pred['recoverable']['roc_auc']:.3f}, harm AUC {pred['harm']['roc_auc']:.3f}. Confidence만 사용한 risk/recoverability AUC는 {pred['confidence_only']['risk']['roc_auc']:.3f}/{pred['confidence_only']['recoverable']['roc_auc']:.3f}. 회의 간 같은 화자가 재등장할 수 있고 oracle 후보라는 한계가 있다. 좋은 failure ranking을 좋은 benefit ranking으로 간주할 수 없다.

## 8. Negative Results

1. 10개 USB 출력이 보인다는 사실만으로 10개 독립 음원이 실제 재생되지 않았다. 동일 WAV 대조를 통과하기 전 관련 speech 누락 결과는 폐기해야 한다.
2. GSS는 19개 성공 발화를 손상시켰다. 전체 raw fallback도 복구와 손상이 대부분 상쇄됐다.
3. 이 표본에서 K≥2의 제한된 synthetic ASR 점수는 동일했다. 복잡한 dynamic selection 학습을 시작할 근거가 부족하다.
4. 작은 feature model의 harm AUC는 0.5 미만이다. 손상 방지 가능성을 입증하지 못했다.
5. full-system 평균 cpWER가 높고 strong overlap-aware diarizer를 실행하지 않아 “평균은 이미 좋지만 minority만 심각하다”는 H1의 강한 형태를 입증하지 못했다.

6. 매우 짧게 잘라 재인식한 일부 입력에서 숫자 반복 등 비현실적으로 긴 transcript가 생성됐다. 이 현상은 채널 차이의 평균 WER를 크게 왜곡할 수 있다. 원본 출력과 bounded-decoding 후속 대조를 `decoder_control.json`에 보존하고, success rate와 원래 WER를 모두 남긴다. Acoustic recovery 효과와 decoder instability를 구별해야 한다.

156개 ≤1초 발화에 동일 ch0 입력과 bounded decoding(no-repeat 3-gram, max 32 tokens)만 적용한 추가 대조에서는 성공수가 57→58, 손상 0이었다. 최고 WER는 111→9로 줄어 극단값은 크게 완화됐지만 binary recovery headroom 대부분을 설명하지 못했다. 이 설정은 오류를 보고 추가한 탐색 대조이며 final-test 성능이 아니다.

## 9. Key Observations

Oracle timing/speaker 정보를 주면 분명한 empirical headroom이 있으나, 현재 deployable candidate set에서의 단순 fallback은 매우 제한적이다. 이 둘을 섞으면 recovery controller의 가치를 과장하게 된다. Short turns, missing candidates, attribution, enhancement harm을 분리하는 다음 실험이 channel policy 학습보다 우선이다.

## 10. Research Opportunities

세 후보의 prior work·algorithmic requirement·risk는 [novelty_discovery](novelty_discovery.md)에 정리한다. 기존 기술 조합이나 장비 calibration 자체를 새 알고리즘으로 포장하지 않는다.

## 11. Limitations and Threats to Validity

4 meetings, 8 windows, 독립 화자·room 반복 부족. Current clips는 model/config debugging에 사용하여 final test로 재사용 불가. Approximate English normalization, 경계 발화 제외, reference speaker matching, 단어 timestamp 오차. GSS no-WPE baseline과 WPE factorial은 별도 비교. 녹음·CPU 작업과 GPU 실행이 함께 있었으며 단회 latency는 wall-clock jitter가 있다. 일부 초기 kernel compilation/모델 cache 비용이 첫 action에 포함될 수 있다. Resource monitor는 GPU utilization/VRAM sampling이지 GPU kernel-time 계측이 아니다. SI-SDR는 simulated microphone-domain reference에만 사용했다. 현실 synthetic/replay는 원래 문맥을 잃는다.

## 12. Recommended Next Research Direction

**최종 연구 방향 확정은 보류한다.** 현재 가장 먼저 검증할 문제는 “시스템이 후보로 생성하지 못한 짧은/누락 화자 발화를 찾아, 복구 이득과 손상을 함께 예측할 수 있는가”이다. TS-SEP 또는 강한 overlap-aware diarization+GSS baseline을 새 held-out meetings에 고정 적용하고, 후보 discovery만 교체한 paired 실험으로 원래 headroom이 남는지 확인한다. 이 결과에 따라 Open-Speaker Discovery(C)와 Failure-Aware Reprocessing(B)를 선택한다. 독립적인 dynamic microphone selection(A)을 우선 과제로 확정할 근거는 없다.
''')
    novelty=f'''# Novelty discovery — 잠정 후보, 신규성 확정 아님

## 1. 기존 연구가 이미 해결한 문제

DABse의 target-SNR channel selection + MVDR, PickNet의 framewise microphone switching, TS-SEP의 speaker-conditioned joint diarization/separation, CHiME/GSS의 guided extraction, PATSE의 DOA-conditioned target streams, MC-LExt의 enrollment conditioning, SIMA의 selective ASR invocation, 2026 multi-step TSE의 iterative candidate selection이 존재한다. Enhancement가 ASR를 해칠 수 있다는 사실도 2024 processing-distortion 연구에 선행한다. 정확한 1차 링크·연도·가용성은 [literature_review](literature_review.md). 이들을 단순 연결하는 것은 engineering contribution이다.

## 2. 실험에서 실제 관찰한 현상

- 419개 자연 회의 발화 중 VAD miss 74, matched transcript empty 158. [짧은 발화](../plots/04_duration_detection.png)와 [speaker별 분포](../plots/02_speaker_wer.png)는 aggregate WER만으로 숨겨지는 오류를 보여 준다. 하지만 낮은 전체 WER에서 minority degradation만 남는 bottleneck은 입증하지 않았다.
- 유한 action Oracle는 baseline 실패 320개 중 {summary['recoveries']['gain_o3']}개를 성공으로 복구했다. [Oracle](../plots/09_oracle_recovery.png). 이 headroom은 GT timing/speaker/action에 조건화되어 있다.
- 같은 oracle timing에서 GSS가 36개 성공 복구, 19개 성공 손상. [방법 비교](../plots/08_recovery_methods.png). 모든 추가 처리가 이익이라는 가설은 반박됐다.
- Predicted candidates에서 모든 raw fallback을 적용하면 15개 복구, 13개 손상. [deployable budget](../plots/14_deployable_budget.png). GT 후보 upper bound와 현 시스템에 실제 추가 가능한 recovery 이득은 크게 다르다.
- Confidence의 failure AUC {pred['confidence_only']['risk']['roc_auc']:.3f}와 recoverability AUC {pred['confidence_only']['recoverable']['roc_auc']:.3f}가 다르다. 소규모 feature predictor의 recoverability AUC {pred['recoverable']['roc_auc']:.3f}는 후속검증할 단서지만, harm AUC {pred['harm']['roc_auc']:.3f}는 실패다.
- 동일 source waveform의 개별/동시 재생에서 10/10 대 3/10 출력만 검출. 이것은 우선 해결할 실험 validity 문제이며 speech model의 missed-speaker 현상으로 해석하면 안 된다.

## 3. 새로운 연구 문제 후보

### 후보 N1 — 미등록 발화 후보 생성과 검증을 함께 하는 복구

- **Problem definition:** diarization/ASR가 출력하지 않은 시간·화자 후보를 residual spatial evidence로 생성하고, 추가 연산 후 음성·화자·어휘 evidence가 일관될 때만 채택한다. 시스템에 존재하지 않는 speaker ID를 입력으로 요구하지 않아야 한다.
- **Why it matters:** existing-candidate reprocessing은 완전히 빠진 candidate에 자원을 줄 수 없다.
- **Closest prior work:** TS-SEP, GSS refinement, PATSE, MC-LExt, open-set diarization. 앞 네 논문은 확인했지만 open-set 전체 최신 문헌의 중복 위험은 추가 검토가 필요하다.
- **Difference:** candidate birth/death, 검증과 reject, resource budget을 공동 정의하는지 입증해야 한다. 단순 DOA scan 또는 speaker-conditioned separation은 차별점이 아니다.
- **Evidence:** VAD/empty 후보 누락과 Oracle 대비 deployable fallback의 작은 이득. 다만 residual 기반 discovery 자체는 구현·입증하지 않았다. `factorial.csv`의 GT activity/identity 개입을 다음 실험 설계에 사용한다.
- **Expected technical contribution:** calibrated open-speaker hypothesis process와 optional extraction을 결합한 알고리즘.
- **Required innovation:** 기존 speaker의 residual leakage와 새 speaker 증거를 구별하는 검정, speaker identity 유지, abstention 및 latency-bound candidate queue.
- **Evaluation:** 강한 overlap-aware baseline, unseen speakers/rooms, rare/late/short/overlap별 recall와 false candidate rate, recovered utterances와 hallucination, 같은 총 compute. 최종 test는 새로 고정한다.
- **Risk:** 강한 TS-SEP/diarizer가 headroom을 없애거나 residual이 noise/leakage일 수 있다. 현재 근거는 특정 pipeline에 한정된다.

### 후보 N2 — 복구 이득과 손상을 함께 예측하는 행동 선택

- **Problem definition:** failure probability가 아니라 action별 expected improvement, damage probability, compute cost를 추정해 raw 유지/GSS/update/재인식을 선택한다.
- **Why it matters:** 실패 위험과 복구 가능성은 다른 순위이며 enhancement 손상을 방지해야 한다.
- **Closest prior work:** SIMA(2025), training-free multi-step TSE(2026), processing-distortion/OA(2024), CHiME multi-pass refinement.
- **Difference:** multi-speaker omission·speaker confusion·ASR error의 action utility와 cost를 함께 예측하고, 검증 가능한 “do no additional processing” 결정을 포함해야 한다. Confidence routing이나 iterative TSE만으로는 새롭지 않다.
- **Evidence:** 36 gains/19 harms, confidence risk/recoverability AUC 차이, feature predictor 개선 단서. 그러나 실제 GT-free fallback의 순이득은 2개에 불과해 H3 지지 근거는 약하다.
- **Expected technical contribution:** cost-conditioned counterfactual utility estimator와 uncertainty-aware action acceptance.
- **Required innovation:** success-only label이 아닌 paired action outcome 학습, calibration, room shift에서 손상 확률 제어. DNN/RL가 필요하다는 증거는 없다.
- **Evaluation:** out-of-meeting 및 out-of-speaker/room split, action budget별 net recovery, damaged utterances, expected calibration error, random/confidence/SNR/uniform 및 exact finite-action Oracle.
- **Risk:** 신뢰 가능한 harm prediction이 현재 실패했고, generic selective prediction/decision theory와의 중복 가능성이 크다. novelty 차별 검증 전에는 algorithm claim을 하지 않는다.

### 후보 N3 — 소수 발화 화자의 불확실성을 반영한 compute 배분

- **Problem definition:** 매우 적게 발화한 화자의 추정 WER를 확정값으로 사용하지 않고, 위험·복구 가능성의 불확실성을 반영해 worst-speaker objective와 global accuracy를 예산 내에서 조정한다.
- **Why it matters:** 짧은 응답 몇 개만 놓치면 화자가 완전히 사라질 수 있지만, noisy history를 무조건 우선하면 자원을 낭비한다.
- **Closest prior work:** PATSE의 activity imbalance 동기, TS-SEP, SIMA, fairness-aware scheduling/ASR literature. 마지막 분야의 최신 exhaustive survey는 미완료다.
- **Difference:** 화자별 history를 쓰는 정도가 아니라 low-support risk calibration, possible speaker births, finite-budget max-min objective의 실질적 algorithmic 기여를 입증해야 한다.
- **Evidence:** speaker WER 분포와 짧은 발화별 누락 차이. 현재 worst-speaker allocator는 실행하지 않았으므로 우수성 증거는 없다.
- **Expected technical contribution:** uncertainty-aware constrained allocation, 또는 speaker coverage regret bound가 있는 online policy.
- **Required innovation:** GT speaker 오류 이력을 쓰지 않는 deployable risk estimate, rare-speaker uncertainty 처리, latency 제약.
- **Evaluation:** speaking-time imbalance를 통제한 paired scene, speaker-device crossover, macro/micro/worst/bottom-decile metrics와 speaker support 및 CI.
- **Risk:** 불균형 대부분이 음량·overlap·짧은 길이로 설명될 수 있고, algorithm이 fairness 이름만 붙인 heuristic에 그칠 수 있다.

## 4. Novelty 우선순위

| 후보 | 중요성 | 기술 난도 | 현 실행 가능성 | 선행연구 중복 위험 | 현재 판단 |
|---|---|---|---|---|---|
| N1 후보 discovery/verification | 높음 | 높음 | 중간: 강한 diarizer 추가 필요 | 높음: PATSE/TS-SEP/open-set | 우선 반증할 문제 |
| N2 이득·손상-aware action 선택 | 중상 | 중상 | 높음: paired action table 확보 | 높음: SIMA/multi-step TSE | N1 이후 또는 조건부 대안 |
| N3 uncertainty/fairness allocation | 잠정 | 높음 | 중간 | 미검증 영역 큼 | 후순위 |

Calibration, replay scheduler, dataset loader, 기존 모델 연결은 필요한 engineering이다. 신규 알고리즘과 구별한다. Dynamic channel selection 단독 후보는 작은 ASR headroom과 강한 선행연구 때문에 현재 우선순위가 낮다.

단, “channel selection이 일반적으로 무의미하다”는 결론은 반박됐다. ICSI 4 table channels의 oracle 선택은 best fixed 187개 대비 229개 성공을 냈다. Compact array와 distributed microphones, source quality와 decode stability를 분리해야 한다. 현재 우선순위는 UMA의 제한된 근거와 novelty 중복 위험을 반영한 것이며 channel oracle gain을 부정하는 판단이 아니다.

추가 source-only ASR control에서 synthetic K≥2 결과가 사용한 원본 두 발화의 28.57% WER와 일치했다. 이는 flat-K screen의 변별력이 부족했다는 대안 설명을 지지한다. 이 자료로 dynamic selection을 기각하지 않는다. Physical 10-source 원본 평균 WER도 23.72%여서 현재 소규모 replay가 순수 공간 처리 효과에 충분히 민감한지 재설계해야 한다.

## 5. 단 하나의 최우선 방향

**연구 방향 확정은 보류하며, 최우선 결정 실험은 N1의 headroom을 강한 overlap-aware baseline에서 반증하는 것이다.** 이유는 GT timing/identity/action을 주었을 때의 개선이 predicted-candidate fallback보다 크기 때문이다. 그 차이가 약한 diarizer나 matching artifact 때문이면 N1을 기각한다. 이 조건을 통과할 때만 Open-Speaker Discovery and Recovery를 연구 방향으로 선택한다. 통과하지 못하지만 다양한 action의 net benefit이 남으면 N2로 전환한다.

## Final Research Review

**Q1 Dynamic Microphone Selection의 2026 연구 가치:** standalone novelty는 입증되지 않았다. DABse/PickNet/새 MC-TSE와의 차이를 넘어야 한다. 현재 작은 ASR screen은 K≥2에서 추가 이득을 보이지 않는다.

실제 분산 ICSI channels에서는 유한 channel Oracle headroom이 있으므로 조건부 연구 가치는 남는다. 다만 per-utterance GT selection과 4×ASR 비용을 고려하지 않은 주장은 성립하지 않는다.

**Q2 구체적 실패 상황:** 이 pipeline/표본에서는 짧은 발화와 speaker/segment 누락. Short≤0.5s의 VAD recall과 empty rate는 experiment report 참조. Overlap association은 있으나 cause와 speaker count 효과를 분리하지 못했다.

**Q3 가장 효과적인 개입:** finite-action GT upper bound는 크지만 deployable intervention 최선은 확정할 수 없다. 동일 WPE backend의 factorial이 timing/identity headroom을 정량화한다.

**Q4 가장 큰 Oracle gap:** `summary.json`의 baseline→O1/O2/O3와 `factorial.csv`를 구별해 비교한다. Matching 기반 성공수에서는 baseline→perfect localization이 100개 복구를 제공했고, all-action upper bound는 142개다. 순수 speaker identification의 인과 기여를 11개 차이만으로 단정하지 않는다.

**Q5 예산 제약이 드러낸 한계:** missing candidate는 기존 candidate queue에서 선택될 수 없다. 비용을 추가해도 raw fallback의 복구/손상이 상쇄된다. 실패 점수와 이득 점수의 순위도 다르다.

**Q6 기여 위치:** 현재 증거는 channel subset 자체보다 candidate/failure detection과 recovery acceptance를 먼저 검증하도록 한다. Scheduling의 우위는 아직 입증되지 않았다.

**Q7 가장 가까운 논문 대비 알고리즘:** N1의 residual hypothesis generation + 검증/기각 + budgeted recovery가 후보이나, PATSE/TS-SEP/open-set와의 미해결 차별 검증이 남는다. 아직 우리가 제안해 입증한 새 알고리즘은 없다.

**Q8 일반화:** 현재 ICSI real meetings와 UMA replay를 구별해 확보했지만 동일 정책의 cross-room generalization은 평가하지 않았다. 새로운 room/array, speaker-disjoint sessions, 실제 사람 대화, 정확한 source-device rotation 검증이 필요하다.

요청한 “Existing multi-speaker speech systems fail to …” 문장은 분야 전체로 일반화할 근거가 부족해 확정하지 않는다. 증거에 맞는 제한적 문장은 다음과 같다:

> The tested Silero–ECAPA–GSS–Whisper pipeline misses some short conversational utterances and speaker-attributed transcripts in the sampled ICSI windows. Oracle timing, speaker activity, and finite action selection reveal recoverable errors, while simple reprocessing of predicted candidates yields limited net gains. This motivates testing a mechanism for discovering missing candidates and accepting recovery actions only when expected benefit exceeds damage and cost; its novelty remains unverified.
'''
    (st/'novelty_discovery.md').write_text(novelty)
    # Keep every requested experiment visible, including those not executed.
    groups={
      'A':['Speaker count scaling','Speaker imbalance','Short utterances','Overlap sensitivity','Distance and level','Insertion and return','Movement','Failure taxonomy'],
      'B':['Microphone count','Speaker-specific subsets','Digital gain vs spatial filtering','Dynamic beamforming','Selection under overlap','Spatial identifiability'],
      'C':['Oracle failure localization','Oracle channel choice','Oracle VAD and diarization','Recovery methods','Failure-type recovery','Recovery-compute frontier'],
      'D':['Uniform vs selective','Speaker-error priority','Recoverability priority','Budget scaling','Online recovery','Controller ablation'],
      'E':['Invisible speaker','Enhancement harm','Selection unnecessary','Recovery prediction','Open-set detection','Cross-room','Error propagation','Uncertainty calibration']}
    partial={'A01','A02','A03','A04','A08','B01','B02','B03','B05','B06','C01','C02','C03','C04','C05','C06','D01','D03','D04','E02','E03','E04','E07','E08'}
    rows=[dict(experiment_id='AUDIT-001',hypothesis='valid recording',variables='device/config/data/model state',controls='existing code reused',estimated_cost='minutes, local CPU',priority=0,status='Completed and verified',evidence='results/audit/environment.json'),
          dict(experiment_id='HW-MATCHED',hypothesis='10 endpoints imply 10 acoustic outputs',variables='1 vs 10 streams',controls='same WAV/device, paired',estimated_cost='161 s capture plus validation',priority=0,status='Completed and verified',evidence='results/audit/playback_matched.json'),
          dict(experiment_id='LEVEL-B-OVERLAP',hypothesis='valid simultaneous replay',variables='10 USB streams',controls='matched probes',estimated_cost='requires physical diagnosis',priority=0,status='Blocked',evidence='only 3/10 detected; do not score speech')]
    for g,names in groups.items():
        for i,name in enumerate(names,1):
            key=f'{g}{i:02d}';priority=0 if key in {'A02','A08','C01','C03'} else (1 if g in 'ABC' else 2 if g=='D' else 3)
            rows.append(dict(experiment_id=f'EXP-{key}',hypothesis={'A':'H1','B':'H2','C':'H2','D':'H3','E':'exploratory'}[g],variables=name,
                controls='See metric_protocol; Level A/B/C separated',estimated_cost='screening minutes, no training' if key in partial else 'TBD after headroom decision',
                priority=priority,status='Partially tested' if key in partial else 'Planned',
                evidence='results/ + motivation_experiments.md; scope limitations explicit' if key in partial else 'not executed; no metrics'))
    pd.DataFrame(rows).to_csv(ROOT/'experiments/experiment_manifest.csv',index=False)
    names=['2-person normal','4-person normal','6-person normal','8-person normal','10-person normal','Low-volume','Distant','Short','Frequent insertion','2-speaker overlap','3-speaker overlap','Unequal speaking time','Rare participant','Position changes','Background noise','Reverberation','Similar voices','Late entrant','Sudden turn-taking','Combined challenge']
    sr=[]
    for i,name in enumerate(names,1):
        sr.append(dict(scenario_id=f'S{i:02d}',description=name,status='Partially tested' if i in {1,2,3,4,5,8,10,12,13,15,16,18,20} else 'Planned',
            evidence='Level A constructed / Level C observational; not a validated controlled physical conversation' if i in {1,2,3,4,5,8,10,12,13,15,16,18,20} else 'No numerical result'))
    pd.DataFrame(sr).to_csv(ROOT/'experiments/scenario_manifest.csv',index=False)
    cards={
      'HW-MATCHED':('OS에서 보이는 10개 출력은 실제로도 독립적으로 재생된다','동일 WAV/device, 1 stream 대 10 streams','normalized matched-filter detection','개별 10/10, 동시 3/10','장치 인식만으로 replay validity를 보장할 수 없음','bandwidth/driver/power/firmware/신호 왜곡 원인 미분리','실험 인프라 수정; 새 speech algorithm 기여 아님','USB root controller 분산 후 같은 paired 대조','results/audit/playback_matched.json'),
      'EXP-A01':('참여자가 늘면 누락이 증가한다','natural active speaker count 3–9; synthetic 2/4/6/8/10','empty transcript, synthetic signal metrics','자연 strata 그래프와 20 synthetic scenes 실행; causal count-vs-miss는 미완료','speaker 수 자체 효과는 확정 불가','overlap, voice, turn duration 공변','scaling claim 보류','같은 voice pool/overlap를 고정한 repeated scenes','plots/01_speaker_count_missed.png'),
      'EXP-A02':('화자별 실패가 불균형하다','speaker identity, speaking support','cpWER-matched speaker WER, diagnostic empty rate','17 unique speakers; support/CI CSV 저장','불균형 관찰; 높은 평균 성능에서의 병목은 미입증','speaker와 room/길이/overlap confounding','fairness 후보는 잠정','speaker-disjoint/controlled speaking-time replication','results/speaker_reliability.csv'),
      'EXP-A03':('짧은 발화가 더 누락된다','duration bins','VAD detection, empty transcript','≤0.5s 73개 중 detection 61.64%, empty 76.71%','짧은 발화의 높은 누락률 관찰','candidate 최소 0.2s와 clustering window 영향','short-candidate discovery 검증 가치','최소길이/segmentation ablation','plots/04_duration_detection.png'),
      'EXP-A08':('오류 단계를 분해할 수 있다','VAD coverage, speaker match, ASR results','stage diagnostics','74 VAD miss, 158 empty; ambiguous 원인 보존','모든 오류의 causal taxonomy 완성 아님','matching/timestamp 오류가 실제 acoustic miss처럼 보일 수 있음','단계별 oracle 필요','independent forced alignment/manual audit subset','results/utterances.csv'),
      'EXP-B01':('채널 수/선택이 정확도와 비용을 바꾼다','K=1/2/4/8/12/16; fixed/random/energy/oracle','SI-SDR, WER, selection/processing time','3000 signal rows; 96 synthetic ASR + 420 physical ASR actions','ASR가 K에 단조 증가하지 않음','쉬운 isolated scenes, oracle steering, waveform interpolation','dynamic selection 단독 근거 불충분','strong 16ch neural/GSS baseline와 valid overlap replay','results/synthetic.csv'),
      'EXP-B03':('digital gain만으로 spatial recovery가 된다','scalar gain×2, DS','SI-SDR','scalar gain SI-SDR 변화 ~1e-9 dB','gain 자체는 SNR 분리 수단 아님','clipping/quantization 시 다른 결과 가능','gain과 spatial filtering 구별','nonuniform weights + clipping controlled test','results/synthetic.csv'),
      'EXP-B06':('채널을 늘리면 같은 방향도 분리된다','angles 0..180°, K, two seeds','output SIR, SI-SDR','84 free-field angle/K evaluations 저장','co-located control의 공간 정보 한계','DS만 사용; 실제 reverberant source diversity와 다름','physical identifiability 확인용, 신규성 아님','measured geometry/RIR와 MVDR/TSE comparison','results/spatial_limits.csv'),
      'EXP-C01':('정확한 실패 시각만 알면 복구된다','reference interval vs predicted candidate','success, recovery','100/320 baseline failures recovered by local ch0 oracle timing','location headroom 존재','segmentation과 decoding context도 바뀜','failure localization 후보','strong overlap-aware baseline에서 replication','results/utterances.csv'),
      'EXP-C02':('발화별 channel Oracle가 fixed channel을 이긴다','4 table channels, same intervals','success and all decoding costs','fixed best 187/419; Oracle 229/419; confidence rerank 187/419','distributed channels에 headroom 있음, 단순 confidence는 못 실현','4×ASR 탐색과 짧은 구간 decoding instability','compact-array negative result를 일반화 금지','utility prediction under matched compute','results/channel_oracle_summary.json'),
      'EXP-C03':('VAD와 speaker 오류가 다른 headroom을 갖는다','2×2 oracle factors, same WPE+GSS+ASR','cpWER, DER, cost','32 measured cells; mean cpWER 57.73/46.12/39.80/25.73%','speaker 정보 개입과 joint 개입의 큰 gap','GT segmentation이 clustering과 분리 모두 바꿈','speaker/candidate bottleneck 우선 반증','strong overlap-aware model + held-out sessions','results/factorial.csv'),
      'EXP-C04':('추가 처리 종류마다 복구가 다르다','local channels, oracle speaker GSS, bounded decoding','success, harm, WER, runtime','2095 oracle action evaluations; bounded short decoder control 추가','extra enhancement가 항상 이롭지 않음','잘린 context 및 ASR 반복이 acoustic gain처럼 보임','action selection 필요성은 조건부','stronger ASR / TSE 포함 action set 확장','results/actions.csv'),
      'EXP-D01':('selective processing이 uniform을 이긴다','chronological/random/confidence/energy','same deadline cpWER, recovered/harmed','predicted-candidate all fallback 15 recovery/13 harm','H3 일반 우위 입증 실패','action set이 raw fallback 하나뿐','controller 복잡화 전 candidate/action headroom 확인','다양한 reference-free actions 비교','results/deployable_budget.csv'),
      'EXP-D03':('failure risk와 recoverability 순위가 같다','confidence vs feature logistic, meeting holdout','AUC, AP, budget net gain','confidence risk AUC .692, recoverability .579; learned recoverability .724','risk score를 benefit score로 대체 불가','4 meetings, recurring speakers, oracle candidates','utility-aware selector 잠정 후보','speaker/room-disjoint validation + calibration','results/recoverability_prediction_metrics.json'),
      'EXP-D04':('추가 budget이 순복구를 단조 개선한다','100/110/125/150/200% etc.','net recovery, deadline spend','conditional/deployable trace replay CSV 저장','damage가 있어 budget 증가가 이익 보장하지 않음','single-run wall-time jitter','budget-aware acceptance 필요 가능성','repeated runtime + live online execution','results/budget.csv'),
      'EXP-E02':('enhancement는 발화 성공을 해치지 않는다','local ch0 vs oracle speaker GSS','paired success gains/harms','36 recovered, 19 harmed','가설 반박','reference interval clipping/decoder instability','harm-aware acceptance가 미해결인지 검토','manual listening and bounded-decoder control','results/actions.csv'),
      'EXP-E04':('단순 features로 recoverability/harm을 예측한다','logprob/no-speech/duration/predicted word count','leave-one-meeting-out AUC/AP','recoverability .724, harm .411','benefit 예측 단서는 있으나 harm 예측 실패','oracle candidate set, small positive count','복잡한 RL/DNN 정당화 안 됨','calibrated uncertainty and held-out rooms','results/recoverability_predictions.csv')}
    cards.update({
      'EXP-A04':('overlap가 발화 누락과 연관된다','MRT overlap bins; Level A overlap 0/.65 parameter','empty rate, SI-SDR, ASR','관찰 strata와 synthetic overlap comparisons 저장','association을 causal speaker miss로 해석하지 않음','길이와 speaker identity 공변','overlap-aware 강한 baseline 필요','same-source fixed-overlap paired tests','plots/03_overlap_missed.png'),
      'EXP-B02':('화자별 최선 채널이 다르다','speaker/utterance/channel, physical mapping rotation','WER, fixed/oracle success','4-channel Oracle 229 vs best fixed 187; per-speaker action rows 저장','유한 channel headroom; compact-array 단독 근거 약함','ties와 source-only errors; argmin tie bias','distributed/compact 배열 구분','held-out speaker-conditioned quality selector','results/actions.csv'),
      'EXP-B05':('overlap에서 energy selection이 충분하다','fixed/random/energy/oracle-SNR subsets','microphone-domain SI-SDR','20 scenes의 subset/overlap 결과 저장','target-independent energy는 target quality와 다름','oracle steering이 실제 policy보다 유리','selection 학습 전 full-channel과 비교','non-oracle DOA and neural separation','results/synthetic.csv'),
      'EXP-C05':('실패 유형마다 복구율이 다르다','vad_miss/ambiguous attribution/lexical groups','recovery per diagnostic type','각 reference row에 type과 O1/O2/O3 gain 보존','원인 확정 없이 group association만 해석','taxonomy 자체의 ambiguity','causal diagnosis 추가 필요','forced-alignment/manual audit','results/recovery_by_failure_type.csv'),
      'EXP-C06':('추가 compute가 recoveries를 증가시킨다','finite action costs and budgets','binary recovery Pareto, p50/p95/p99 action time','measured action trace와 conditional exact Oracle 저장','finite action-set upper bound','single-run jitter, warm kernels, offline GT candidates','실제 gain/cost estimator 미입증','repeated timing and broader actions','results/action_latency.csv'),
      'EXP-E03':('채널 감소는 큰 실제 compute 감소다','K, selection cost, DS vs ASR','wall time and RTF','selection과 processing/ASR 시간 분리 저장','채널 수와 총 연산량을 등치할 수 없음','DS implementation은 전체 scene을 처리하는 microbenchmark','downstream scheduling도 비교해야 함','profile strong full16 frontend end-to-end','results/synthetic.csv'),
      'EXP-E07':('upstream 오류가 downstream으로 전파된다','VAD×speaker oracle factorial','DER, cpWER, interaction','32 WPE+GSS+ASR cells 실행','speaker와 segmentation의 상호작용 관찰','oracle segment shape 자체가 embedding/ASR context를 변경','joint candidate refinement 검증 가치','fix embeddings vs fix masks independent interventions','results/factorial.csv'),
      'EXP-E08':('confidence가 오류/복구를 잘 대변한다','token logprob proxy, cross-fitted risk/benefit/harm models','AUC/AP/Brier','risk와 benefit 순위 차이, harm AUC .411','confidence는 calibrated recovery utility가 아님','4회의 small sample, oracle candidates','uncertainty calibration은 후보','reliability curves on final speaker-disjoint test','results/recoverability_prediction_metrics.json')})
    u.groupby('failure_type').agg(n=('id','size'),baseline_success=('baseline_success','sum'),gain_o1=('gain_o1','sum'),gain_o2=('gain_o2','sum'),gain_o3=('gain_o3','sum')).to_csv(ROOT/'results/recovery_by_failure_type.csv')
    blocks=['# 실행 실험별 10항목 기록\n\n모두 exploratory screening이며 각 Result의 scope를 넘는 주장은 하지 않는다.\n']
    structured=[]
    for key,(hyp,var,metrics,result,interp,alt,nov,next_exp,evidence) in cards.items():
        fields={'Hypothesis':hyp,'Experimental variables':var,'Controlled variables':'동일 scene/source paired comparison; software/model fixed within contrast; 세부 oracle 경계는 metric_protocol 참조',
            'Baselines':'experiment report §3 및 해당 evidence의 조건별 baseline','Metrics':metrics,'Result':result+'; '+evidence,
            'Interpretation':interp,'Alternative explanation':alt,'Novelty implication':nov,'Next experiment':next_exp}
        structured.append(dict(experiment_id=key,**fields));blocks.append('\n## '+key+'\n\n'+'\n'.join(f'{i}. **{k}:** {v}' for i,(k,v) in enumerate(fields.items(),1))+'\n')
    (ROOT/'experiments/experiment_cards.md').write_text('\n'.join(blocks));dump(ROOT/'experiments/experiment_cards.json',structured)
    dump(ROOT/'results/report_provenance.json',provenance({'source':'completed result JSON/CSV only','report_generated':True}))
    print('Wrote environment, motivation, novelty reports and manifests')

if __name__=='__main__':main()
