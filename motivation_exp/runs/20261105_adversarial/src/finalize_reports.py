import json,csv,subprocess,hashlib,time
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1];B=R.parents[1]
def j(p):return json.loads((R/p).read_text())
def append(name,text):
 p=R/'reports'/name;p.write_text(p.read_text().rstrip()+'\n\n'+text.strip()+'\n')
def table(df):return '| '+' | '.join(df.columns)+' |\n|'+'|'.join(['---']*len(df.columns))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in df.itertuples(index=False,name=None))
rep=j('results/replay_summary.json');lex=j('results/lexical_comparison.json');candidate=pd.read_csv(R/'results/candidate_ranking.csv');util=j('results/utility_prediction_summary.json');ctrl=pd.read_csv(R/'results/control_comparison.csv');base=j('results/baseline_summary.json');cst=j('results/candidate_inference_cost.json')
reptable=table(pd.DataFrame(rep['conditions']).query("variant in ['strong16norm','strong4norm','measured_bank_normalized']")[['variant','concurrent','reference_utterances','empty','success','cpwer','mean_predicted_inventory']].round(5))
append('00_environment_and_geometry_audit.md',f'''## 검증된 subset의 추가 Level B replay

실제 위치를 바꾸지 않고 USB [0,4,7]에 기존 headset excerpt 3개를 교차 배치했다. 1/2/3 concurrent ×3 device rotations, **9 recordings / 18 reference utterances / 3 unique speaker identities**다. 모든 원본과 mapping은 평가용으로 보존했고 inference에는 GT mapping을 주지 않았다. 기존 exploratory sources 재사용이므로 speaker-held-out test가 아니다.

첫 버전에서는 시작 1초 marker가 모든 장치에서 검출되지 않았다. 이를 calibration에 쓰면 잘못된 offset/drift가 생기므로 9개 모두 제외했다. 재생/녹음 초기 과도 현상의 정확한 원인은 미확정이다. 새 버전은 1초 marker를 warmup으로 분리하고 2/2.5초 marker로 timing을 추정, 독립 12/13초 marker로 검증했다. v2의 9개 녹음 모두 같은 NCC/residual 기준을 통과했다. [v2 raw audit](../results/replay_three_v2_runs.json), [protocol](../experiments/replay_three_v2_protocol.json).

UMA raw speech level이 낮아 normalization 없는 Silero는 거의 모두 놓쳤다. 모든 채널에 동일한 scene gain을 곱해 raw peak 0.2로 정규화한 대조를 별도로 실행했다. 이 조작은 디지털 scaling이며 새로운 음향 정보를 만들지 않는다. 정규화 전 실패를 spatial algorithm 필요성의 증거로 사용하지 않는다. 장치별 acoustic SPL은 여전히 미측정이다.''')
append('02_failure_characterization.md',f'''## DiCoW: 유효한 공통 구간 cpWER 대조

공개 BUT-FIT/DiCoW_v3_3_large를 실제 실행했다. 첫 attention-based word alignment는 비단조 시각 및 segment 밖으로 몰린 token 시각을 보여 **utterance missing-rate 계산을 기각**했다. 원래 실패 출력과 로그는 `results/dicow`, `results/dicow_v2`, `logs/dicow*`에 보존했다. 임의로 단어 시각을 균등 배분하지 않았다.

대신 기존 lexical UEM의 완전한 내부 waveform 구간을 양쪽 모델에 동일하게 제공하고, 원래 고정 DiariZen 활동을 해당 구간에 clip하여 사용했다. Reference는 203 utterances / 1,027 words로 같고 per-reference timing은 decoder에 제공하지 않았다. GSS도 새 waveform에서 재실행했다. 원래 full 60 s 평가와 context가 다르므로 별도 표로 보고한다. DiCoW native text generation은 display timestamp 처리를 포함한 원 코드이며 attention alignment patch를 쓰지 않는다. Custom module import만 로컬 package 경로로 해결했다.

{table(pd.DataFrame([dict(method=k,**v) for k,v in lex['summary'].items()]).round(5))}

DiCoW는 channel0 + greedy, GSS는 4ch + Whisper turbo beam5다. 강한 target-conditioned 대조에서 더 낮은 runtime과 더 높은 cpWER가 함께 나타났다. 공식 best recipe나 동일 compute 설정의 우열을 주장하지 않는다. 비용에는 동일 frozen diarization 시간이 포함되고 모델 load는 제외했다. [amended protocol](../experiments/lexical_eval_protocol.json).

## 실제 1/2/3-source pilot 실패

{reptable}

강한 16채널 baseline은 3-source 조건에서 평균 2개 inventory를 출력했고 9 reference 중 3개가 empty였다. 시간 activity miss는 0이므로 이 경우는 단순 temporal VAD miss로 분류할 수 없다. 짧고 강하게 겹치는 발화, 짧은 embedding context, playback coloration 등이 대안 설명이다. USB device↔angle이 미측정이므로 이를 36° pair의 실패라고 하지 않는다. 같은 세 화자의 반복을 독립 18명 표본으로 취급하지 않는다.

![Actual subset concurrency](../plots/concurrency_vs_empty.png)''')
append('03_llm_and_spatial_motivation.md',f'''## 두 로컬 LLM을 실행한 뒤의 판단

Qwen3-4B와 Qwen2.5-3B-Instruct 각각 240 tiles ×5 context conditions를 완료했다. 1 false tile/min의 retrospective recall은 acoustic learned predictor 9/34, Qwen3 acoustic+context 6/34, Qwen2.5 acoustic+context 7/34였다. Qwen3 shuffled text는 8/34로 올바른 문맥보다 높았다. 이 screen에서 대화 의미 추론의 고유 이득을 지지하지 않는다. 다만 4회의/34 positive tile, 고정 prompt, 작은 두 text LLM이므로 대형 ALM/다른 문맥 정책까지 일반적으로 기각할 근거는 없다. 현재 시스템의 **LLM 필수성 및 핵심 기여 주장**을 채택하지 않는다.

Acoustic+LLM branch별 local scoring time: { {k:round(v['seconds'],3) for k,v in cst['llm'].items() if k.endswith('acoustic_context')} }. 이 시간에 acoustic feature/VAD 비용을 더해야 한다. 가벼운 predictor의 prediction time은 {cst['learned_predict_seconds']}초이며 학습 시간 및 baseline transcription 비용은 별도로 구별했다. 실제 fixed-budget recovery gain은 이 ranking만으로 주장하지 않는다.

![LLM marginal score versus cost](../plots/llm_incremental_vs_cost.png)

## Measured-response bank의 부정 결과

단독 probe의 첫 두 steady markers로 10개 spatial response eigenvectors를 만들고, regularized inverse bank(고정 regularization .01, 500–5800 Hz)를 구성했다. 실제 replay에 대해 **10개 위치를 모두 스캔**하여 active devices와 speaker mapping을 inference에 주지 않았다. 이는 static calibrated-position bank이며 DOA 직접 추정, dynamic selection, 새 알고리즘이 아니다.

Level B 3-source 조건에서 normalized bank의 cpWER는 2.12(212%)였다. 실제 active source보다 많은 location streams에 transcript가 생겨 insertion/crosstalk가 컸다. Normalization 이전의 all-empty 결과도 보존했다. GT speaker-device mapping으로 정답 위치만 선택한 oracle은 전체 18 reference 중 9개 성공했지만, 이는 deployable 발견 성능과 다르다. 실제 target image reference를 측정하지 않아 이 물리 데이터에 SI-SDR을 계산하지 않았다.

**공간 response가 다르다는 사실만으로 유용한 새 발화 발견이 성립하지 않는다.** Raw signal 지지, false-location rejection, speaker attribution이 필요하다. Known calibrated geometry 밖의 일반화는 아직 검증하지 않았다.

![Replay spatial methods](../plots/replay_spatial_comparison.png)''')
append('04_joint_optimization_results.md',f'''## Utility prediction 진단과 비교 범위

Out-of-fold 1,020 candidate-action pairs 중 benefit-positive 20개, harm-positive 70개였다. 실제 benefit 예측 AUROC는 {util['benefit_auc']:.3f}, negative utility를 통한 harm AUROC는 {util['harm_auc_using_negative_utility']:.3f}였다. Action들이 같은 segment를 공유하므로 1,020개 독립 표본으로 유의성을 계산하지 않는다. Benefit/harm을 따로 calibration한 모델도, uncertainty-aware causal estimator도 아니다. [utility_predictions.csv](../results/utility_predictions.csv)

![Independent and joint control](../plots/independent_vs_joint.png)
![Average and worst speaker-window error](../plots/average_vs_worst.png)
![Oracle information ladder](../plots/oracle_vs_deployable.png)

Worst-speaker 그래프는 진단이며 별도 fairness controller의 성능이 아니다. Known geometry vs unknown geometry의 동일 정책 일반화 실험은 없어 그 그래프를 만들지 않았다.''')
decision='''# Novelty decision and research review

**결론: 연구 신규성은 확정되지 않았다. 현재 joint controller와 LLM 필수성 주장은 실험으로 지지되지 않는다. 전체 요청의 모든 실험이 완료된 것은 아니다.** 접근 가능한 범위의 실제 실행과 실패 결과를 보존했고, 물리 조건 또는 필요한 후속 검증이 남은 항목은 manifest에 명시했다.

## 살아남은 사실과 기각한 주장

새 회의 4개/245발화에서 강한 overlap-aware diarization은 기존 시스템의 activity miss를 79→5, empty matched transcript를 135→43으로 줄였다. 따라서 약한 기존 baseline의 큰 실패율을 그대로 새로운 연구 문제의 근거로 쓰는 주장은 기각한다. 강한 시스템의 남은 empty는 timing/speaker/separation/ASR 원인이 섞여 있어 구분이 필요하다.

정답 timing/identity를 포함한 finite-action oracle은 성공 78→117이었다. 그러나 predicted segments의 실제 joint policy는 +100% cap에서 1건 복구/3건 손상이고, marginal-action oracle은 11건 복구/0손상이었다. 두 oracle은 정보 조건이 다르다. 현재 joint Ridge 정책의 성능 개선/algorithmic novelty 주장은 기각한다. AI-only는 같은 bank에서 cpWER가 더 낮았으므로 joint superiority를 주장할 근거가 없다.

두 로컬 LLM의 acoustic-context recall은 작은 acoustic predictor보다 낮았고 shuffled 문맥이 올바른 문맥보다 높아지는 대조도 있었다. 현재 prompt/model 범위에서 LLM을 핵심 구성으로 채택하지 않는다. 모든 LLM 또는 audio-language model의 가능성을 부정하는 결론은 아니다.

실제 UMA subset 3-source replay에서는 강한 16채널 baseline에서도 3명 중 2명 inventory와 empty 3/9가 남았다. 그러나 static measured filter bank는 false location transcripts를 늘렸다. Spatially distinct signal과 deployable missed-speaker recovery는 다른 증거다. 16채널이 4채널보다 계속 우수하다는 결과도 없었다.

## Q1–Q10 직접 답변

| 질문 | 현재 답변과 한계 |
|---|---|
| Q1 실제 30cm UMA 공간 분리 능력? | 채널 response 차이와 같은 session 내 반복성은 측정했다. Probe의 USB classification 20/20은 code/device/room confounded다. 실제 speech에서 검증된 separation/ASR 우위는 확정하지 못했다. Nominal spherical 모델 결과를 실측으로 사용하지 않는다. |
| Q2 36° 화자는 언제 누락? | USB↔angle mapping 미측정으로 36° 조건의 결론은 없다. 검증된 3-device subset에서 짧은 강한 3-source overlap에 inventory undercount/empty가 발생했다. 10-source는 gate 실패로 실행하지 않았다. |
| Q3 16채널로 새 누락 발화 발견? | 고정 calibrated-location bank를 모두 스캔했지만 false transcripts가 커졌다. 같은 false-discovery budget에서 강한 baseline을 넘는 새 speaker/utterance discovery는 미입증이다. ICSI 4ch VAD ranking을 16ch spatial discovery라고 하지 않는다. |
| Q4 LLM 추가 가치? | 두 작은 로컬 text LLM screen에서 acoustic learned predictor를 넘지 못했다. 문맥-only 및 shuffled/wrong/hallucinated context 대조도 핵심 가치 주장을 지지하지 않았다. Recovery action 선택 효과는 별도 미검증이다. |
| Q5 동적 공간 제어 ASR 이득? | ICSI energy-based channel/GSS action 정책은 baseline보다 순복구가 나빴다. Physical static16/static4도 일관된 16ch 이득이 없다. 더 강한 target-aware controller까지 기각한 것은 아니다. |
| Q6 Joint가 독립/Array-only/AI-only보다 우수? | 현재 동일 cap 비교에서는 아니다. Joint net −2, independent net −2, AI-only net 0 (+100%). 새로운 공동 알고리즘 기여 주장 기각. |
| Q7 복구/손상 예측 가능? | 현재 모델의 out-of-fold benefit AUROC 0.522, harm proxy AUROC 0.599. 실용적인 안전 선택을 입증하지 못했다. Oracle-deployable gap이 남는다. |
| Q8 동일 예산에서 선택적 복구 효율? | 0/10/25/50/100% measured-runtime cap의 restricted trace screen을 실행했지만 이 joint 정책의 의미 있는 net gain은 미입증이다. Live latency/memory 전체 scheduler 검증도 남는다. |
| Q9 다른 geometry/room에서도 유효? | 아니다. Level A/B/C를 각각 실행했으나 동일 학습 정책의 cross-geometry/cross-room transfer를 검증한 것은 아니다. Public meeting을 썼다는 사실만으로 일반화가 성립하지 않는다. |
| Q10 실제 새로운 알고리즘 기여? | 아직 없다. 기존 방식 조합과 단순 회귀 정책은 engineering integration이다. Literature 및 현재 negative controls를 넘어서는 algorithmic contribution을 확정할 수 없다. |

## 연구 방향 결정

- **Direction A:** 검증 과제로만 유지. PATSE/TS-SEP/strong DASR 대비 같은 false-discovery budget에서 unknown-speaker 후보를 새롭게 만드는지 먼저 측정해야 한다. 현재 static response bank의 오탐을 통제하지 못했다.
- **Direction B:** 현재 구현은 기각. 다음 구현 후보는 원래 정답을 손상시키는 후보를 식별하고 abstain하는 action-value/acceptance 모델이다. 그러나 READ, multi-step TSE, cost-aware microphone selection 등과의 직접 대조 없이 새로운 알고리즘이라고 부르지 않는다.
- **Direction C:** 현재 핵심 기여에서 제외. Acoustic predictor를 넘는 검증된 marginal value가 생길 때만 복귀한다.
- **Direction D:** 확장 보류. 먼저 실제 deployable net recovery를 확보해야 한다. 현재 speaker-window error 진단은 fairness scheduler의 성과가 아니다.

가장 먼저 할 일은 큰 모델 학습이 아니라 **강한 baseline에 남은 inventory/attribution 실패를 독립 증거로 분리하고, recovery acceptance가 손상을 줄이는지 검증하는 것**이다. 이를 위해 새 meeting/speaker split과 충분한 표본이 필요하다. 과거 또는 이번 exploratory windows를 final test로 재사용하지 않는다.

## 세 종류의 novelty

| 구분 | 판정 |
|---|---|
| Problem Novelty | Missed/rare speakers는 Beyond DER와 PATSE 등에서 이미 명시적으로 다룬다. 원 문제의 최초 발견은 주장할 수 없다. 특정한 failure-conditioned budgeted recovery 문제의 차별성은 아직 확인 필요. |
| Algorithmic Novelty | 미확정. 구현된 channel selection, GSS, Ridge utility, LLM ranking, confidence gate는 기존 구성요소 및 단순 baseline이다. |
| System Novelty | 미확정. 로컬 실행과 audit/reproducibility는 구축했지만 동일 예산에서 강한 baseline보다 우수한 recovery system은 입증하지 못했다. |

## Final Research Claim

요청한 “Existing multi-speaker speech systems fail to … Our proposed … improving … under a fixed compute budget compared with …” 문장은 **완성할 수 없다**. 제한된 실패와 oracle recoverability는 측정했지만 proposed joint mechanism의 고정 예산 개선이 성립하지 않는다. 그 빈칸을 근거 없는 주장으로 채우지 않는다.

현재 가능한 진술은 다음 범위다: “On four exploratory ICSI meetings, a stronger overlap-aware front end substantially reduced diagnostic omissions. A finite oracle retained recovery headroom, but the tested deployable joint policy failed to convert it into positive net recovery under the measured runtime caps.” 이것은 novelty claim이 아니라 negative experimental finding이다.

## 완료되지 않은 필수 조건

10-source 동시 재생, actual acoustic-center/microphone channel geometry, measured DOA/DRR, 36° controlled physical comparisons, TS-SEP/PATSE/CHiME best recipe 직접 평가, 독립 acoustic verifier, speaker/room-held-out final data, live long-duration drift/latency, uncertainty-aware fairness scheduling, cross-geometry transfer가 남았다. 실패한 하드웨어 gate와 없는 측정값을 채워 넣지 않았고, 값이 없는 필수 그래프는 생성하지 않았다. 각 상태는 [experiment manifest](../experiments/experiment_manifest.csv)에 있다.
'''
(R/'reports/05_novelty_decision.md').write_text(decision)
githead=subprocess.check_output(['git','rev-parse','HEAD'],cwd=B,text=True).strip()
specs=[
('EXP-H00','completed_fail_gate','10 simultaneous sources valid','Current connection; direct ALSA; probe level','1/2/4/6/8/10 sources, order, code/tone','Isolated 10 devices','Code recall; held-out timing; exit code','hardware_analysis.json;hardware_tone_analysis.json','Ten-source gate failed, two detectors agree 3/10','False detection, routing, controller/hub/power unresolved','No speech-algorithm novelty; block 10-source speech','B','hardware_gate.py'),
('EXP-01','partial','Useful calibrated spatial information','Fixed physical marks/room','Device and mic channel','Single-device response; nominal near/far','RMS; relative delay/transfer; repeatability','calibration_repeatability.json;nominal_nearfield.json','Measured responses differ; true angle/DRR unmeasured','Same probe/device/room confounding','No near-field physical superiority claim','A/B','calibration_diagnostics.py'),
('EXP-02','partial_simulation_only','Angle changes ASR/separation','5 fixed pairs, source RMS, model','36/72/108/144/180 degrees','Single/far-DAS/near-DAS/LCMV oracle','SI-SDRi; target WER','nominal_spatial_asr.csv;nominal_angular_screen.csv','25 ideal mixtures executed; no physical angle mapping','No reverberation; known positions; headset leakage','Simulation motivation only','A','spatial_screen.py'),
('EXP-03','partial_verified_subset','Concurrent source count causes omission','Same 3 source snippets, subset, 3 rotations','1/2/3 active sources','Legacy/strong16/strong4 normalized','cpWER; empty; inventory; activity coverage','replay_summary.json','Three-source strong baseline inventory2, empty3/9','Short clips, old source identities, mapping unknown','Failure observed, no 36deg/10source claim','B','replay_three.py'),
('EXP-04','completed_bounded_screen','Failures persist in stronger public systems','New meeting windows; shared lexical scoring','Legacy vs DiariZen; GSS vs DiCoW','Silero-ECAPA-GSS-Whisper; overlap-aware; target-conditioned ASR','cpWER; empty; DER/JER; inventory','baseline_summary.json;lexical_comparison.json','Strong baseline sharply reduces omission; bounded remaining failure','Not CHiME/TSSEP/PATSE best recipe, 4 meetings only','Weak-baseline argument rejected','C','run_baselines.py'),
('EXP-05','partial_oracle_diagnostics','Separate failure sources','Reference set, model backends','GT timing/channel/activity/action interventions','Strong baseline with KEEP','Utterance success; coverage; ambiguity','oracle_decomposition.csv','Keep-inclusive oracle 78->117; mechanisms not additive','Matched identity oracle confounds pure timing','Headroom not deployment evidence','C','run_oracles_and_candidates.py'),
('EXP-06','partial','Raw multichannel evidence discovers missing candidates','4 meetings or fixed physical calibration','VAD union/disagreement/residual; measured bank','Single activity vs fusion; strong baseline','Tile recall at FP cap; false calibrated locations','candidate_ranking.csv;replay_baseline_metrics.csv','No validated 16ch unknown-speaker advantage','Empty-tile labels differ from true missed speech; physical crosstalk','C1 not established','B/C','prepare_candidates.py'),
('EXP-07','completed_bounded_negative_screen','LLM context adds unique evidence','240 tiles; same candidate features','2 LLMs; context/fusion/shuffle/wrong/hallucination','Acoustic residual/simple fusion/logistic LOMO','ROC recall; cost/tokens; controls','candidate_ranking.csv;candidate_inference_cost.json','Both small LLM fusion below lightweight predictor at 1 FP/min','Small sample, text-only LLM, fixed prompt, no action-choice recovery','LLM core claim not supported','C','run_llm.py'),
('EXP-08','partial','Dynamic spatial control improves recognition','Predicted candidates and ASR backends','Energy1/GSS2/GSS4; physical static16/4','Static all-channel; finite oracle','WER; gains/harms; costs','action_evaluation_labels.csv;replay_summary.json','No consistent deployable dynamic spatial gain','Limited bank; target-agnostic energy; no unknown-speaker extraction','Dynamic selection not a validated contribution','B/C','run_action_table.py'),
('EXP-09','completed_bounded_negative_screen','Joint beats independent control','Same features/folds/budget caps/action bank','B0/B1/B2/B3/B4/B5','Factorized effects vs pairwise Ridge','Net recovery; harm; cpWER; measured cost','control_comparison.csv','Joint +100% recovered1/harmed3; no superiority','Small action space; four training clusters; interactions','Current joint novelty claim rejected','C','evaluate_controls.py'),
('EXP-10','partial','Counterfactual net utility can guide recovery','Same action bank; leave-meeting-out','Ridge utility vs confidence/random/oracle','No-GT policy; GT oracle','Benefit/harm AUROC; net utility','utility_prediction_summary.json','Benefit AUC .522, harm proxy .599','Scalar uncalibrated value, correlated action labels','Useful deployed predictor not established','C','evaluate_controls.py'),
('EXP-11','partial','Acceptance reduces harm','Joint selected actions; full spent cost','Always accept vs same-ASR confidence acceptance','Preserve original; confidence gate','Recovered/harmed; spent cost','control_comparison.csv','Confidence gate joint1 recovery/2 harm; net -1','No independent acoustic verifier; no unknown speaker births','Prioritize independent verification; no safety claim','C','evaluate_controls.py'),
('EXP-12','completed_restricted_trace_screen','Selective recovery helps at fixed caps','Frozen baseline; same candidates','0/10/25/50/100% added runtime','Random/confidence/array/AI/independent/joint/oracle','Actual+estimated costs; valid budget; net/cpWER','control_comparison.csv;control_traces.json','Budget sweep executed; no joint net benefit claim','Trace replay not live scheduler; limited actions; no LLM in this policy','System novelty unproven','C','evaluate_controls.py'),
('EXP-13','diagnostic_only_not_scheduler','Worst-speaker allocation improves fairness','Observed speaker windows','No scheduling intervention executed','Mean vs worst diagnostics only','Speaker-window WER','speaker_errors.csv;control_comparison.csv','Per-speaker errors measured; allocation not run','Recovery utility prerequisite not established','Direction D deferred','C','aggregate_baselines.py'),
('EXP-14','partial_controls_no_transfer_test','Results generalize geometry/identity/room','Separate A/B/C analyses','Device crossover in B only','Known-template B and blind C are different experiments','No same-policy transfer metric','replay_summary.json','3-device crossover executed; no cross-room/geometry transfer','Unknown acoustic centers; one room/session; repeated sources','No generalization claim','A/B/C','replay_three.py')]
manifest=[];cards=[]
for eid,status,hyp,controlled,manip,baselines,metrics,res,fail,alt,nov,level,script in specs:
 paths=[str(R/'results'/x) for x in res.split(';')];cfg=str(R/'src'/script)
 cost_value='see per-run timing traces; no single comparable cost unit'
 if eid=='EXP-04':cost_value=json.dumps({k:v['seconds'] for k,v in base.items() if k in ['legacy','strong']})
 if eid=='EXP-07':cost_value=json.dumps({k:v['seconds'] for k,v in cst['llm'].items()})
 manifest.append(dict(experiment=eid,status=status,configuration=cfg,dataset_split='exploratory; LOMO where specified; no final controller test',level=level,random_seed=20261105,input_data='data/scenes.json; data/geometry.json; experiment-specific protocol',result_paths=';'.join(paths),execution_cost=cost_value,git_commit_hash=githead,source_sha256=hashlib.sha256(Path(cfg).read_bytes()).hexdigest()))
 cards.append(dict(experiment=eid,status=status,hypothesis=hyp,controlled_variables=controlled,manipulated_variables=manip,baselines=baselines,metrics=metrics,results=paths,failure_cases=fail,alternative_explanations=alt,novelty_implications=nov))
with (R/'experiments/experiment_manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=manifest[0]);w.writeheader();w.writerows(manifest)
(R/'experiments/experiment_cards.json').write_text(json.dumps(cards,ensure_ascii=False,indent=2))
(R/'README.md').write_text('''# Adversarial novelty verification run — 2026-11-05

실제 실행한 실험과 negative findings를 보존한 연구 run이다. 전체 연구 완료/신규성 확보를 주장하지 않는다.

- [00 환경·기하·USB gate](reports/00_environment_and_geometry_audit.md)
- [01 선행연구 적대적 검토](reports/01_adversarial_literature_review.md)
- [02 강한 baseline 및 실패 원인](reports/02_failure_characterization.md)
- [03 LLM·공간 motivation](reports/03_llm_and_spatial_motivation.md)
- [04 공동 제어와 비용 결과](reports/04_joint_optimization_results.md)
- [05 신규성 판정 및 Q1–Q10](reports/05_novelty_decision.md)
- [전체 상태 manifest](experiments/experiment_manifest.csv)
- [실험별 가설·변수·실패·대안](experiments/experiment_cards.json)

기존 소스/보고서/결과는 덮어쓰지 않았다. 모든 추가 코드와 출력은 이 run 아래에 있다. 10-source 물리 overlap은 gate 실패로 생성하지 않았고, 3-device subset만 별도 검증 후 재생했다. `src/replay_three_v1.py` 및 interrupted/alignment-failed artifacts는 실패 증거로 보존했으며 유효한 성능 표에서 제외했다.

Python 환경: 기존 모델 pipeline은 프로젝트 `.venv`와 `source env.sh`; DiariZen/DiCoW/LLM은 run-local `.venv`. 실행 순서와 환경은 `reports/06_reproduction.md` 및 `results/audit/reproducibility.json`에 있다. Hardware 재실행은 최신 USB 재열거와 위치 확인 후 별도 수행해야 한다. 분석 스크립트는 저장된 raw 결과로 재생성할 수 있다.
''')
print('Decision, appended evidence, and all 15 experiment states written')
