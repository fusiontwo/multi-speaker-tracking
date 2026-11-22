"""Enumerate actual applicability, including explicitly partial experiments."""
from pathlib import Path
import json,csv
from evaluation.io import digest
# Never publish a completed public-QA row from a planned or partial run.
for qa_name in ['mmar_direct_full','mmau_direct_full']:
 qa_root=Path('results/metrics')/qa_name
 qa_summary=json.loads((qa_root/'summary.json').read_text())
 qa_completion=json.loads((qa_root/'completion.json').read_text())
 assert qa_summary['items']==qa_completion['items']==1000
 assert qa_summary['predictions_sha256']==qa_completion['predictions_sha256']==digest(qa_root/'predictions.jsonl')
 assert (qa_root/'author_scoring.log').is_file()
models=['beyond_der','mca_dcf_ds','spatialnet','patse','phasecoder','arraydps','raise']
rows=[]
for model in models:
 state=json.loads((Path('baselines')/model/'status.json').read_text())
 for ds in ['libricss','mcorec','notsofar','wolf']:
  reason=state['remaining']
  if ds=='mcorec' and model not in ['beyond_der','raise']:reason+=' Local audio is mono; spatial operation is inapplicable.'
  if ds=='wolf':reason+=' Local speaker-time labels and split absent. Synchronized central 8-channel array verified in 14 games.'
  if model=='raise':reason+=' Meeting data lack original QA labels; MMAR DIRECT evaluation is a separate original-QA task.'
  rows.append(dict(baseline=model,dataset=ds,status=('pilot_executed' if model=='arraydps' and ds=='libricss' else 'nominal_geometry_embedding_probe' if model=='phasecoder' and ds=='notsofar' else 'not_evaluated'),reason=reason))
for row in rows:
 if row['baseline']=='mca_dcf_ds' and row['dataset']=='libricss':row['status']='cited_SC_initializer_and_estimated_spatial_components_not_full_MCA'
rows.append(dict(baseline='raise',dataset='MMAU_test_mini_external',status='all_1000_public_DIRECT_questions_not_full_RAISE',reason='Pinned author/HF public partition with exact annotation parity; reconstructed prompt; hidden9000test answers unavailable; full-agent routes remain unexecuted'))
rows.append(dict(baseline='raise',dataset='MMAR_external',status='all_1000_DIRECT_backbone_questions_not_full_RAISE',reason='Pinned original benchmark, original Qwen weights; reconstructed prompt and explicit30s frontend; routing/imagination/extraction remain unexecuted'))
rows.append(dict(baseline='phasecoder',dataset='LOCATA_external',status='actual_localization_contract_diagnostic_not_paper_reproduction',reason='31public recordings, measured coordinates and labels; original unsigned-grid evaluation and4input ablations complete; gain/signed-grid dev-only posthoc diagnosis; training label/amplitude contract unresolved'))
Path('results/tables').mkdir(exist_ok=True)
with Path('results/tables/baseline_dataset_availability.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
experiments={
'A':dict(status='cited_initializer_all_LibriCSS_and_estimated_spatial_components',evidence='90,922GT records; estimated SC6dev/54test without GT input;5,023utterance records;60real NIST and32synthetic scorer checks;5,023paired activity records fromall60estimated spatial recordings; separate oracle NSD and Octave VAD checks',missing='No full trained target-baseline evaluation; NSD component weights are not independent RTM; SC count/discovery findings apply only to the cited initializer'),
'B':dict(status='complete_eligible_dev_test_cohorts_for_supplemental_identity_diagnostic',evidence='803 initial handcrafted probes; initial matched PhaseCoder539; frozen full cohorts dev36 meetings/4638 probes, test129/12778, with matched inputs and meeting-cluster uncertainty',missing='Supplemental cross-task identity probe with oracle enrollment and nominal geometry, not original localization; no source DOA, learned SpatialNet representation or trained-model feature-removal ablation'),
'C':dict(status='restricted_oracle_segment_lexical_recovery',evidence='Ten segments, 20 utterances; raw+ArrayDPS+oracle cACGMM-MVDR 2/4/7 ch ; 100 timed-phrase records; union/best-fixed new 10/10, oracle gap 0',missing='The lexical pilot has oracle segment candidates and no seven-model matrix; a separate all60-recording activity recovery analysis uses actual SC misses and frozen session IDs'),
'D':dict(status='restricted_warm_processing_budget_diagnostic',evidence='40 measured segment actions; fixed/random/quality/confidence and exact MILP oracle; fixed-action oracle scheduling control',missing='No realistic candidate detector or end-to-end latency; FLOPs unmeasured; one dev cluster; no deployable oracle'),
'E':dict(status='partial_timed_phrase_damage',evidence='New/lost exact timed phrases per action; ArrayDPS 0/5, 2 ch 5/1, 4 ch 10/1, 7 ch 9/1; zero-phrase-damage oracle',missing='No adjudicated acoustic hallucination/artifact labels, session-ID damage, calibrated verifier or full false-recovery precision')}
recipe=json.loads(Path('results/metrics/arraydps_recipe_comparison/summary.json').read_text())
experiments['C']['additional_evidence']=dict(profile='three ArrayDPS recipes plus oracle MVDR, not seven models',
    records=recipe['action_records'],union=recipe['union_new'],best_fixed=recipe['best_fixed_new'],gap=recipe['unrestricted_oracle_gap'])
experiments['D']['additional_evidence']='Expanded60segment actions,140utterance/action records; same cost accounting;50prespecified random policy seeds and6policy comparisons'
experiments['E']['additional_evidence']=[dict(action=x['action'],new=x['new_correct'],lost=x['lost_correct']) for x in recipe['aggregate']]
guidance=json.loads(Path('results/metrics/arraydps_guidance_comparison/summary.json').read_text())
experiments['E']['controlled_normalization_followup']=dict(records=guidance['per_utterance_records'],aggregate=guidance['aggregate'],
    scope='Same development cohort; post-result hypothesis, not held-out confirmation or a fourth model')
experiments['C']['estimated_activity_recovery']='Two predeclared dev recordings;158paired records, OV40 8/14initial SC misses recovered by one original spatial predecessor action; no lexical claim or multi-model oracle'
experiments['E']['estimated_activity_risk']='OV40 false-alarm speaker-time2.601to43.559s despite improved DER and zero loss under>=50%utterance-coverage criterion; fixed initial ID mapping'
experiments['A']['estimated_NSD_extension']='1195 actual original-network windows on the same2dev recordings; qualified four-slot session adapter;474 component utterance records; SC branch is not verified independent RTM'
experiments['E']['adaptation_prior_quality']='Measured Eq10-13 integration and3934 candidate audits; OV40 correct-solo fraction68.00%to68.44%, NSD overlap recall2.21%; qualified component evidence, not adapted MCA or acoustic fidelity'
experiments['B']['LOCATA_extension']='31recordings771frames with measured geometry/GT;4frozen input ablations, original unsigned-grid results retained; posthoc dev-only gain/signed-grid diagnosis, not reproduced paper performance'
experiments['B']['missing']='NOTSOFAR identity probe uses oracle enrollment and nominal geometry; LOCATA physical label/amplitude contract unresolved; no learned SpatialNet representation or retrained feature-removal baseline'
five=json.loads(Path('results/metrics/arraydps_five_trials/summary.json').read_text())
experiments['C']['five_sample_followup']=dict(trials=five['total_sampling_trials'],records=five['utterance_action_records'],scope='Five fixed samples and mixture-only selection on the same ten oracle segments; lexical oracle is not SDR A-Max')
experiments['D']['five_sample_cost']='All five actual generations charged for mixture-ML plus selected ASR; cold loads, selector and candidate detection excluded, CPU/GPU work overlaps; not end-to-end latency'
experiments['E']['five_sample_followup']=five['aggregate']
experiments['A']['VAD_attribution']='All480speaker instances audited; nine exact-zero test misses retain79.03%of their solo speech in VAD and final activity under other IDs. Posthoc component attribution, not causal diagnosis.'
full=json.loads(Path('results/metrics/estimated_spatial_full/summary.json').read_text())
count=json.loads(Path('results/metrics/sc_count_oracle/summary.json').read_text())
budget=json.loads(Path('results/metrics/estimated_spatial_budget/summary.json').read_text())
assert full['recordings']==60 and full['utterance_records']==5023 and count['speaker_instances']==480
experiments['A']['evidence']='90,922 GT condition records; original estimated SC and spatial predecessor on all6dev/54test LibriCSS recordings;5,023 paired fixed-ID utterances;480 speaker-time ledgers;180 real NIST comparisons across SC/spatial/count-oracle outputs;32 synthetic scorer checks; insertion/reappearance/concurrency analyses'
experiments['A']['count_intervention']='Original count-only NME oracle on all60recordings;40 unchanged-count outputs byte-identical. Correct count is supplied only in this diagnostic, not estimated spatial inference.'
experiments['C']['estimated_activity_recovery']='Full60recording cohort;5,023 fixed-initial-ID records, one original statistical spatial action; activity thresholds remain5%/50%; no lexical or seven-model claim'
experiments['C']['missing']='No seven-model recovery matrix or full trained target models; lexical pilot uses oracle segments; full-cohort activity extension compares three subsets of one statistical predecessor with inherited identities'
experiments['D']['full_cohort_session_extension']=dict(recordings=54,parents=9,policy_rows=budget['policy_rows'],random_rows=budget['random_rows'],
    evidence='Offline session-level selection under measured action costs; frozen audio-only cluster-margin heuristic; all feature overhead and heuristic selection time charged; exact integer oracle and no-coverage-damage oracle',
    limitation='One action per recording; future measured costs known in replay; no utterance trigger/channel selection/deployed latency; failure-attempt cost unmeasured')
experiments['E']['estimated_activity_risk']='All60recordings: exact fixed-ID correct-time gains/losses; wrong-ID activity, unassigned-ID activity and output in reference silence partitioned separately; coarse utterance coverage damage and ordinary NIST false alarm both retained'
experiments['E']['missing']='No adjudicated acoustic hallucination/artifact labels, calibrated verifier, lexical false-recovery precision or seven-model damage comparison'
channel=json.loads(Path('results/metrics/estimated_spatial_channels/summary.json').read_text())
channel_budget=json.loads(Path('results/metrics/estimated_spatial_channels/budget_summary.json').read_text())
assert channel['additional_recordings']==120 and channel['utterance_action_records']==15069
experiments['B']['matched_channel_extension']='All60recordings: original estimated-prior spatial method on fixed2/4/7physical subsets, one method/no oracle conditioning; same float64 numerics; no source DOA or optimal-combination claim'
experiments['C']['matched_channel_extension']=dict(records=15069,initial_misses=301,actions=3,complementarity=channel['complementarity'],
    scope='Complete fixed-ID activity recovery matrix for3channel subsets of one statistical method; not lexical recovery or7trained models')
experiments['D']['matched_channel_extension']=dict(policy_rows=channel_budget['policy_rows'],random_rows=channel_budget['random_rows'],
    oracle_gaps=channel_budget['oracle_gaps'],scope='At most one whole-recording action; dynamic versus best fixed-subset oracle both have GT recording selection; measured successful costs, not deployed or failure-inclusive latency')
experiments['E']['matched_channel_extension']='15,069paired utterance/action rows across2/4/7channels; lost correct-time, coarse coverage damage and false-alarm time per action; exact no-coverage-damage budget oracle; no acoustic artifact labels'
nsd_full=json.loads(Path('results/metrics/nsd_full_cohort/summary.json').read_text())
adaptation_full=json.loads(Path('results/metrics/adaptation_full_cohort/summary.json').read_text())
transfer=json.loads(Path('results/metrics/phasecoder_locata_transfer/analysis/summary.json').read_text())
assert nsd_full['recordings']==adaptation_full['recordings']==60 and transfer['total_new_frame_predictions']==3084
experiments['A']['full_NSD_component_extension']=dict(recordings=60,windows=nsd_full['total_windows'],utterance_records=5023,
    scope='Existing qualified SC-checkpoint NSD branch, estimated priors only; not independent RTM or full MCA',
    failure_conditions=nsd_full['failure_condition_rows'],mechanisms=nsd_full['missed_utterance_mechanisms'])
experiments['B']['LOCATA_transfer_extension']=dict(recording_profiles=124,frame_predictions=3084,
    scope='Frozen exploratory common-gain/signed-decoder transfer and4channel/MPE profiles; prior unsigned eval was already inspected; physical elevation bounds remain unresolved')
experiments['C']['NSD_spatial_complementarity']=nsd_full['complementarity']
nsd_budget=json.loads(Path('results/metrics/nsd_full_cohort/budget_summary.json').read_text())
experiments['D']['NSD_spatial_extension']=dict(policy_rows=nsd_budget['policy_rows'],random_rows=nsd_budget['random_rows'],
    oracle_gaps=nsd_budget['oracle_gaps'],scope='Four component actions; one per recording; measured-cost offline replay with unchanged seeds/budget fractions, not a deployable scheduler')
experiments['E']['full_candidate_prior_quality']=dict(recordings=60,quality_rows=120,
    aggregate=adaptation_full['aggregate'],scope='Actual frequency means and estimated overlap exclusion; not clean waveform synthesis, adaptation or KD training')
Path('results/observations/experiment_status.json').write_text(json.dumps(experiments,indent=2))
figs={
1:('Speaking Duration vs Miss Rate','cited_initializer_test_component','Actual estimated SC speaker/utterance misses on54test recordings; not full MCA'),
2:('Overlap Ratio vs Error Rate','cited_initializer_test_component_and_identity_diagnostics','Actual SC DER and utterance miss distributions plus separate identity probe; no task pooling'),
3:('Speaker Count vs Counting Error','partial_estimated_count_distribution','SC automatically infers7/8/9; alltrue counts8, so true-count scaling is unidentifiable'),
4:('Spatial Separation vs Recovery Performance','withheld','External LOCATA measured coordinates now exist, but its label/amplitude contract is unresolved and these scenes have no evaluated speech-recovery outputs'),
5:('Spatial Feature Ablation','supplementary diagnostic_and_inference_time_ablation','Handcrafted/PhaseCoder identity probes plus4measured-coordinate LOCATA channel/MPE ablations; unresolved localization contract, not retrained baselines'),
6:('Per-utterance Model Success Heatmap','complete_component_activity_matrix_and_restricted_ASR_pilot','All301initial test misses by3estimated-prior physical subsets plus qualified NSD, fixed IDs; separate20utterance ASR pilot and459-frame direction matrix. Components/subsets are not seven trained models'),
7:('Unique Recovery / Model Complementarity','measured_component_complementarity_and_timed_phrase_pilot','Complete4action activity union/unique counts with paired nine-parent uncertainty; separate ASR pilot union/bestfixed both10 and direction-only complementarity. No seven-model complementarity claim'),
8:('Oracle vs Fixed vs Heuristic Recovery','measured_cost_session_selection_and_restricted_segment_pilot','All54test recordings with3channel actions plus qualified NSD; exact dynamic/fixed-action recording-selection controls, fixed/random/low-margin policies. No deployable oracle or realistic utterance detector'),
9:('Recovery Recall vs Compute Budget','measured_cost_curves_and_observed_Pareto','11budgets,132nonrandom and550random four-action outcomes, plus retained earlier channel-only analysis; actual-cost empirical frontiers; successful wall-time costs only, not FLOPs or failure-inclusive deployed latency'),
10:('Correct Recovery vs False Recovery','partial damage proxy','New versus lost timed phrases plus all60recording fixed-ID activity gains/damage measured; acoustic false recovery remains unadjudicated'),
11:('Qualitative Failure Case','actual_component_timeline_and_ASR_pilot','Real waveform/spectrogram/GT/estimated SC/refined activity; first chronological dev miss selected without refinement outcome'),
12:('Baseline Performance / Runtime / GPU Memory','partial within-task pilot','ArrayDPS/cACGMM ASR costs plus separate component validation; no cross-task ranking')}
Path('results/figures/requested_figure_status.json').write_text(json.dumps({k:dict(title=v[0],status=v[1],reason=v[2]) for k,v in figs.items()},indent=2))
