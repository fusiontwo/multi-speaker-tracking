"""Evidence-linked observation records; component findings are not paper rankings."""
from pathlib import Path
import json
from evaluation.io import digest


def main():
    paths={
        'nsd':'results/metrics/nsd_full_cohort/summary.json',
        'budget':'results/metrics/nsd_full_cohort/budget_summary.json',
        'prior':'results/metrics/adaptation_full_cohort/summary.json',
        'phase':'results/metrics/phasecoder_locata_transfer/analysis/summary.json'}
    loaded={k:json.loads(Path(p).read_text()) for k,p in paths.items()}
    nsd=loaded['nsd'];test=next(r for r in nsd['aggregate'] if r['split']=='test')
    comp=nsd['complementarity'];budget=loaded['budget']
    half=next(r for r in budget['oracle_gaps'] if r['budget_fraction']==.5)
    phase=loaded['phase']
    four=next(r for r in phase['complementarity'] if r['split']=='eval' and r['profile']=='shared_gain4')
    delta=next(r['difference'] for r in phase['paired_differences'] if r['split']=='eval' and r['profile']=='shared_gain4')
    quality=next(r for r in loaded['prior']['aggregate'] if r['split']=='test')
    observations=[dict(
        id='Component observation 1',
        research_question='Can the available NSD branch recover missed activity when conditioned on estimated initial identities?',
        experimental_setup='All 6 dev / 54 test LibriCSS recordings; frozen four-slot adapter, 800/100-frame windows/hop, threshold0.5; initial session IDs fixed for recovery/damage. Original SC checkpoint NSD branch, not verified independent RTM/MCA.',
        quantitative_evidence=dict(test_recordings=54,parents=9,windows=nsd['total_windows'],
            initial_misses=test['initial_misses'],recovered=test['recovered'],damaged=test['damaged'],
            DER_before_after=test['DER_before_after'],DER_difference=test['DER_difference'],
            false_alarm_seconds=[test['before_false_alarm_seconds'],test['false_alarm_seconds']],
            remaining_miss_mechanisms=[r for r in nsd['missed_utterance_mechanisms'] if r['split']=='test']),
        supporting_figure_table=['results/figures/nsd_full_failure_and_damage.pdf','results/tables/nsd_full_sessions.csv','results/failure_analysis/nsd_full_utterances.jsonl'],
        interpretation='No initial miss reaches the fixed50% recovery threshold. Of299 remaining misses,95 lack an initial mapped identity and160 have no selected-window support;44 remain missed despite support. Structural gating must be distinguished from posterior rejection.',
        why_existing_methods_are_insufficient='This evaluated component cannot introduce a new identity absent from its inherited slots; activity expansion also adds substantial false-alarm time. This does not establish the failure of the unavailable fully trained MCA system.',
        implication_for_new_system_design='Hypothesis: test missing-identity discovery and window eligibility separately from acoustic posterior refinement; evaluate false activity and preservation alongside recall.',
        limitations_alternative_explanations=['Qualified checkpoint role and adapter differ from verified full RTM/MCA.','Domain mismatch and the four-slot selection rule can explain poor neural outputs.','Activity coverage is not recovered intelligible speech or correct words.','Prior test outcomes were inspected; this extension is exploratory.']),
        dict(id='Component observation 2',
        research_question='Does adding another action create unrestricted or budget-limited recovery headroom?',
        experimental_setup='Complete301-by4 initial-miss matrix: fixed2/4/7-channel statistical refinement plus qualified NSD;54 full-recording action costs;11 budgets and50 fixed random seeds.',
        quantitative_evidence=dict(complementarity=comp,half_budget=half,
            full_budget_recording_oracle=budget['full_budget_recording_oracle'],policy_rows=budget['policy_rows'],random_rows=budget['random_rows']),
        supporting_figure_table=['results/figures/nsd_spatial_recovery_complementarity.pdf','results/figures/nsd_spatial_compute_recovery.pdf','results/figures/nsd_spatial_pareto_damage.pdf','results/recovery_oracle/nsd_spatial_success_matrix.csv'],
        interpretation='The unrestricted activity union equals the observed best fixed action:150recoveries, gap0. At half budget, GT-aware recording/action selection yields137 versus129 for GT-aware recording selection with the best fixed action. The8-utterance gap is conditional on measured costs and the evaluated cohort.',
        why_existing_methods_are_insufficient='The qualified neural action adds no unique recovery in this cohort. A claim that model diversity automatically produces useful recovery headroom is unsupported here.',
        implication_for_new_system_design='Hypothesis: justify scheduling with matched-cost gains beyond a best-fixed-action recording-selection control; permit a simple fixed or bypass policy if the gap vanishes.',
        limitations_alternative_explanations=['The actions are components/subsets, not four complete trained baselines.','Oracle choices use GT and known future measured costs; not deployable policies.','One action per recording differs from per-utterance switching.','Interrupted-attempt duration, feature startup and FLOPs are unmeasured; no ASR recovery or calibrated confidence is claimed.']),
        dict(id='Spatial diagnostic observation 3',
        research_question='Do physical channel subsets offer complementary directions under the explicit transferred input contract?',
        experimental_setup='Unchanged official PhaseCoder checkpoint;31LOCATA recordings,124profile runs and3084new frame predictions. Eval has459majority-VAD speech frames in26recordings. Common eight-channel-derived gain and signed azimuth decoder are exploratory contract hypotheses.',
        quantitative_evidence=dict(four_channel_complementarity=four,paired_four_minus_eight_accuracy=delta,
            frame_predictions=3084,evaluation_speech_frames=459),
        supporting_figure_table=['results/figures/phasecoder_transfer_complementarity.pdf','results/figures/phasecoder_transfer_false_and_damage.pdf','results/figures/phasecoder_transfer_angular_separation.pdf','results/metrics/phasecoder_locata_transfer/analysis/eval_success_matrix.csv'],
        interpretation='Four channels gain58correct directions but lose73relative to eight. The four-profile GT union adds65correct directions over the best fixed profile, while the paired4-minus8accuracy interval includes zero. There is no simple monotonic angular-separation collapse in these strata.',
        why_existing_methods_are_insufficient='A single direction head covers at most one active source per frame; low nearest-source error can coexist with low multi-source recall. An unverified input/label convention can dominate an apparent feature failure.',
        implication_for_new_system_design='Hypothesis: validate physical coordinates and model input conventions before attributing failure to spatial features, then jointly test subset selection and damage verification.',
        limitations_alternative_explanations=['This does not reproduce the original training contract or exact paper table.','Original unsigned evaluation outputs had already been inspected.','A direction match is not recovered audio, words or speaker identity.','The union includes an out-of-training-range2-channel profile and zero-MPE ablation.','Angular bins have only2–9recordings and room/activity/geometry confounding.']),
        dict(id='Candidate-quality observation 4',
        research_question='Does estimated overlap exclusion substantially purify adaptation candidates?',
        experimental_setup='Actual frequency means saved from original float64 cACGMM masks across all60LibriCSS recordings; exact sample partition; unchanged0.2spatial/0.5NSD thresholds; initial identity mapping fixed.',
        quantitative_evidence=quality,
        supporting_figure_table=['results/figures/adaptation_full_prior_quality.pdf','results/metrics/adaptation_full_cohort/prior_quality.jsonl','results/metrics/adaptation_full_cohort/overlap_detection.jsonl'],
        interpretation='Test correct-solo candidate precision changes84.90% to85.04%. The qualified overlap detector recall is1.30%; filtering retains nearly all candidate overlap and also discards some correct-solo time.',
        why_existing_methods_are_insufficient='These computed candidates cannot be treated as clean supervision merely because the equations executed; their estimated overlap and identity quality must be audited.',
        implication_for_new_system_design='Hypothesis: measure pseudo-label precision and retained useful duration before spending adaptation compute, and separate detector failure from synthesis/training failure.',
        limitations_alternative_explanations=['The available SC-checkpoint NSD is not verified as independent RTM.','This is candidate-label quality, not clean-waveform quality or adaptation gain.','Full SI-SSD, synthesis, adaptation and KD remain unexecuted.'])]
    result=dict(status='measured_component_observations_and_explicit_design_hypotheses',
        full_seven_baseline_reproduction=False,observations=observations,
        source_hashes={p:digest(p) for p in paths.values()},generator_sha256=digest(__file__),
        novelty_scope='No new system novelty claim. Existing low-activity loss and selective-reprocessing literature is discussed in docs/novelty_followup.md.')
    target=Path('results/observations/transfer_nsd_observations.json');target.write_text(json.dumps(result,indent=2))
    print(f'Saved{len(observations)} evidence-linked component observations; design implications remain hypotheses.')


if __name__=='__main__':main()
