"""Publish follow-up status only after all real execution and parity checks pass."""
import json
import csv
from pathlib import Path
from evaluation.io import digest


def main():
    evidence=json.loads(Path('results/logs/original_asr_followup_validation.json').read_text())
    assert evidence['status']=='verified_original_ASR_and_qualified_spatial_followup'
    nsd=json.loads(Path('results/metrics/nsd_initialized_spatial/summary.json').read_text())
    asr=json.loads(Path('results/metrics/libricss_original_asr_test/analysis.json').read_text())
    budget=json.loads(Path('results/metrics/nsd_initialized_spatial/budget_summary.json').read_text())
    additions={
        'spatialnet':('Full Small/Large supervised/continuous paths plus actual original LibriCSS BLSTM/Kaldi session0 callback; contract integration and full raw-channel ASR evaluated; original trained separation missing',
            'Original LibriSpeech100/360, REVERB noise and gpuRIR corpus; full supervised training and held-out separation; unresolved task-specific normalization/kernel discrepancy',
            ['results/metrics/spatialnet_original_asr_contract.json','results/metrics/libricss_original_asr_dev/summary.json','results/metrics/libricss_original_asr_test/summary.json']),
        'mca_dcf_ds':('Original estimated SC/spatial and qualified NSD on60 LibriCSS recordings; added NSD-initialized Eq9-13 spatial path on all60 with NIST parity, fixed-ID failure/oracle and5-action replay; prior synthesis/native corpus retained; full trained MCA missing',
            'Original NOTSOFAR initializer; independently trained RTM and exact MC configuration/weights; verified simulation-trained teacher and original five-epoch adaptation/KD; earlier synthesis is from the separately qualified old path',
            ['results/metrics/nsd_initialized_spatial/summary.json','results/metrics/nsd_initialized_spatial/budget_summary.json','results/metrics/nsd_initialized_spatial/nist_parity/summary.json','results/metrics/nsd_channel_fusion_diagnostic/fusion/summary.json'])}
    for name,(state,remaining,paths) in additions.items():
        path=Path('baselines')/name/'status.json';old=json.loads(path.read_text())
        old_state,old_remaining=old['state'],old['remaining']
        old.update(state=state,remaining=remaining,full_paper_reproduction=False,trained_local_full_dataset_evaluation=False)
        old['evidence']=list(dict.fromkeys(old['evidence']+paths))
        path.write_text(json.dumps(old,indent=2)+'\n')
        readme=path.with_name('README.md');text=readme.read_text().replace(old_state,state).replace(old_remaining,remaining)
        text+='\nLatest qualified execution and source corrections: [original ASR / NSD-spatial follow-up](../../docs/original_asr_followup.md). Full trained reproduction remains incomplete.\n'
        readme.write_text(text)
    availability=Path('results/tables/baseline_dataset_availability.csv')
    with availability.open() as stream: rows=list(csv.DictReader(stream))
    for row in rows:
        if row['baseline']=='spatialnet':
            row['reason']='Full Small/Large code and real optimization/resume contracts; original ASR callback integrated. Original trained separation and corpus remain missing; raw-channel ASR is not SpatialNet performance.'
        elif row['baseline']=='mca_dcf_ds':
            row['reason']=additions['mca_dcf_ds'][1]
            if row['dataset']=='libricss':
                row['status']='cited_SC_qualified_NSD_and_NSD_spatial_components_not_full_trained_MCA'
    with availability.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    path=Path('results/observations/experiment_status.json');experiments=json.loads(path.read_text())
    experiments['A']['NSD_initialized_spatial']=dict(recordings=60,utterances=5023,summary='results/metrics/nsd_initialized_spatial/summary.json',scope='Qualified NSD and literal spatial equations; not independent RTM/full MCA')
    experiments['A']['original_raw_ASR']=dict(recordings=54,utterances=4479,WER=asr['WER_parent_CI'],scope='Original BLSTM/LM, raw channel0, oracle utterance boundaries; no discovery/separation claim')
    experiments['LibriCSS_source_reuse_qualification']=dict(audit='results/metrics/libricss_source_reuse.json',
        shared_dev_test_source_ids=430,shared_speakers=31,test_occurrences_using_dev_sources=946,
        scope='All LibriCSS results use the official recording split; source independence and unseen-source generalization are not established.')
    experiments['C']['five_component_actions']=nsd['complementarity']
    experiments['D']['five_component_actions']=dict(policy_rows=budget['policy_rows'],oracle_gaps=budget['oracle_gaps'],quality_choices=budget['quality_choices'],scope='Whole-recording measured-cost replay, energy-contrast proxy, no isolated/deployed latency claim')
    experiments['E']['NSD_initialized_spatial']=[dict(split=r['split'],recovered=r['recovered'],coverage_damage=r['damage']) for r in nsd['aggregate']]
    path.write_text(json.dumps(experiments,indent=2)+'\n')
    path=Path('results/figures/requested_figure_status.json');figures=json.loads(path.read_text())
    for number,name in [('2','nsd_initialized_spatial_failure'),('6','nsd_initialized_complementarity'),
        ('7','nsd_initialized_complementarity'),('8','nsd_initialized_compute_recovery'),
        ('9','nsd_initialized_compute_recovery'),('10','nsd_initialized_recovery_damage'),('12','libricss_original_asr_overlap_conditions')]:
        figures[number]['original_ASR_NSD_spatial_followup']=dict(figure=name,qualification='Original raw-ASR or qualified activity components; not seven full trained baselines')
    path.write_text(json.dumps(figures,indent=2)+'\n')
    c=nsd['complementarity'];test=next(r for r in nsd['aggregate'] if r['split']=='test')
    observations=[dict(number='NSD-spatial-1',status='observed_qualified_component_result',
        research_question='Can the available NSD-initialized spatial path recover initial SC misses?',
        experimental_setup='54 test recordings/9parent sessions; estimated priors, fixed initial identity matching,5%/50% thresholds; previously inspected corpus',
        quantitative_evidence=dict(DER_before_after=test['DER'],recovered=test['recovered'],damage=test['damage'],complementarity=c),
        supporting_figures=['nsd_initialized_spatial_failure','nsd_initialized_complementarity'],
        interpretation='Recovery, damage and union headroom are measured independently; pipeline variants are not independent complete models.',
        why_evaluated_methods_are_insufficient='Inherited-slot actions cannot cover a GT identity absent from the frozen initial assignment; this is a contract-specific limitation, not acoustic impossibility.',
        implication_for_system_design='Test identity creation/reassignment separately from same-slot activity repair, and require incremental recovery plus damage evidence before adding scheduling complexity.',
        limitations_alternative_explanations=nsd['limits']),
        dict(number='ASR-1',status='observed_original_raw_ASR_result',
        research_question='How much recognition error remains when true utterance boundaries are supplied?',
        experimental_setup='All4479 held-out LibriCSS oracle utterances; original raw channel0 BLSTM/Kaldi LM; decoder setting frozen on544session0utterances',
        quantitative_evidence=dict(word_errors=asr['word_errors'],reference_words=asr['reference_words'],WER=asr['WER_parent_CI'],conditions=asr['conditions']),
        supporting_figures=['libricss_original_asr_overlap_conditions','libricss_original_asr_overlap_error'],
        interpretation='These word errors are separate from diarization misses. Associations with overlap do not identify a causal mechanism.',
        why_evaluated_methods_are_insufficient='Perfect boundary availability alone does not guarantee correct words for this fixed raw-channel recognizer.',
        implication_for_system_design='Verify lexical correctness separately from detected activity; an activity-only recovery matrix cannot establish ASR recovery.',
        limitations_alternative_explanations=asr['limitations'])]
    Path('results/observations/original_asr_spatial_observations.json').write_text(json.dumps(dict(
        observations=observations,full_seven_baseline_reproduction=False,
        generator_sha256=digest(__file__),source_hashes={p:digest(p) for p in [
            'results/metrics/nsd_initialized_spatial/summary.json','results/metrics/libricss_original_asr_test/analysis.json']}),indent=2)+'\n')
    print('Refreshed executed follow-up status; no full-paper completion flags changed to true.')


if __name__=='__main__':main()
