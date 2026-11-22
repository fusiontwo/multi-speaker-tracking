"""Attach executed synthesis evidence without promoting incomplete paper status."""
from pathlib import Path
import datetime
import json
from evaluation.io import digest


def main():
    summary_path=Path('results/metrics/mca_adaptation_synthesis/summary.json')
    s=json.loads(summary_path.read_text());test=next(x for x in s['aggregate'] if x['split']=='test')
    pool=test['stages'][1]
    validation=Path('results/logs/mca_synthesis_validation.json')
    assert json.loads(validation.read_text())['recordings']==60
    path=Path('baselines/mca_dcf_ds/status.json');status=json.loads(path.read_text())
    status['state']='Original SC/spatial and qualified NSD/Eq10-13 components on all60 LibriCSS recordings; all60 Eq14 waveform synthesis (240.292h) replay-verified; original full NSD one-update KD contract; full MCA training not complete'
    status['remaining']='Original NOTSOFAR initializer; independently trained RTM NSD and exact MC configuration/weights; full SI-SSD; original selection/simulation recipe and verified specially trained teacher; generated-corpus feature/enrollment training integration and original five-epoch adaptation'
    for evidence in [str(summary_path),str(validation),'results/metrics/mca_kd_contract/summary.json',
                     'results/metrics/mca_synthesis_integration/summary.json','results/logs/mca_synthesis_integration_validation.json']:
        if evidence not in status['evidence']:status['evidence'].append(evidence)
    status['original_five_epoch_adaptation_complete']=False
    path.write_text(json.dumps(status,indent=2)+'\n')
    observation=dict(type='component_observation_not_paper_model_claim',title='Generated hours do not guarantee sustained, clean adaptation candidates',
        research_question='Do current spatial/NSD pseudo-labels yield sufficient sustained single-speaker material?',
        experimental_setup='All6dev/54test LibriCSS recordings, fixed estimated Eq10-13 prior, maximal exclusive runs, ten uniformly sampled without replacement; original JSALT defaults; GT only after generation.',
        quantitative_evidence=dict(generated_seconds=s['generated_seconds'],mixtures=s['mixtures'],
            sampled_test_segments=pool['segments'],sampled_test_duration_quantiles=pool['duration_quantiles'],
            correct_solo_and_contamination=pool['quality_ratios'],
            zero_candidate_slots=test['zero_candidate_slots'],slots_with_ten_1s=test['slots_with_ten_1s'],speaker_slots=test['estimated_speaker_slots']),
        supporting_figure_table=['results/figures/mca_adaptation_candidate_audit.pdf','results/tables/mca_adaptation_candidate_audit.csv','results/tables/mca_synthesis_sessions.csv'],
        interpretation='Actual four-hour-per-recording generation repeatedly reuses short, imperfect pseudo-clean segments. The selected test pool has median144ms; generated duration alone is an inadequate data-quality summary.',
        why_existing_methods_are_insufficient='These executed components and explicit local selection rule do not guarantee long exclusive segments or correct solo labels; this does not establish insufficiency of the original trained MCA system.',
        implication_for_new_system_design='Hypothesis: measure continuity and independent verification as well as confidence when choosing adaptation material; verify downstream impact with a trained original teacher before claiming benefit.',
        limitations_alternative_explanations=['Unverified SC NSD branch training role','Exact original segmentation/confidence policy unavailable','Existing exploratory test exposure','One fixed sampling seed; parent intervals condition on this pool','Temporal alignment and domain mismatch','Correct-solo label coverage is not an acoustically clean reference'],
        source_hashes={str(summary_path):digest(summary_path),str(validation):digest(validation)},full_paper_reproduction=False)
    Path('results/observations/synthesis_observation.json').write_text(json.dumps(observation,indent=2))
    exp=Path('results/observations/experiment_status.json');value=json.loads(exp.read_text())
    value['adaptation_synthesis_extension']=dict(recordings=60,mixtures=s['mixtures'],generated_seconds=s['generated_seconds'],
        status='completed_waveform_generation_and_independent_replay',full_MCA_training=False,evidence=str(summary_path))
    exp.write_text(json.dumps(value,indent=2))
    items=[]
    for baseline in ['patse','mca_dcf_ds','beyond_der','phasecoder','raise','arraydps','spatialnet']:
        p=Path('baselines')/baseline/'status.json';item=json.loads(p.read_text())
        for e in item['evidence']:assert Path(e).is_file(),e
        items.append(dict(baseline=baseline,complete=item['full_paper_reproduction'],
            current_evidence=item['state'],remaining=item['remaining'],status_path=str(p),sha256=digest(p)))
    audit=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        full_seven_baseline_completion=all(x['complete'] for x in items),baselines=items,
        experiment_status_path=str(exp),experiment_status_sha256=digest(exp),
        figures_status_path='results/figures/requested_figure_status.json',
        latest_added_work=['All60 actual seven-channel Eq14 generation and full independent waveform replay',
            '112473 candidate-quality rows and 482 speaker-slot audits','Literal-KD full original architecture one-update contract and reusable five-epoch training core',
            'Actual generated waveform -> native Kaldi/i-vectors -> full original NSD KD update, one development example'],
        unfulfilled_scope='Original trained seven-baseline reproduction and full A-E remain incomplete; implementation checks are not performance evidence.')
    Path('results/observations/completion_audit.json').write_text(json.dumps(audit,indent=2))
    for path in ['README.md','baselines/mca_dcf_ds/README.md','docs/specs/mca_dcf_ds.md','docs/commands.md']:
        p=Path(path);text=p.read_text()
        marker='\n\n## Actual Eq.14 synthesis and KD-core extension\n'
        if marker in text:text=text.split(marker)[0]
        link='docs/mca_adaptation_synthesis.md' if path=='README.md' else '../../docs/mca_adaptation_synthesis.md' if path.startswith('baselines') else '../mca_adaptation_synthesis.md' if '/specs/' in path else 'mca_adaptation_synthesis.md'
        text+=marker+f'All60 LibriCSS recordings now have actual seven-channel synthesis and independent full waveform replay: 25,026 mixtures / 240.292h. The full original NSD architecture also completes one real-input KD optimizer contract; reusable five-epoch training code is present. **Original MCA teacher training and full five-epoch adaptation are still incomplete.** [Exact equations, configuration, commands, quality measurements and limits]({link}). The global requirement audit is `results/observations/completion_audit.json`; no incomplete target baseline is marked complete.\n'
        p.write_text(text)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
