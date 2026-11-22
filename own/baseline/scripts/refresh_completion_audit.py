"""Refresh the requirement audit from actual baseline evidence, never scheduling."""
from datetime import datetime,timezone
import json
import csv
from pathlib import Path

from evaluation.io import digest


def update_local_evidence():
    root=Path('results/metrics/beyond_der_local')
    tag='triple' if (root/'analysis_triple/summary.json').exists() else 'pair'
    path=root/('analysis_'+tag)/'summary.json'
    if not path.exists():
        return
    summary=json.loads(path.read_text())
    profiles=summary['profiles']
    eda=root/'analysis_eda/summary.json'
    profiles_all=list(profiles)
    if eda.is_file():
        for corpus,n in [('notsofar',129),('libricss',54)]:
            assert json.loads((root/'eda_baseline'/corpus/'completion.json').read_text())['sessions']==n
        profiles_all.append('eda_baseline')
    for profile in profiles:
        receipt=json.loads(Path('results/logs/beyond_der_'+profile+'_evaluation_receipt.json').read_text())
        assert receipt['status']=='completed' and receipt['returncode']==0
        for dataset,count in [('notsofar',129),('libricss',54)]:
            done=json.loads((root/profile/dataset/'completion.json').read_text())
            assert done['sessions']==count
    status_path=Path('baselines/beyond_der/status.json')
    status=json.loads(status_path.read_text())
    status.update(state=f'Full architectures/losses; {len(profiles)} completed full-size local TA objectives, 150 epochs per stage, each evaluated on129NOTSOFAR/54LibriCSS test recordings',
        remaining='Original 80kh pretraining and original pretrained benchmark/EDA-objective tables; unresolved author frontend/padding/PIT/clipping and BatchNorm choices',
        trained_local_full_dataset_evaluation=True,full_paper_reproduction=False,
        local_evaluation_scope='Primary split uses one prespecified device per meeting. Original-corpus and participant-roster transfers have separate scope, predictions and score receipts.',
        completed_local_profiles=profiles_all)
    for domain in ['beyond_der_ami','beyond_der_ami_eda/available_pair','beyond_der_ami_eda/all','beyond_der_voxconverse','beyond_der_ramc','beyond_der_ramc_repack','beyond_der_dihard_sample','beyond_der_aishell4','beyond_der_alimeeting','beyond_der_local/analysis_eda','beyond_der_local/nist_all_local','mcorec_roster']:
        report=Path('results/metrics')/domain/'summary.json'
        if report.exists():
            status['state']+='; '+domain+' verified.'
            if str(report) not in status['evidence']:status['evidence'].append(str(report))
    status['evidence']=list(dict.fromkeys(status['evidence']+[str(path)]))
    status_path.write_text(json.dumps(status,indent=2)+'\n')
    experiment_path=Path('results/observations/experiment_status.json')
    experiment=json.loads(experiment_path.read_text())
    experiment['A']['local_Beyond_DER']=dict(profiles=profiles,recordings_per_profile=183,
        reference_utterances_per_profile=34256,summary=str(path),original_paper_reproduction=False,
        scope='Full-size local TA; independent estimated counts; exact-zero speaker miss and separate5%-coverage utterance miss; original80khpretraining absent')
    experiment['A']['missing']='Original pretrained target-baseline benchmarks remain incomplete; local TA outcomes and cited SC/NSD components are separately qualified.'
    experiment['C']['local_Beyond_DER']=dict(summary=summary['activity_complementarity'],
        scope='Post-hoc activity oracle under separately GT-mapped independent systems; no word/source recovery or deployable identity matching')
    experiment['E']['local_Beyond_DER']='Previously covered utterances losing coverage are measured for every completed local TA action; not lexical damage or adjudicated false acoustic recovery.'
    experiment['E']['RAISE_component_case']='Actual original SAM EXTRACT passes disclosed RMS gate but final QA is incorrect; DIRECT also incorrect; one fixed case, no full-router or corpus-rate claim.'
    experiment_path.write_text(json.dumps(experiment,indent=2)+'\n')
    figures_path=Path('results/figures/requested_figure_status.json')
    figures=json.loads(figures_path.read_text())
    for number,suffix in [('1','speaker_duration'),('2','overlap'),('3','counting'),('12','performance')]:
        figures[number]['local_Beyond_DER_figure']='beyond_der_local_'+tag+'_'+suffix
    figures['3'].update(status='local_trained_count_strata_and_cited_initializer_distribution',
        reason='Completed local TA objectives: NOTSOFAR3-7reference speakers; LibriCSS remains fixed8speakers. Original80khpretraining absent; no universal speaker-count scaling claim.')
    figures['11']['RAISE_component_case']='raise_extraction_single_case: real audio/spectra and post-execution QA grading; source-activity GT unavailable.'
    figures_path.write_text(json.dumps(figures,indent=2)+'\n')
    table=Path('results/tables/baseline_dataset_availability.csv')
    with table.open() as stream: rows=list(csv.DictReader(stream))
    for row in rows:
        if row['baseline']=='beyond_der':
            if row['dataset'] in ['notsofar','libricss']:
                row['status']='full_test_cohort_local_trained_TA_not_original_pretraining'
                row['reason']=status['remaining']+'; '+str(len(profiles))+' completed local objectives, see '+str(path)
                if eda.is_file():
                    row['status']='full_test_TA_three_objectives_and_EDA_local_150_epochs'
                    row['reason']='Completed 150-epoch local EDA and three TA profiles, development-ranked averaging and recording-level NIST parity. The original 80,000-hour pretraining and benchmark tables remain outstanding.'
            elif row['dataset']=='mcorec':
                row['status']='train_dev_used_no_test_labels'
                row['reason']=status['remaining']+'; MCoRec test speech-time labels unavailable.'
                if Path('results/metrics/mcorec_roster/summary.json').is_file():
                    row['status']='all_67_test_participant_rosters_four_audio_only_profiles'
                    row['reason']+=' Four mono models scored against publisher target participant count. Test active-speaker count and DER are unobserved.'
        elif row['baseline']=='raise':
            row['reason']=row['reason'].replace('authorized Stable Audio/SAM weights and router API access','router API authentication and full-agent evaluation').replace('routing/imagination/extraction remain unexecuted','routing remains unexecuted; original generation and one EXTRACT component case executed separately')
    with table.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def main():
    update_local_evidence()
    entries=[]
    for name in ['patse','mca_dcf_ds','beyond_der','phasecoder','raise','arraydps','spatialnet']:
        path=Path('baselines')/name/'status.json'
        s=json.loads(path.read_text())
        complete=s.get('full_paper_reproduction',False)
        entries.append(dict(baseline=name,complete=complete,current_evidence=s.get('state'),
            remaining=s['remaining'],status_path=str(path),sha256=digest(path)))
    experiment=Path('results/observations/experiment_status.json')
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),full_seven_baseline_completion=all(row['complete'] for row in entries),
        baselines=entries,experiment_status_path=str(experiment),experiment_status_sha256=digest(experiment),
        figures_status_path='results/figures/requested_figure_status.json',
        latest_added_work=[
            'Full SpatialNet Small/Large supervised/continuous paths and actual aligned-sample optimization/resume/gradient validation; original corpus and session0 ASR remain missing',
            'PATSE full Eq12-14 PT+FT driver and strict supervision/inference; analytic non-speech optimizer contract only, not original training',
            'All60 native generated-corpus frontends:25026mixtures,86455081frames,203704windows; complete source-session enrollment profile explicitly distinct',
            'Connected full PATSE reconstruction and actual real-array forward/backward; original FFI recomputation gradient parity',
            'Authorized Stable Audio and SAM-Audio model access; completed original generator and full original EXTRACT component; actual IMAGINE validation fallback retained',
            'Full-size Beyond DER local training/evaluation tracked by stage receipts; use workflow state, never infer success from a scheduled command'],
        completed_followup_evidence={p:digest(p) for p in [
            'results/logs/adaptation_features_validation.json',
            'results/logs/patse_connected_network_validation.json',
            'results/logs/patse_checkpointing_parity.json',
            'results/metrics/patse_session_validation/summary.json',
            'results/metrics/raise_imagination_validation/summary.json',
            'results/metrics/raise_imagination_branch/summary.json']},
        unfulfilled_scope='Original trained seven-baseline reproduction and full A-E remain incomplete. Software validation and local supplementary training do not establish original-paper reproduction.')
    for path in ['results/metrics/raise_extraction_validation/summary.json',
                 'results/metrics/spatialnet_supervised_contract_small_v3/summary.json',
                 'results/metrics/spatialnet_supervised_contract_large/summary.json',
                 'results/metrics/patse_supervised_contract_v3/summary.json',
                 'results/logs/supervised_extension_validation.json',
                 'results/metrics/beyond_der_local/analysis_pair/summary.json',
                 'results/metrics/beyond_der_local/analysis_triple/summary.json']:
        if Path(path).exists():
            result['completed_followup_evidence'][path]=digest(path)
    extra=Path('results/logs/original_asr_followup_validation.json')
    if extra.exists():
        verified=json.loads(extra.read_text())
        assert verified['status']=='verified_original_ASR_and_qualified_spatial_followup'
        result['completed_followup_evidence'][str(extra)]=digest(extra)
        result['latest_added_work'][0]='Full SpatialNet Small/Large supervised paths and actual original session0 ASR callback; original training corpus and completed optimization remain missing'
        result['latest_added_work']+=['Original LibriCSS BLSTM/Kaldi raw-channel ASR:544dev+4479test, independent author scorer parity and corrected reporter bugs',
            'Qualified NSD-initialized spatial Eqs9-13 on60recordings, independent NIST parity,5023fixed-ID records and5-action cost/damage replay; not trained MCA']
    raise_extra=Path('results/logs/raise_workflow_validation.json')
    if raise_extra.exists():
        evidence=json.loads(raise_extra.read_text())
        assert evidence['status']=='verified_real_IMAGINE_and_durable_workflow_not_full_RAISE'
        result['completed_followup_evidence'][str(raise_extra)]=digest(raise_extra)
        result['latest_added_work'].append('Durable full-agent RAISE runner; actual4-reference IMAGINE joint inference on an exposed fixture, incorrect;2000full-agent inputs prepared; paid API execution deferred by user')
    non_api_path=Path('results/logs/non_api_followup_validation.json')
    if non_api_path.exists():
        verified=json.loads(non_api_path.read_text())
        assert verified['status']=='verified_non_API_implementation_followup_not_full_reproduction'
        result['completed_followup_evidence'][str(non_api_path)]=digest(non_api_path)
        result['latest_added_work'] += [
            '120 derived ARK files losslessly archived;6,344,133,348 bytes recovered;300 final NSD artifacts unchanged',
            '1,103 development reference windows measured; affine timing fit checked on disjoint windows;0/6 complete recordings accepted; no SI-SDR/SDR authorized',
            'Explicit mask-domain objective and cited author MVDR; full61,086,340-parameter MC with oracle activity executes3 updates on original7-channel sample; not original joint training',
            '150 unit tests passed; no paid API calls made in this follow-up']
    calibration_path=Path('results/logs/existence_calibration_validation.json')
    if calibration_path.exists():
        verified=json.loads(calibration_path.read_text())
        assert verified['status']=='verified_development_fitted_count_confidence_not_full_reproduction'
        result['completed_followup_evidence'][str(calibration_path)]=digest(calibration_path)
        result['latest_added_work'].append('Actual61dev recordings x3local TA models; development-only temperature fit and549stored Test model-recording scores;154tests; count decisions unchanged; false-recovery calibration remains incomplete')
    preparation_path=Path('results/logs/spatialnet_training_preparation_validation.json')
    if preparation_path.exists():
        verified=json.loads(preparation_path.read_text())
        assert verified['status']=='verified_training_asset_preparation_workflow_not_completed_training'
        result['completed_followup_evidence'][str(preparation_path)]=digest(preparation_path)
        result['latest_added_work'][0]='Full SpatialNet source inventory132553, original REVERB noise and gpuRIR verified; whole original FLAC acquisition and durable training/evaluation workflow started; full training remains incomplete'
        result['latest_added_work'].append('158 tests; previous remote training failed after15updates with HTTP429; whole local original-corpus acquisition replaces per-step remote IO; deferred RAISE model caches explicitly evicted with pinned restore receipts')
        result['active_workflow_state_path']='results/logs/spatialnet_full_source_workflow/state.json'
    from scripts.update_measured_recovery_status import update_audit
    if Path('results/metrics/locata_patse_paired_room/summary.json').exists():update_audit(result)
    incident=Path('results/logs/host_incident_20261122/boot_audit.json')
    if incident.is_file():
        result['active_workflow_state_path']='results/logs/serial_experiments/state.json'
        result['completed_followup_evidence'][str(incident)]=digest(incident)
        result['host_interruption']='System-wide OOM kernel panic. Native checkpoints on disk survive. Original whole-source training audio on tmpfs was lost.'
    Path('results/observations/completion_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(full_seven_baseline_completion=result['full_seven_baseline_completion'],baselines=len(entries),completed_evidence=len(result['completed_followup_evidence']))))


if __name__=='__main__':main()
