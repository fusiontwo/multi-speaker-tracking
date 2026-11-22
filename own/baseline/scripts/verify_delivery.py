"""Cross-check the final delivered artifacts against provenance and visual review.

Run after provenance capture, artifact validation and actual page inspection.
This script does not perform or certify a visual inspection itself.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess
from evaluation.io import digest


def main():
    root=Path('results/logs')
    provenance=json.loads((root/'reproducibility.json').read_text())
    artifacts=json.loads((root/'artifact_validation.json').read_text())
    presentation=json.loads((root/'presentation_validation.json').read_text())
    assert presentation['validator_sha256']==digest('scripts/validate_presentation.py')
    assert presentation['earlier_deep_data_validation_sha256']==digest(root/'artifact_validation.json')
    for figure in presentation['figures']:
        for path,expected in figure['hashes'].items():assert digest(path)==expected,path
    visual=json.loads((root/'latest_visual_review.json').read_text())
    for path,expected in provenance['source_hashes'].items():
        assert digest(path)==expected, f'Source changed after provenance capture: {path}'
    snapshot=provenance['own_source_snapshot']
    assert snapshot and snapshot['committed_blob_hashes_verified']
    assert digest(snapshot['manifest'])==snapshot['manifest_sha256']
    assert json.loads(Path(snapshot['manifest']).read_text())['source_hashes']==provenance['source_hashes']
    assert subprocess.check_output(['git','-C',snapshot['repository'],'rev-parse','HEAD'],text=True).strip()==snapshot['commit']
    assert subprocess.check_output(['git','-C',snapshot['repository'],'status','--porcelain'],text=True).strip()==''
    expected_reports={r['name']:r for r in presentation['reports']}
    pages=0
    for report in visual['reports']:
        path=Path(report['report'])
        assert digest(path)==report['sha256']
        key=path.stem
        # Artifact report names may include the .pdf suffix.
        evidence=expected_reports.get(key,expected_reports.get(path.name))
        assert evidence is not None and evidence['sha256']==report['sha256']
        assert sorted(report['reviewed_pages'])==list(range(1,report['pages']+1))
        assert report['visual_review_status']!='pending_explicit_inspection'
        for sheet,expected in report['contact_sheet_sha256'].items():assert digest(sheet)==expected
        pages+=report['pages']
    for fig in visual['figures']:
        assert fig.get('reviewed') or fig.get('actual_visual_inspection')
        assert digest(Path('results/figures')/(fig['name']+'.pdf'))==fig['pdf_sha256']
        if 'png_sha256' in fig:assert digest(Path('results/figures')/(fig['name']+'.png'))==fig['png_sha256']
    delivered_figures={p.stem for p in Path('results/figures').glob('*.png')}
    assert {f['name'] for f in visual['figures']}==delivered_figures, 'Every delivered figure requires actual visual evidence'
    assert delivered_figures=={f['name'] for f in presentation['figures']}
    assert artifacts['full_cohort_extension']['spatial_windows']==780
    assert artifacts['spatial_channel_extension']['additional_windows']==1560
    compiled=0
    for directory in ['baselines','evaluation','experiments','scripts','tests']:
        for path in Path(directory).rglob('*.py'):
            compile(path.read_text(),str(path),'exec');compiled+=1
    observations=json.loads(Path('results/observations/transfer_nsd_observations.json').read_text())
    assert len(observations['observations'])==4 and not observations['full_seven_baseline_reproduction']
    assert observations['generator_sha256']==digest('experiments/export_transfer_observations.py')
    for path,expected in observations['source_hashes'].items():assert digest(path)==expected
    synthesis=json.loads(Path('results/observations/synthesis_observation.json').read_text())
    for path,expected in synthesis['source_hashes'].items():assert digest(path)==expected
    audit=json.loads(Path('results/observations/completion_audit.json').read_text())
    assert len(audit['baselines'])==7 and not audit['full_seven_baseline_completion']
    for entry in audit['baselines']:assert digest(entry['status_path'])==entry['sha256']
    assert digest(audit['experiment_status_path'])==audit['experiment_status_sha256']
    reuse_path=Path('results/metrics/mca_adaptation_synthesis/source_reuse_audit.json')
    reuse=json.loads(reuse_path.read_text())
    assert reuse['generator_sha256']==digest('scripts/audit_synthesis_reuse.py')
    for path,expected in reuse['source_hashes'].items():assert digest(path)==expected
    assert reuse['nominal_two_label_limit_exceeded_samples']==151
    followup_path=root/'completion_followup_validation.json'
    followup=json.loads(followup_path.read_text())
    assert followup['status']=='verified_executed_followup_not_original_reproduction'
    assert followup['validator_sha256']==digest('scripts/validate_completion_followup.py')
    assert followup['unit_tests']>=104 and not followup['full_seven_baseline_completion']
    supervised_path=root/'supervised_extension_validation.json'
    supervised=json.loads(supervised_path.read_text())
    assert supervised['validator_sha256']==digest('scripts/validate_supervised_extension.py')
    assert supervised['unit_tests']==113 and not supervised['full_seven_baseline_completion']
    for entry in supervised['entries']:assert digest(entry['summary'])==entry['sha256']
    original_asr_path=root/'original_asr_followup_validation.json'
    original_asr=json.loads(original_asr_path.read_text())
    assert original_asr['validator_sha256']==digest('scripts/validate_original_asr_followup.py')
    assert original_asr['unit_tests']>=120 and not original_asr['full_seven_baseline_completion']
    for path,expected in original_asr['source_result_hashes'].items():assert digest(path)==expected,path
    extra_observations=json.loads(Path('results/observations/original_asr_spatial_observations.json').read_text())
    assert len(extra_observations['observations'])==2 and not extra_observations['full_seven_baseline_reproduction']
    assert extra_observations['generator_sha256']==digest('scripts/finalize_original_asr_followup.py')
    for path,expected in extra_observations['source_hashes'].items():assert digest(path)==expected,path
    raise_path=root/'raise_workflow_validation.json'
    raise_workflow=json.loads(raise_path.read_text())
    assert raise_workflow['validator_sha256']==digest('scripts/validate_raise_workflow.py')
    assert raise_workflow['unit_tests']>=137 and not raise_workflow['full_seven_baseline_completion']
    assert raise_workflow['full_agent_completed_questions']==0
    for path,expected in raise_workflow['source_result_hashes'].items():assert digest(path)==expected,path
    non_api_path=root/'non_api_followup_validation.json'
    non_api=json.loads(non_api_path.read_text())
    assert non_api['status']=='verified_non_API_implementation_followup_not_full_reproduction'
    assert non_api['validator_sha256']==digest('scripts/validate_non_api_followup.py')
    assert non_api['unit_tests']>=150 and not non_api['full_seven_baseline_completion']
    assert non_api['test_log_sha256']==digest(root/'non_api_followup_tests.log')
    for path,expected in non_api['evidence_hashes'].items():assert digest(path)==expected,path
    for receipt in non_api['receipts']:
        assert digest(receipt['path'])==receipt['sha256']
        execution=json.loads(Path(receipt['path']).read_text())
        assert execution['status']=='completed' and execution['returncode']==0
    assert json.loads(Path('baselines/raise/status.json').read_text())['execution_hold']['active']
    calibration_path=root/'existence_calibration_validation.json'
    calibration=json.loads(calibration_path.read_text())
    assert calibration['status']=='verified_development_fitted_count_confidence_not_full_reproduction'
    assert calibration['validator_sha256']==digest('scripts/validate_existence_calibration.py')
    assert calibration['unit_tests']>=154 and not calibration['full_seven_baseline_completion']
    assert calibration['test_log_sha256']==digest(root/'beyond_der_temperature_tests.log')
    for path,expected in calibration['evidence_hashes'].items():assert digest(path)==expected,path
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        status='verified_artifacts_not_full_seven_baseline_completion',
        source_files_checked=len(provenance['source_hashes']),upstream_git_repositories=len(provenance['repos']),
        own_source_git_commit=snapshot['commit'],own_source_git_repository=snapshot['repository'],
        compiled_python_files=compiled,artifact_validation_compiled_python_files=artifacts['compiled_python_files'],unit_tests=calibration['unit_tests'],earlier_deep_data_unit_tests=artifacts['unit_tests'],
        structured_component_observations=7,
        figure_bundles=len(presentation['figures']),visually_reviewed_report_pages=pages,
        full_cohort_extension=artifacts['full_cohort_extension'],spatial_channel_extension=artifacts['spatial_channel_extension'],
        phasecoder_transfer_extension=artifacts['phasecoder_transfer_extension'],nsd_full_extension=artifacts['nsd_full_extension'],
        adaptation_synthesis_extension=artifacts['synthesis_extension'],
        synthesis_training_integration=artifacts['synthesis_integration'],
        source_reuse_audit_sha256=digest(reuse_path),
        completion_followup=followup,completion_followup_validation_sha256=digest(followup_path),
        supervised_software_extension=supervised,supervised_software_extension_sha256=digest(supervised_path),
        original_ASR_and_NSD_spatial_extension=original_asr,original_ASR_validation_sha256=digest(original_asr_path),
        RAISE_workflow_extension=raise_workflow,RAISE_workflow_validation_sha256=digest(raise_path),
        non_API_followup=non_api,non_API_followup_validation_sha256=digest(non_api_path),
        development_fitted_existence_calibration=calibration,existence_calibration_validation_sha256=digest(calibration_path),
        reproducibility_sha256=digest(root/'reproducibility.json'),
        artifact_validation_sha256=digest(root/'artifact_validation.json'),
        latest_presentation_validation_sha256=digest(root/'presentation_validation.json'),
        visual_review_sha256=digest(root/'latest_visual_review.json'),
        remaining_scope='See README.md and results/observations/experiment_status.json; original trained seven-model and full A-E reproduction remain incomplete.')
    (root/'final_delivery_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
