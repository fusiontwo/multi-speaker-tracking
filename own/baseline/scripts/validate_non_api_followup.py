"""Verify new evidence without turning incomplete reproductions into successes."""
import json
from pathlib import Path
import re
import numpy as np
from evaluation.io import digest,read_jsonl
from evaluation.derived_cache_archive import uncompressed_sha


def main():
    receipts=[]
    for name in ['nsd_frontend_archive','libricss_reference_clock_v2','mca_mask_mvdr_contract_v3','non_api_followup_tests']:
        p=Path('results/logs')/(name+'_receipt.json');r=json.loads(p.read_text())
        assert r['status']=='completed' and r['returncode']==0,name
        receipts.append(dict(path=str(p),sha256=digest(p)))
    archive_path=Path('results/metrics/nsd_full_cohort/frontend_archive.json')
    archive=json.loads(archive_path.read_text());assert len(archive['files'])==120
    for r in archive['files']:
        assert digest(r['archive'])==r['archive_sha256']
        assert uncompressed_sha(r['archive'])==r['original_sha256']
        if Path(r['original']).exists():assert digest(r['original'])==r['original_sha256']
    previous=json.loads(Path('results/logs/nsd_full_validation.json').read_text())
    # All final outputs retained in the pre-existing validation ledger, not just
    # a sample of predictions. Archiving only touches two intermediate ARKs.
    for p,h in previous['artifact_hashes'].items():assert digest(p)==h,p
    root=Path('results/metrics/libricss_reference_clock_v2')
    summary=json.loads((root/'summary.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
    assert summary['protocol_sha256']==digest(root/'protocol.json')
    assert protocol['plan_sha256']==digest(root/'plan.json')
    assert protocol['config_sha256']==digest('configs/libricss_reference_clock.json')
    for p,h in protocol['source_hashes'].items():assert digest(p)==h,p
    assert summary['windows_sha256']==digest(root/'windows.jsonl')
    rows=read_jsonl(root/'windows.jsonl');assert len(rows)==summary['windows']==1103
    assert all(r['split']=='dev' for r in rows)
    accepted=0
    for recording in summary['recording_results']:
        if recording['status']!='measured':
            assert not recording['accepted'];continue
        assert digest(next(x['raw'] for x in json.loads((root/'plan.json').read_text()) if x['session']==recording['session']))==recording['raw_sha256']
        model=recording['model'];pairs=[]
        for speaker in recording['speakers']:
            local=[r for r in rows if r['session']==recording['session'] and r['speaker']==speaker['speaker'] and r['partition']=='validation']
            errors=[]
            for row in local:
                if row['status']!='measured':continue
                prediction=model['speaker_intercepts_samples'][row['speaker']]+(row['midpoint_seconds']-model['origin_seconds'])*.016*model['apparent_drift_ppm']
                np.testing.assert_allclose(prediction,row['affine_predicted_lag_samples'],rtol=0,atol=1e-10)
                errors.append(abs(row['lag_samples']-prediction))
            qualifies=bool(len(errors)>=2 and len(errors)==len(local) and np.median(errors)<=.5 and np.quantile(errors,.95)<=2.)
            assert qualifies==speaker['accepted_for_sample_alignment']
            pairs.append(qualifies)
        assert all(pairs)==recording['accepted'];accepted+=int(recording['accepted'])
    assert accepted==summary['accepted_recordings']==0
    assert not summary['SI_SDR_computed'] and not summary['SDR_computed']
    mcpath=Path('results/metrics/mca_mask_mvdr_contract_v3/summary.json')
    mc=json.loads(mcpath.read_text())
    for group in ['source_hashes','source_audio_hashes']:
        for p,h in mc[group].items():assert digest(p)==h,p
    assert digest(mcpath.parent/'software_fixture.pt')==mc['checkpoint_sha256']
    assert mc['full_MC_parameters']==61086340 and len(mc['updates'])==3
    assert not mc['joint_NSD_training'] and not mc['original_MCA_training'] and mc['dataset_performance_metrics'] is None
    assert all(r['noise_head_max_gradient']==0 for r in mc['updates'])
    for r in mc['beamforming']:
        assert digest(r['artifact'])==r['sha256'] and digest(r['source'])==r['source_sha256']
        assert not r['numerical_functions_modified']
        with np.load(r['artifact']) as values:assert np.isfinite(values['enhanced_stft']).all()
    log=Path('results/logs/non_api_followup_tests.log')
    tests=int(re.search(r'(\d+) passed',log.read_text().strip().splitlines()[-1])[1])
    assert tests>=150
    figure=root/'figure_summary.json';fig=json.loads(figure.read_text())
    assert fig['source_summary_sha256']==digest(root/'summary.json')
    assert fig['generator_sha256']==digest('experiments/reference_clock_figure.py')
    result=dict(status='verified_non_API_implementation_followup_not_full_reproduction',
        receipts=receipts,unit_tests=tests,test_log_sha256=digest(log),
        archived_files=120,recovered_bytes=archive['original_bytes']-archive['archive_bytes'],
        original_NSD_artifacts_unchanged=len(previous['artifact_hashes']),
        reference_clock_windows=1103,accepted_reference_recordings=0,
        real_MC_mask_updates=3,original_MCA_training=False,full_seven_baseline_completion=False,
        API_execution='User-deferred; no API requests made in this follow-up',
        evidence_hashes={str(p):digest(p) for p in [archive_path,root/'summary.json',figure,mcpath]},
        validator_sha256=digest(__file__))
    Path('results/logs/non_api_followup_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
