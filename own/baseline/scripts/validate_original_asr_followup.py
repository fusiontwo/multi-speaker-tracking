"""Verify new execution, source pins and historical contract continuity."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import numpy as np

from evaluation.io import digest, read_jsonl


def receipt(name):
    path=Path('results/logs')/(name+'_receipt.json')
    result=json.loads(path.read_text())
    assert result['status']=='completed' and result['returncode']==0,name
    return dict(path=str(path),sha256=digest(path),seconds=result['elapsed_seconds'])


def main():
    jobs=[receipt(name) for name in ['libricss_original_asr_acquisition','libricss_original_asr_smoke',
        'libricss_original_asr_dev','libricss_original_asr_test','libricss_asr_dev_scorer_parity',
        'libricss_asr_test_scorer_parity','spatialnet_original_asr_contract','channel_quality_replay',
        'nsd_initialized_spatial_dev','nsd_initialized_spatial_test_finalization',
        'nsd_initialized_analysis','nsd_initialized_analysis_publication',
        'nsd_initialized_budget','nsd_initialized_budget_publication','nsd_initialized_scorer_parity',
        'libricss_original_asr_analysis','libricss_original_asr_analysis_source_audit',
        'libricss_original_asr_analysis_publication','original_asr_extension_tests_v4',
        'nsd_channel_fusion_frontends','nsd_channel_fusion_inference','nsd_fusion_lossless_archiving']]
    current={}
    interrupted_path=Path('results/logs/nsd_initialized_spatial_wrapper_interruption.json')
    interrupted=json.loads(interrupted_path.read_text())
    assert interrupted['observed_tool_session_exit_code']==143
    assert digest(interrupted['original_receipt'])==interrupted['original_receipt_sha256']
    assert digest(interrupted['initial_completion'])==interrupted['initial_completion_sha256']
    for path,sha in interrupted['output_hashes_before_resume'].items():assert digest(path)==sha,path
    current[str(interrupted_path)]=digest(interrupted_path)
    reuse_path=Path('results/metrics/libricss_source_reuse.json')
    reuse=json.loads(reuse_path.read_text())
    assert reuse['manifest_sha256']==digest('results/manifests/sessions.jsonl')
    assert reuse['source_sha256']==digest('experiments/libricss_source_reuse.py')
    assert reuse['overlap']['source_utterance_id']['common_unique']==430
    assert reuse['overlap']['speaker']['common_unique']==31
    current[str(reuse_path)]=digest(reuse_path)
    asr_analysis=json.loads(Path('results/metrics/libricss_original_asr_test/analysis.json').read_text())
    assert asr_analysis['analysis_sha256']==digest('experiments/libricss_original_asr_analysis.py')
    assert asr_analysis['source_reuse_audit_sha256']==digest(reuse_path)
    for name,n in [('libricss_original_asr_dev',544),('libricss_original_asr_test',4479)]:
        root=Path('results/metrics')/name
        result=json.loads((root/'summary.json').read_text())
        assert result['utterances']==n
        asr=result['asr_provenance']
        assert asr['parameters']==20944520 and asr['batch_size']==20
        for key in ['source_hashes','assets','binaries']:
            for path,sha in asr[key].items():assert digest(path)==sha,path
        assert digest('evaluation/libricss_original_asr.py')==asr['worker_sha256']
        parity=json.loads((root/'scorer_parity/summary.json').read_text())
        assert parity['utterances']==n and parity['original_predictions_unchanged']
        current[str(root/'summary.json')]=digest(root/'summary.json')
    dev=json.loads(Path('results/metrics/libricss_original_asr_dev/summary.json').read_text())
    protocol=json.loads(Path('results/metrics/libricss_original_asr_test/protocol.json').read_text())
    assert all(protocol['selection'][k]==dev['corrected_dev_min'][k] for k in protocol['selection'])
    callback_path=Path('results/metrics/spatialnet_original_asr_contract.json')
    callback=json.loads(callback_path.read_text())
    assert callback['status']=='diagnostic_contract_only' and not callback['complete_session0']
    from evaluation.validation_contract import require_session0_asr
    try:require_session0_asr(callback)
    except ValueError:pass
    else:raise AssertionError('Diagnostic leaked into validation')
    for path,sha in callback['source_hashes'].items():assert digest(path)==sha,path
    # Original optimization evidence is retained at its actual committed source.
    # The only trainer delta adds rejection of incomplete/fixture ASR callbacks.
    snapshot=json.loads(Path('results/logs/before_original_asr_followup/own_source_snapshot.json').read_text())
    old=Path(snapshot['repository'])/'baselines/spatialnet/training.py'
    live=Path('baselines/spatialnet/training.py').read_text()
    addition='    from evaluation.validation_contract import require_session0_asr\n    require_session0_asr(result)\n'
    assert live.count(addition)==1 and live.replace(addition,'')==old.read_text()
    for name in ['spatialnet_supervised_contract_small_v3','spatialnet_supervised_contract_large']:
        prior=json.loads((Path('results/metrics')/name/'summary.json').read_text())
        for path,sha in prior['source_hashes'].items():
            assert digest(old if Path(path).name=='training.py' else path)==sha,path
    root=Path('results/metrics/nsd_initialized_spatial')
    frozen=json.loads((root/'protocol.json').read_text())
    for path,sha in frozen['source_hashes'].items():assert digest(path)==sha,path
    plan=json.loads((root/'plan.json').read_text())
    for entry in plan:
        out=root/entry['split']/f"{entry['index']:03d}"
        run=json.loads((out/'run.json').read_text())
        for path,sha in run['artifact_hashes'].items():assert digest(path)==sha,path
        for row in run['windows']:
            assert digest(row['statistics'])==row['sha256']
        with np.load(out/'activity.npz') as data:
            probability=data['spatial_probability'];edges=data['boundaries_samples']
            assert probability.shape[1]+1==len(edges) and np.all(np.diff(edges)>0)
            assert np.isfinite(probability).all() and probability.min()>=0 and probability.max()<=1+1e-12
            assert np.array_equal(data['spatial_activity'],probability>.2)
            assert np.array_equal(data['clean_activity'],data['spatial_activity'] & ~data['nsd_overlap'][None] & data['nsd_supported'][None])
    summary=json.loads((root/'summary.json').read_text())
    assert summary['analysis_sha256']==digest('experiments/nsd_initialized_analysis.py')
    budget=json.loads((root/'budget_summary.json').read_text())
    assert budget['analysis_sha256']==digest('experiments/nsd_initialized_budget.py')
    for path,sha in budget['source_hashes'].items():assert digest(path)==sha,path
    assert summary['recordings']==60 and summary['utterance_records']==5023 and not summary['full_MCA_reproduction']
    parity=json.loads((root/'nist_parity/summary.json').read_text());assert parity['recordings']==60
    fusion_root=Path('results/metrics/nsd_channel_fusion_diagnostic')
    fusion=json.loads((fusion_root/'fusion/summary.json').read_text())
    assert fusion['channels']==list(range(7)) and not fusion['original_paper_reproduction']
    assert digest('baselines/mca_dcf_ds/channel_fusion.py')==fusion['source_sha256']
    for path,sha in fusion['input_hashes'].items():assert digest(path)==sha,path
    arrays=[]
    for row in json.loads((fusion_root/'plan.json').read_text())['channels']:
        arrays.append(np.load(Path(row['nsd'])/'stitched.npz')['activity'])
    actual=np.load(fusion_root/'fusion/fused.npz')['activity']
    assert np.array_equal(actual,np.stack(arrays).mean(0,dtype=np.float64))
    assert digest(fusion_root/'fusion/fused.npz')==fusion['fused_sha256']
    current[str(fusion_root/'fusion/summary.json')]=digest(fusion_root/'fusion/summary.json')
    log=Path('results/logs/original_asr_extension_tests_v4.log')
    tests=int(re.search(r'(\d+) passed',log.read_text().strip().splitlines()[-1])[1])
    assert tests>=122
    for path in [root/'summary.json',root/'budget_summary.json',root/'nist_parity/summary.json',
            Path('results/metrics/libricss_original_asr_test/analysis.json'),callback_path]:current[str(path)]=digest(path)
    result=dict(status='verified_original_ASR_and_qualified_spatial_followup',created_utc=datetime.now(timezone.utc).isoformat(),
        receipts=jobs,source_result_hashes=current,unit_tests=tests,unit_test_log_sha256=digest(log),
        ASR_dev_test_utterances=5023,additional_NIST_recordings=60,additional_fixed_ID_utterances=5023,
        historical_training_source_commit=snapshot['commit'],
        trainer_delta='Only strict actual-session0 ASR result gate; original optimization contract checked against historical committed source',
        full_seven_baseline_completion=False,validator_sha256=digest(__file__))
    Path('results/logs/original_asr_followup_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','unit_tests','ASR_dev_test_utterances','additional_NIST_recordings']}))


if __name__=='__main__':main()
