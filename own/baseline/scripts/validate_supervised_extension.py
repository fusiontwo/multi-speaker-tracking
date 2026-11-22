"""Verify actual new software contracts; never certify original paper training."""
import json
from pathlib import Path
from datetime import datetime, timezone

from evaluation.io import digest


def main():
    entries = []
    paths = [('spatialnet_supervised_contract_small_v3', 'spatialnet_supervised_small_v3', 1772660),
             ('spatialnet_supervised_contract_large', 'spatialnet_supervised_large', 8411428),
             ('patse_supervised_contract_v3', 'patse_supervised_contract_v3', 27660971)]
    for directory, job, parameters in paths:
        root = Path('results/metrics')/directory
        path = root/'summary.json'; result = json.loads(path.read_text())
        receipt = Path('results/logs')/(job+'_receipt.json')
        done = json.loads(receipt.read_text())
        assert done['status'] == 'completed' and done['returncode'] == 0
        assert not result['original_paper_reproduction'] and result['dataset_metrics'] is None
        assert result['parameters'] == parameters
        for key in ['source_hashes', 'source_audio_hashes', 'output_hashes']:
            for name, expected in result.get(key, {}).items():
                assert digest(name) == expected, name
        if directory.startswith('spatialnet'):
            assert result['optimizer_resume_next_update_bitwise_equal']
            assert result['checkpoint_roundtrip_bitwise_equal']
            assert result['full_input_samples'] == 160000 and result['true_empty_source_in_batch']
            assert digest(root/'contract.pt') == result['checkpoint_sha256']
            assert digest(root/'resume_probe_start.pt') == result['resume_probe_start_sha256']
            category = 'real_aligned_audio_software_contract_not_held_out_training'
        else:
            assert result['real_recordings_used'] is False
            assert result['all_connected_parameter_gradients_checked']
            assert len(result['upstream_disconnected_parameters']) == 18
            assert result['resume_max_parameter_absolute_difference'] <= 1e-6
            assert digest(root/'contract_resume.pt') == result['checkpoint_sha256']
            assert digest(root/'software_fixture.npz') == result['fixture_sha256']
            category = 'analytic_non_speech_software_contract_not_research_data'
        entries.append(dict(summary=str(path), sha256=digest(path), receipt_sha256=digest(receipt),
            parameters=parameters, evidence_category=category,
            peak_gpu_allocated_bytes=result['peak_gpu_allocated_bytes']))
    receipt = Path('results/logs/supervised_extension_unit_tests_v3_receipt.json')
    done = json.loads(receipt.read_text()); assert done['status']=='completed' and done['returncode']==0
    log = Path('results/logs/supervised_extension_unit_tests_v3.log')
    last = log.read_text().strip().splitlines()[-1]
    assert last.startswith('113 passed'), last
    results = dict(status='verified_supervised_software_extensions_not_full_paper_reproduction',
        created_utc=datetime.now(timezone.utc).isoformat(), entries=entries, unit_tests=113,
        unit_test_receipt_sha256=digest(receipt), unit_test_log_sha256=digest(log),
        validator_sha256=digest(__file__), full_seven_baseline_completion=False,
        missing='Original supervised corpora, complete optimization, original ASR validation and held-out experiments remain separate incomplete requirements')
    Path('results/logs/supervised_extension_validation.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__': main()
