"""Independent checks on actual development inference and fixed test scoring."""
import json
from pathlib import Path
import re
import numpy as np
from scipy.special import expit
from evaluation.io import digest, read_jsonl


def main():
    root=Path('results/metrics/beyond_der_temperature')
    evidence={}
    for name in ['dev','fit','evaluate','tests']:
        path=Path('results/logs/beyond_der_temperature_'+name+'_receipt.json')
        receipt=json.loads(path.read_text())
        assert receipt['status']=='completed' and receipt['returncode']==0
        evidence[str(path)]=digest(path)
    protocol=json.loads((root/'protocol.json').read_text())
    for path,expected in protocol['source_hashes'].items():assert digest(path)==expected,path
    completion=json.loads((root/'completion.json').read_text())
    assert completion['predictions_sha256']==digest(root/'predictions.jsonl')
    assert completion['protocol_sha256']==digest(root/'protocol.json')
    dev=read_jsonl(root/'predictions.jsonl');assert len(dev)==183
    fitted=json.loads((root/'calibration.json').read_text())
    assert fitted['test_data_read'] is False and fitted['fit_split']=='dev'
    for path,expected in fitted['source_hashes'].items():assert digest(path)==expected,path
    manifest={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl')}
    for profile,fit in fitted['profiles'].items():
        selected=[r for r in dev if r['profile']==profile]
        assert len(selected)==len({r['session'] for r in selected})==61
        assert all(manifest[r['session']]['split']=='dev' and r['split']=='dev' for r in selected)
        for r in selected:
            assert r['reference_count']==len({str(u['speaker']) for u in manifest[r['session']]['utterances']})
            np.testing.assert_allclose(expit(r['logits']),r['probabilities'],rtol=1e-6,atol=1e-7)
        p=np.clip([r['probabilities'] for r in selected],fit['epsilon'],1-fit['epsilon'])
        z=np.log(p/(1-p));y=np.arange(9)[None]<np.array([r['reference_count'] for r in selected])[:,None]
        temperature=fit['temperature'];scaled=z/temperature
        derivative=np.mean((y-expit(scaled))*z)/temperature**2
        assert not fit['boundary_solution'] and abs(derivative)<1e-7
        np.testing.assert_allclose(np.mean(np.logaddexp(0,scaled)-y*scaled),fit['dev_NLL_after'],atol=1e-12)
    summary=json.loads((root/'evaluation/summary.json').read_text())
    assert not summary['original_paper_reproduction'] and not summary['false_recovery_calibration_completed']
    assert summary['generator_sha256']==digest('experiments/beyond_der_temperature.py')
    for path,expected in summary['source_hashes'].items():assert digest(path)==expected,path
    test=read_jsonl(root/'evaluation/per_recording.jsonl');assert len(test)==549
    devgroups={r['leakage_group'] for r in dev}
    assert not devgroups&{r['leakage_group'] for r in test}
    for s in summary['summary']:
        rows=[r for r in test if r['dataset']==s['dataset'] and r['profile']==s['profile']]
        assert len(rows)==s['recordings']
        before=np.array([r['raw_probabilities'] for r in rows]);after=np.array([r['calibrated_probabilities'] for r in rows])
        truth=np.arange(9)[None]<np.array([r['reference_count'] for r in rows])[:,None]
        np.testing.assert_allclose(np.mean((before-truth)**2),s['before']['Brier'],atol=1e-12)
        np.testing.assert_allclose(np.mean((after-truth)**2),s['after']['Brier'],atol=1e-12)
        assert np.array_equal(before>.5,after>.5)
        assert s['first_stop_counts_changed']==0
        assert all(r['utterance_recovery_confidence'] is None for r in rows)
    figure=json.loads((root/'evaluation/figure.json').read_text())
    assert figure['generator_sha256']==digest('experiments/beyond_der_temperature_figure.py')
    assert figure['source_summary_sha256']==digest(root/'evaluation/summary.json')
    for path,expected in figure['artifacts'].items():assert digest(path)==expected,path
    log=Path('results/logs/beyond_der_temperature_tests.log')
    tests=int(re.search(r'(\d+) passed',log.read_text().strip().splitlines()[-1])[1]);assert tests>=154
    for name in ['protocol.json','completion.json','predictions.jsonl','calibration.json','evaluation/summary.json',
                 'evaluation/per_recording.jsonl','evaluation/reliability.jsonl','evaluation/figure.json']:
        p=root/name;evidence[str(p)]=digest(p)
    for path in ['docs/sources/remaining_training_followup/audit.json']:
        evidence[path]=digest(path)
        for p,h in json.loads(Path(path).read_text())['files'].items():assert digest(p)==h,p
    result=dict(status='verified_development_fitted_count_confidence_not_full_reproduction',
        development_recordings=61,actual_development_model_predictions=183,test_model_recordings=549,
        test_unique_recordings=183,test_query_events=549*9,changed_first_stop_counts=0,
        full_seven_baseline_completion=False,unit_tests=tests,test_log_sha256=digest(log),
        API_execution='Paid API remains user-deferred; no OpenAI API requests',
        evidence_hashes=evidence,validator_sha256=digest(__file__))
    Path('results/logs/existence_calibration_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
