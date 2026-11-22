"""Check actual follow-up evidence; never turn a pending run into completion."""
import json
from pathlib import Path
import re

import soundfile as sf

from evaluation.io import digest


def read(path):
    return json.loads(Path(path).read_text())


def hashes(mapping):
    for path,expected in mapping.items():
        assert digest(path)==expected, path


def receipt(name):
    d=read('results/logs/'+name+'_receipt.json')
    assert d['status']=='completed' and d['returncode']==0,name


def main():
    a=read('results/logs/adaptation_features_validation.json')
    assert a['validator_sha256']==digest('scripts/validate_adaptation_features.py')
    assert (a['recordings'],a['mixtures'],a['native_frames'],a['training_windows'])==(60,25026,86455081,203704)
    assert a['independent_full_frontend_bitwise_parity_examples']==2100
    assert not a['full_original_MCA_reproduction'] and not a['full_five_epoch_training_executed']
    for row in a['records']:
        path=Path('results/metrics/mca_session_enrolled_features')/row['split']/row['index']
        assert digest(path/'summary.json')==row['summary_sha256']
        assert digest(path/'protocol.json')==row['protocol_sha256']
    p=read('results/logs/patse_connected_network_validation.json')
    hashes(p['source_sha256']);assert p['parameters']==27660971
    assert p['input_shape']==[1,4,64000] and p['output_shape']==[1,64000]
    assert p['max_counterfactual_output_difference']>0
    assert p['dataset_metrics'] is None and not p['original_PATSE_reproduction_complete']
    parity=read('results/logs/patse_checkpointing_parity.json')
    assert parity['source_sha256']==digest('baselines/patse/model.py')
    assert parity['parameter_gradient_tensors']==351
    receipt('patse_connected_network_validation_v5')
    receipt('patse_session_validation')
    session=read('results/metrics/patse_session_validation/summary.json')
    hashes(session['source_hashes'])
    assert session['input_samples']==87190 and session['dataset_metrics'] is None
    assert not session['trained_PATSE'] and not session['plan']['permutation_alignment']
    assert digest('results/metrics/patse_session_validation/output.wav')==session['output_sha256']
    g=Path('results/metrics/raise_imagination_validation')
    generated=read(g/'summary.json');protocol=read(g/'protocol.json')
    assert generated['protocol_sha256']==digest(g/'protocol.json')
    assert generated['output_sha256']==digest(g/'generated.wav')
    info=sf.info(g/'generated.wav')
    assert (info.frames,info.channels,info.samplerate,info.subtype)==(220500,2,44100,'FLOAT')
    assert protocol['source_sha256']==digest('baselines/raise/backends.py')
    assert (protocol['steps'],protocol['guidance'],protocol['duration'])==(50,7.,5.)
    assert not generated['full_RAISE_complete'] and generated['dataset_accuracy'] is None
    receipt('raise_imagination_validation');receipt('raise_imagination_branch')
    branch=read('results/metrics/raise_imagination_branch/summary.json')
    assert branch['effective_branch']=='DIRECT' and branch['generated_references']==0
    assert branch['fallback_reason'].startswith('JSONDecodeError:')
    result=dict(status='verified_executed_followup_not_original_reproduction',
        native_adaptation_mixtures=25026,native_training_windows=203704,
        PATSE_connected_parameters=p['parameters'],PATSE_gradient_parity_tensors=351,
        PATSE_real_session_samples=session['input_samples'],
        stable_audio_output_samples=info.frames,actual_IMAGINE_effective_branch=branch['effective_branch'],
        full_seven_baseline_completion=False)
    extraction=Path('results/metrics/raise_extraction_validation')
    if (extraction/'summary.json').exists():
        receipt('raise_extraction_validation')
        s=read(extraction/'summary.json');protocol=read(extraction/'protocol.json')
        hashes(protocol['source_hashes']);assert s['protocol_sha256']==digest(extraction/'protocol.json')
        hashes({str(extraction/k):v for k,v in s['output_hashes'].items()})
        assert not s['full_RAISE'] and not s['router_evaluated'] and s['dataset_accuracy'] is None
        result['actual_EXTRACT_effective_branch']=s['effective_branch']
        case=read('results/failure_analysis/raise_extraction_case/analysis.json')
        hashes(case['source_hashes'])
        assert not case['full_RAISE'] and case['dataset_accuracy'] is None
        assert case['extraction_gate_passed'] and not case['strict_direct_correct'] and not case['strict_extract_correct']
        receipt('raise_extraction_case_vector_colorbar')
    for tag in ['pair','triple']:
        path=Path('results/metrics/beyond_der_local')/('analysis_'+tag)/'summary.json'
        if path.exists():
            receipt('beyond_der_local_'+tag+'_analysis')
            s=read(path);hashes(s['source_hashes'])
            assert s['analysis_sha256']==digest('experiments/beyond_der_local_analysis.py')
            assert not s['original_paper_reproduction']
            for row in s['summary']:
                assert row['sessions']=={'notsofar':129,'libricss':54}[row['dataset']]
            result['beyond_der_'+tag]=dict(profiles=s['profiles'],summary_sha256=digest(path))
            if tag=='pair':
                receipt('beyond_der_local_pair_figure_refinement')
                previous=read('results/logs/beyond_der_pair_before_figure_refinement/summary.json')
                # Presentation changes must not alter a single measured result.
                assert {k:v for k,v in previous.items() if k!='analysis_sha256'}=={k:v for k,v in s.items() if k!='analysis_sha256'}
            observation=Path('results/observations')/('beyond_der_local_'+tag+'.json')
            if observation.exists():
                o=read(observation);hashes(o['source_hashes'])
                assert o['generator_sha256']==digest('experiments/beyond_der_observations.py')
                assert not o['original_paper_reproduction']
            conditions=Path('results/failure_analysis')/('beyond_der_local_'+tag)/'summary.json'
            if conditions.exists():
                c=read(conditions);hashes(c['source_hashes'])
                assert c['generator_sha256']==digest('experiments/beyond_der_failure_conditions.py')
                assert not c['original_paper_reproduction']
                receipt('beyond_der_local_'+tag+'_conditions')
                result['beyond_der_'+tag]['additional_condition_rows']=c['rows']
            calibration=Path('results/metrics/beyond_der_local')/('calibration_'+tag)/'summary.json'
            if calibration.exists():
                c=read(calibration);hashes(c['source_hashes'])
                assert c['generator_sha256']==digest('experiments/beyond_der_calibration.py')
                assert not c['thresholds_changed'] and not c['original_paper_reproduction']
                assert all(r['query_events']==9*r['recordings'] for r in c['summary'])
                receipt('beyond_der_local_'+tag+'_calibration')
    for profile in ['baseline','hybrid_alpha1','hybrid_alpha2']:
        path=Path('results/metrics/beyond_der_local')/profile/'official_scorer_parity/summary.json'
        if path.exists():
            s=read(path);hashes(s['source_hashes']);hashes(s['scorer_hashes'])
            assert s['sessions']==183 and not s['original_paper_reproduction']
            assert s['validator_sha256']==digest('scripts/validate_beyond_der_metrics.py')
            receipt('beyond_der_'+profile+'_scorer_parity')
            result[profile+'_independent_scorer_sessions']=183
    for tag in ['pair','triple']:
        name='beyond_der_local_learning_'+tag
        path=Path('results/logs')/(name+'.json')
        if path.exists():
            learning=read(path);hashes(learning['source_hashes'])
            assert learning['generator_sha256']==digest('experiments/beyond_der_learning_curves.py')
            assert learning['status']=='completed_measured_development_trajectories' and not learning['test_data_read']
            receipt('beyond_der_learning_'+tag+'_legend_refinement')
            original=Path('results/logs/beyond_der_learning_before_legend_refinement')/(name+'.csv')
            assert digest(original)==digest(Path('results/tables')/(name+'.csv'))
    receipt('unit_tests_completion_followup_v2')
    log=Path('results/logs/unit_tests_completion_followup_v2.log').read_text()
    match=re.search(r'(\d+) passed',log)
    assert match and int(match[1])>=104 and not re.search(r'\d+ failed',log)
    result['unit_tests']=int(match[1])
    result['validator_sha256']=digest(__file__)
    Path('results/logs/completion_followup_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
