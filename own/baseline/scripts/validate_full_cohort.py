"""Recompute consistency of the newly executed full-cohort studies."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from baselines.mca_dcf_ds.spatial_streaming import replay_windows


def validate():
    root=Path('results/metrics/estimated_spatial_full')
    protocol=json.loads((root/'protocol.json').read_text())
    completion=json.loads((root/'completion.json').read_text())
    assert completion['recordings']==60 and completion['unmeasured_failure_cost']
    assert completion['protocol_sha256']==digest(root/'protocol.json')
    for p,h in protocol['source_hashes'].items():assert digest(p)==h
    assert protocol['plan_sha256']==digest(root/'plan.json')
    recovery=json.loads((root/'process_recovery/audit.json').read_text())
    assert recovery['source_sha256']==digest('experiments/spatial_full_resume.py')
    assert recovery['failure_log_sha256']==digest(recovery['failure_log'])
    assert all(c['returncode']==0 for c in recovery['commands'])
    assert completion['recovery_audit_sha256']==digest(root/'process_recovery/audit.json')
    total_windows=extensions=0
    for entry in json.loads((root/'plan.json').read_text()):
        folder=root/entry['split']/f'{entry["index"]:03d}'
        run=json.loads((folder/'run.json').read_text())
        assert run['entry']==entry and run['protocol_sha256']==digest(root/'protocol.json')
        for p,h in run['artifact_hashes'].items():assert digest(folder/p)==h
        assert run['decision_replay_bitwise_equal'] and run['peak_gpu_memory_bytes'] is None
        assert run['entry']['estimated_count']==len(run['speakers'])
        flags=[]
        for window in run['windows']:
            path=folder/window['statistics_path'];assert digest(path)==window['statistics_sha256']
            with np.load(path) as data:
                assert data['vad_decisions'].dtype==bool
                assert np.isfinite(data['frequency_mean']).all()
                assert window['raw_mask_dtype']=='float64'
                np.testing.assert_allclose(data['frequency_mean'].sum(axis=0),1.,atol=1e-5)
                flags.append(data['vad_decisions'])
        with np.load(folder/'activity.npz') as data:np.testing.assert_array_equal(replay_windows(flags),data['activity'])
        total_windows+=len(flags);extensions+=entry['state_capacity_extension']
    assert total_windows==completion['windows']==780 and extensions==11
    summary=json.loads((root/'summary.json').read_text())
    assert summary['analysis_sha256']==digest('experiments/spatial_full_analysis.py')
    assert summary['activity_ledger_sha256']==digest('evaluation/activity_change.py')
    for p,h in summary['source_hashes'].items():assert digest(p)==h
    rows=read_jsonl('results/failure_analysis/estimated_spatial_full_utterances.jsonl')
    assert len(rows)==5023
    for r in rows:
        a=r['initial_mapped_activity_recall'];b=r['mapped_activity_recall']
        assert r['recovery_success']==(a<.05 and b>=.5)
        assert r['damaged_previous_activity']==(a>=.5 and b<.5)
        assert r['false_recovery'] is None and r['asr_error'] is None
    ledger=read_jsonl('results/failure_analysis/estimated_spatial_full_speakers.jsonl')
    assert len(ledger)==480
    for r in ledger:
        assert abs(r['after_correct_seconds']-r['before_correct_seconds']-r['gained_correct_seconds']+r['lost_correct_seconds'])<1e-7
    sessions=pd.read_csv('results/tables/estimated_spatial_full_sessions.csv')
    for r in sessions.to_dict('records'):
        for stage in ['before','after']:
            parts=['correct_identity_seconds','predicted_during_reference_silence_seconds',
                'wrong_mapped_identity_during_reference_speech_seconds','unassigned_identity_during_reference_speech_seconds']
            assert abs(r[stage+'_predicted_speaker_seconds']-sum(r[stage+'_'+p] for p in parts))<1e-7
    count=Path('results/metrics/sc_count_oracle')
    cp=json.loads((count/'protocol.json').read_text())
    assert cp['plan_sha256']==digest(count/'plan.json')
    for p,h in cp['source_hashes'].items():assert digest(p)==h
    controls=0;neighbor_checks=0
    for entry in json.loads((count/'plan.json').read_text()):
        source=Path(entry['source']);folder=count/entry['split']/f'{entry["index"]:03d}'
        run=json.loads((folder/'run.json').read_text())
        for p,h in entry['source_hashes'].items():assert digest(source/p)==h
        for p,h in run['artifact_hashes'].items():assert digest(folder/p)==h
        pattern=r'Best number of neighbors is (\d+)'
        before_neighbors=re.findall(pattern,(source/'10_python.log').read_text())
        after_neighbors=re.findall(pattern,(folder/'command_0.log').read_text())
        assert before_neighbors==after_neighbors and len(before_neighbors)==1
        neighbor_checks+=1
        if run['unchanged_count_control']:
            controls+=1
            for p in ['labels','prediction.rttm']:assert (source/p).read_bytes()==(folder/p).read_bytes()
    assert controls==40
    cs=json.loads((count/'summary.json').read_text())
    assert cs['analysis_sha256']==digest('experiments/sc_count_oracle_analysis.py')
    assert cs['speaker_instances']==480 and cs['utterance_records']==5023
    for base in [root,count]:
        nist=json.loads((base/'nist_parity/summary.json').read_text())
        assert nist['recordings']==60 and nist['all_within_native_print_precision']
        assert all(max(c['absolute_errors_seconds'].values())<=nist['tolerance_seconds'] for c in nist['checks'])
    memory=json.loads((root/'memory_profile/summary.json').read_text())
    assert memory['counter_test']['expected_bytes']==memory['counter_test']['observed_peak_bytes']
    for profile in memory['profiles']:
        assert len(profile['trials'])==3
        assert all(t['original_batch_raw_bytes_equal'] and t['peak_cupy_pool_allocated_bytes']>0 for t in profile['trials'])
    budgetroot=Path('results/metrics/estimated_spatial_budget')
    bp=json.loads((budgetroot/'protocol.json').read_text());bc=json.loads((budgetroot/'completion.json').read_text())
    assert bp['source_sha256']==digest('experiments/spatial_budget_features.py')
    assert bc['features_sha256']==digest(budgetroot/'features.jsonl')
    bsummary=json.loads((budgetroot/'summary.json').read_text())
    assert bsummary['analysis_sha256']==digest('experiments/spatial_session_budget.py')
    policy=read_jsonl('results/recovery_oracle/spatial_session_budget.jsonl')
    random=read_jsonl('results/recovery_oracle/spatial_session_random.jsonl')
    assert len(policy)==44 and len(random)==550
    bysession=sessions.set_index('session')
    for r in policy+random:
        assert len(set(r['selected_sessions']))==len(r['selected_sessions'])==r['selected_recordings']
        chosen=bysession.loc[r['selected_sessions']]
        assert r['recovered_activity']==int(chosen.recovered_activity.sum())
        assert r['damage_utterances']==int(chosen.damaged_previous_activity.sum())
        assert abs(r['action_seconds']-chosen.additional_wall_seconds.sum())<1e-6
        assert r['charged_additional_seconds']<=r['budget_seconds']+1e-6
        if r['policy'].endswith('without_coverage_damage'):assert r['damage_utterances']==0
    result=dict(recordings=60,spatial_windows=total_windows,bitwise_replayed_activity_recordings=60,
        spatial_summary_sha256=digest(root/'summary.json'),count_summary_sha256=digest(count/'summary.json'),
        fixed_identity_utterances=5023,speaker_time_ledgers=480,nine_state_extension_recordings=extensions,
        count_oracle_recordings=60,byte_identical_count_controls=controls,unchanged_neighbor_selection_checks=neighbor_checks,independent_NIST_checks=120,
        memory_profiles=2,memory_trials=6,budget_policy_rows=44,random_policy_rows=550,
        full_seven_paper_reproduction=False)
    Path('results/logs/full_cohort_validation.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':print(json.dumps(validate(),indent=2))
