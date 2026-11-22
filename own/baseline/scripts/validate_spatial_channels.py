"""Validate completed physical-channel ablations and measured-cost oracles."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from baselines.mca_dcf_ds.spatial_streaming import replay_windows


def validate():
    root=Path('results/metrics/estimated_spatial_channels')
    completion=json.loads((root/'completion.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
    assert completion['recordings']==120 and completion['windows']==1560
    assert completion['protocol_sha256']==digest(root/'protocol.json') and completion['commands_sha256']==digest(root/'commands.json')
    for p,h in protocol['source_hashes'].items():assert digest(p)==h
    commands=json.loads((root/'commands.json').read_text());assert len(commands)==120 and all(c['returncode']==0 for c in commands)
    windows=0
    for profile,subset in protocol['subsets'].items():
        nist=json.loads((root/profile/'nist_parity/summary.json').read_text());assert nist['recordings']==60 and nist['all_within_native_print_precision']
        for e in json.loads((root/'plan.json').read_text()):
            folder=root/profile/e['split']/f'{e["index"]:03d}';run=json.loads((folder/'run.json').read_text())
            assert run['physical_channels']==subset and run['entry']==e
            assert run['protocol_sha256']==digest(root/'protocol.json') and run['decision_replay_bitwise_equal']
            for p,h in run['artifact_hashes'].items():assert digest(folder/p)==h
            flags=[]
            for w in run['windows']:
                assert w['physical_channels']==subset and w['raw_mask_dtype']=='float64'
                p=folder/w['statistics_path'];assert digest(p)==w['statistics_sha256']
                with np.load(p) as x:
                    assert np.isfinite(x['frequency_mean']).all();np.testing.assert_allclose(x['frequency_mean'].sum(0),1,atol=1e-5)
                    flags.append(x['vad_decisions'])
            with np.load(folder/'activity.npz') as x:np.testing.assert_array_equal(replay_windows(flags),x['activity'])
            windows+=len(flags)
    assert windows==1560
    summary=json.loads((root/'summary.json').read_text());assert summary['analysis_sha256']==digest('experiments/spatial_channel_analysis.py')
    for p,h in summary['source_hashes'].items():assert digest(p)==h
    utterances=read_jsonl('results/failure_analysis/spatial_channel_utterances.jsonl');assert len(utterances)==15069
    assert len({(r['session'],r['utterance_id']) for r in utterances})==5023
    for r in utterances:
        assert r['recovery_success']==(r['initial_mapped_activity_recall']<.05 and r['mapped_activity_recall']>=.5)
        assert r['damaged_previous_activity']==(r['initial_mapped_activity_recall']>=.5 and r['mapped_activity_recall']<.5)
        assert r['false_recovery'] is None and r['asr_error'] is None
    matrix=pd.read_csv('results/recovery_oracle/spatial_channel_success_matrix.csv',index_col=0).to_numpy(bool)
    assert matrix.shape==(301,3)
    comp=summary['complementarity'];assert comp['union_recovered']==int(matrix.any(1).sum())
    assert comp['best_fixed_recovered']==int(matrix.sum(0).max())
    assert comp['oracle_gap']==comp['union_recovered']-comp['best_fixed_recovered']
    uncertainty=json.loads((root/'paired_uncertainty.json').read_text())
    assert uncertainty['analysis_sha256']==digest('experiments/spatial_channel_uncertainty.py')
    assert uncertainty['source_sha256']==digest('results/failure_analysis/spatial_channel_utterances.jsonl')
    assert uncertainty['action_table_sha256']==digest('results/tables/spatial_channel_actions.csv')
    assert len(uncertainty['parents'])==9 and uncertainty['initial_misses']==301
    assert uncertainty['paired_DER_difference_vs7']['value'][2]==0
    assert abs(uncertainty['recovery']['value'][3]-comp['union_recovered']/301)<1e-12
    assert abs(uncertainty['recovery']['value'][4]-comp['oracle_gap']/301)<1e-12
    posterior=json.loads((root/'posterior_audit.json').read_text())
    assert posterior['analysis_sha256']==digest('experiments/spatial_channel_posterior_audit.py')
    assert posterior['table_sha256']==digest('results/tables/spatial_channel_posterior_audit.csv')
    assert posterior['recording_actions']==180
    for r in pd.read_csv('results/tables/spatial_channel_posterior_audit.csv').to_dict('records'):
        assert digest(r['run_path'])==r['run_sha256']
        assert 0<=r['positive_gate_frames']<=r['prepared_speaker_frames']
        assert 0<=r['summed_noise_posterior']<=r['raw_window_frames']
    b=json.loads((root/'budget_summary.json').read_text());assert b['analysis_sha256']==digest('experiments/spatial_channel_budget.py')
    assert b['action_table_sha256']==digest('results/tables/spatial_channel_actions.csv')
    actions=pd.read_csv('results/tables/spatial_channel_actions.csv').set_index(['session','profile'])
    rows=read_jsonl('results/recovery_oracle/spatial_channel_budget.jsonl');random=read_jsonl('results/recovery_oracle/spatial_channel_random.jsonl')
    assert len(rows)==99 and len(random)==550
    for r in rows+random:
        assert len({x['session'] for x in r['selected']})==len(r['selected'])
        gain=damage=0
        for selected in r['selected']:
            a=actions.loc[(selected['session'],selected['action'])]
            assert abs(a.additional_wall_seconds-selected['seconds'])<1e-6
            gain+=int(a.recovered_activity);damage+=int(a.damage_utterances)
        assert (gain,damage)==(r['recovered_activity'],r['damage_utterances'])
        assert r['charged_additional_seconds']<=r['budget_seconds']+1e-6
        if r['policy']=='oracle_dynamic_no_damage':assert damage==0
    result=dict(additional_recordings=120,additional_windows=1560,bitwise_replayed_activity_recordings=120,
        summary_sha256=digest(root/'summary.json'),budget_summary_sha256=digest(root/'budget_summary.json'),
        additional_NIST_checks=120,utterance_action_records=15069,complete_missed_utterance_matrix=[301,3],
        measured_budget_policy_rows=99,random_rows=550,full_trained_MCA_reproduction=False)
    Path('results/logs/spatial_channel_validation.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':print(json.dumps(validate(),indent=2))
