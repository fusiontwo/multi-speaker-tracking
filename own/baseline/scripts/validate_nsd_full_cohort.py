"""Replay actual neural probabilities and Eq10--13 gates across the full cohort."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from baselines.mca_dcf_ds.session_nsd import identity_overlap_mean,binary_segments


def validate():
    root=Path('results/metrics/nsd_full_cohort');adroot=Path('results/metrics/adaptation_full_cohort')
    summary=json.loads((root/'summary.json').read_text());adsummary=json.loads((adroot/'summary.json').read_text())
    assert summary['analysis_sha256']==digest('experiments/nsd_full_analysis.py')
    assert adsummary['analysis_sha256']==digest('experiments/adaptation_full_analysis.py')
    nist=json.loads((root/'nist_parity/summary.json').read_text())
    assert nist['recordings']==60 and nist['all_within_native_print_precision']
    windows=0;hashes={};checks=[]
    for split,count in [('dev',6),('test',54)]:
        lock=json.loads((root/split/'protocol_lock.json').read_text())
        for p,h in lock['source_hashes'].items():assert digest(p)==h
        assert len(lock['cohort'])==count
        assert json.loads((root/split/'completion.json').read_text())['recordings']==count
        assert json.loads((adroot/split/'completion.json').read_text())['recordings']==count
        assert len(read_jsonl(root/split/'predictions.jsonl'))==count
        for i in range(count):
            folder=root/split/f'{i:03d}';nsd=folder/'nsd';ad=adroot/split/f'{i:03d}'
            run=json.loads((folder/'run.json').read_text())
            assert digest(nsd/'predictions.jsonl')==run['prediction_sha256']
            result=json.loads((nsd/'summary.json').read_text());meta=json.loads((nsd/'windows.json').read_text())
            assert result['prediction']['conditioning']=='estimated'
            assert result['prediction']['checkpoint_sha256']=='1036bca55b9737f41eed52fc7e4292a805798027e13af45119f920e249ea4091'
            for p,h in result['source_hashes'].items():assert digest(p)==h
            raw=np.load(nsd/'probabilities.npz');saved=np.load(nsd/'stitched.npz')
            actual,coverage,all_coverage=identity_overlap_mean(raw['activity'],meta['window_starts_frames'],
                meta['global_slot_indices'],result['frames'],len(result['speakers']))
            for a,b in [(actual,saved['activity']),(coverage,saved['speaker_coverage']),(all_coverage,saved['window_coverage'])]:np.testing.assert_array_equal(a,b)
            segments=binary_segments(actual>.5,result['speakers'],saved['boundaries_seconds'])
            assert segments==result['prediction']['segments']
            windows+=result['windows']
            prior=np.load(ad/'priors.npz');supported=prior['nsd_supported'];clean=np.zeros_like(prior['clean_activity'])
            overlap=np.zeros_like(prior['nsd_overlap']);overlap[supported]=(prior['nsd_probability'][:,supported]>.5).sum(0)>1
            clean[:,supported]=(prior['spatial_probability'][:,supported]>.2)&~overlap[None,supported]
            np.testing.assert_array_equal(clean,prior['clean_activity']);np.testing.assert_array_equal(overlap,prior['nsd_overlap'])
            assert np.all(np.isnan(prior['nsd_probability'][:,~supported]))
            admeta=json.loads((ad/'summary.json').read_text())
            assert admeta['code_sha256']==digest('experiments/adaptation_full_cohort.py')
            assert admeta['combination_code_sha256']==digest('baselines/mca_dcf_ds/adaptation_prior.py')
            for p,h in admeta['source_hashes'].items():assert digest(p)==h
            assert admeta['nsd_output_sha256']==digest(nsd/'stitched.npz')
            for p in [nsd/'probabilities.npz',nsd/'stitched.npz',nsd/'windows.npz',ad/'priors.npz',folder/'run.json']:
                hashes[str(p)]=digest(p)
            checks.append(dict(split=split,index=i,windows=result['windows'],session=result['prediction']['session']))
    assert windows==summary['total_windows']
    rows=read_jsonl('results/failure_analysis/nsd_full_utterances.jsonl');assert len(rows)==5023
    for r in rows:
        assert r['recovery_success']==(r['initial_mapped_activity_recall']<.05 and r['mapped_activity_recall']>=.5)
        assert r['damaged_previous_activity']==(r['initial_mapped_activity_recall']>=.5 and r['mapped_activity_recall']<.5)
        assert r['false_recovery'] is None and r['asr_error'] is None
    assert len(read_jsonl(adroot/'prior_quality.jsonl'))==120
    budget=json.loads((root/'budget_summary.json').read_text())
    assert budget['analysis_sha256']==digest('experiments/nsd_spatial_budget.py')
    for p,h in budget['source_hashes'].items():assert digest(p)==h
    actions=pd.concat([pd.read_csv('results/tables/spatial_channel_actions.csv'),
                       pd.read_csv('results/tables/nsd_full_sessions.csv')],ignore_index=True)
    actions=actions[actions.split=='test'].set_index(['session','profile'])
    policies=read_jsonl('results/recovery_oracle/nsd_spatial_budget.jsonl')
    random=read_jsonl('results/recovery_oracle/nsd_spatial_random.jsonl')
    assert len(policies)==budget['policy_rows']==132
    assert len(random)==budget['random_rows']==550
    for row in policies+random:
        assert row['charged_additional_seconds']<=row['budget_seconds']+1e-6
        assert len({a['session'] for a in row['selected']})==len(row['selected'])
        selected=[actions.loc[(a['session'],a['action'])] for a in row['selected']]
        assert sum(a.recovered_activity for a in selected)==row['recovered_activity']
        assert sum(a.damage_utterances for a in selected)==row['damage_utterances']
        for a,b in zip(selected,row['selected']):assert abs(a.additional_wall_seconds-b['seconds'])<1e-8
        if row['policy']=='oracle_dynamic_no_damage':assert row['damage_utterances']==0
    assert budget['full_budget_recording_oracle']==int(actions.reset_index().groupby('session').recovered_activity.max().sum())
    replay=json.loads(Path('results/logs/nsd_full_prior_replay.json').read_text())
    assert all(all(v.values()) for r in replay for k,v in r.items() if k!='index')
    replay=json.loads(Path('results/logs/adaptation_full_prior_replay.json').read_text())
    assert all(f['exact'] for r in replay for f in r['fields'].values())
    out=dict(status='validated_full_qualified_components_not_full_MCA',recordings=60,windows=windows,
        independently_NIST_scored_recordings=60,bitwise_neural_overlap_replays=60,
        exact_prior_gate_replays=60,prior_two_dev_results_bitwise_identical=True,
        per_utterance_records=5023,candidate_quality_records=120,
        compute_policy_rows=len(policies),compute_random_rows=len(random),budget_summary_sha256=digest(root/'budget_summary.json'),
        summary_sha256=digest(root/'summary.json'),adaptation_summary_sha256=digest(adroot/'summary.json'),
        artifact_hashes=hashes,checks=checks,validator_sha256=digest(__file__))
    Path('results/logs/nsd_full_validation.json').write_text(json.dumps(out,indent=2))
    return {k:v for k,v in out.items() if k not in ['artifact_hashes','checks']}


if __name__=='__main__':print(json.dumps(validate(),indent=2))
