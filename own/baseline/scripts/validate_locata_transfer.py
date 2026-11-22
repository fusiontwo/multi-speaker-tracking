"""Validate retained raw heads, independent angular arithmetic and full coverage."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from evaluation.io import digest, read_jsonl


def validate():
    root=Path('results/metrics/phasecoder_locata_transfer')
    summary=json.loads((root/'analysis/summary.json').read_text())
    assert summary['analysis_sha256']==digest('experiments/locata_transfer_analysis.py')
    assert not summary['exact_paper_reproduction'] and not summary['pristine_holdout']
    profiles=['shared_gain8','shared_gain4','shared_gain2','shared_gain_zero_MPE8']
    total=0; comparisons=[]; artifact_hashes={}
    h=hashlib.sha256();checkpoint=Path('vendor/phasecoder/checkpoints/v1')
    for path in sorted(checkpoint.rglob('*')):
        if path.is_file():h.update(str(path.relative_to(checkpoint)).encode());h.update(path.read_bytes())
    for split,records,frames in [('dev',5,107),('eval',26,664)]:
        out=root/split;lock=json.loads((out/'protocol_lock.json').read_text())
        provenance=json.loads((out/'provenance.json').read_text())
        assert provenance['checkpoint_tree_sha256']==h.hexdigest()
        assert provenance['protocol_lock_sha256']==digest(out/'protocol_lock.json')
        assert lock['config_sha256']==digest('configs/phasecoder_locata_transfer.json')
        assert lock['runner_sha256']==digest('experiments/phasecoder_locata_transfer.py')
        assert lock['adapter_sha256']==digest('evaluation/locata.py')
        assert lock['preprocessing_sha256']==digest('evaluation/phasecoder_transfer.py')
        assert len(lock['cohort'])==records and provenance['loaded_checkpoint_leaves']==95
        gains={}; counts={p:0 for p in profiles}
        for profile in profiles:
            paths=sorted((out/profile).glob('task*.jsonl'));assert len(paths)==records
            for path in paths:
                rows=read_jsonl(path);raw=np.load(path.with_suffix('.npz'))
                assert raw['embeddings'].shape==(len(rows),256)
                for head,n in [('azimuth',38),('distance',13),('elevation',18)]:
                    assert raw[head].shape==(len(rows),n) and np.isfinite(raw[head]).all()
                    np.testing.assert_allclose(raw[head].sum(1),1,atol=1e-5)
                    np.testing.assert_array_equal(raw[head].argmax(1),[r[f'{head}_bin'] for r in rows])
                assert np.isfinite(raw['embeddings']).all()
                for r in rows:
                    key=(r['recording'],r['frame'])
                    if key in gains:assert gains[key]==(r['common_gain'],r['reference_peak'])
                    gains[key]=(r['common_gain'],r['reference_peak'])
                if split=='dev' and profile=='shared_gain8':
                    old=np.load(Path('results/metrics/phasecoder_locata_contract_dev')/path.with_suffix('.npz').name)
                    errors={head:float(np.max(np.abs(raw[head]-old[head]))) for head in raw.files}
                    for head in raw.files:np.testing.assert_allclose(raw[head],old[head],atol=2e-5,rtol=2e-5)
                    comparisons.append(dict(recording=path.stem,maximum_errors=errors))
                counts[profile]+=len(rows);total+=len(rows)
                for p in [path,path.with_suffix('.npz')]:artifact_hashes[str(p)]=digest(p)
            assert counts[profile]==frames
        scores=[r for r in read_jsonl(root/'analysis/frame_scores.jsonl') if r['split']==split and r['profile'] in profiles]
        assert len(scores)==2*frames*4
        for r in scores:
            active=[s for s in r['sources'] if s['activity_fraction'] >= .5] if r['vad_profile']=='majority' else [s for s in r['sources'] if s['activity_fraction']>0]
            predicted=-180+10*r['azimuth_bin'] if r['azimuth_bin']<37 else None
            errors=[] if predicted is None else [min((predicted-s['azimuth_degrees'])%360,(s['azimuth_degrees']-predicted)%360) for s in active]
            assert r['correct_at_10']==bool(errors and min(errors)<=10)
            if errors:assert abs(r['nearest_error_degrees']-min(errors))<1e-9
            else:assert r['nearest_error_degrees'] is None
            assert r['source_true_positives']==int(r['correct_at_10'])
            for name,steps in [('readme_eq11',11),('official_colab',12)]:
                expected=None if r['distance_bin']==12 else .1+r['distance_bin']*5.9/steps
                value=r[name+'_distance_prediction_m']
                if expected is None:assert value is None
                else:assert abs(value-expected)<1e-12
                error=r[name+'_distance_error_m']
                if expected is not None and len(active)==1:assert abs(error-abs(expected-active[0]['distance_m']))<1e-12
                else:assert error is None
        matrix=pd.read_csv(root/f'analysis/{split}_success_matrix.csv')
        assert len(matrix)==(81 if split=='dev' else 459)
        successes=matrix[profiles].to_numpy(bool)
        for profile in profiles:
            c=next(c for c in summary['complementarity'] if c['split']==split and c['profile']==profile)
            assert c['oracle_union_correct']==int(successes.any(1).sum())
            assert c['oracle_gap']==int(successes.any(1).sum()-successes.sum(0).max())
        costs=json.loads((out/'costs.json').read_text());assert len(costs)==records*4
        assert all(c['standalone_wall_seconds']>0 and c['common_gain']>0 for c in costs)
    assert total==3084
    result=dict(status='verified_completed_transfer_artifacts_not_original_paper_reproduction',
        new_frame_predictions=total,recording_profile_runs=124,
        dev_diagnostic_replay_comparisons=comparisons,
        independent_scoring_recomputed=True,common_gain_equal_across_profiles=True,
        checkpoint_tree_sha256=h.hexdigest(),summary_sha256=digest(root/'analysis/summary.json'),
        artifact_hashes=artifact_hashes,validator_sha256=digest(__file__))
    Path('results/logs/locata_transfer_validation.json').write_text(json.dumps(result,indent=2))
    return {k:v for k,v in result.items() if k not in ['artifact_hashes','dev_diagnostic_replay_comparisons']}


if __name__=='__main__':print(json.dumps(validate(),indent=2))
