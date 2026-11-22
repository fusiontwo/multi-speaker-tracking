"""Independent integrity audit of all newly prepared native feature examples."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np

from evaluation.io import digest,read_jsonl


def main():
    begin=time.perf_counter();root=Path('results/metrics/mca_session_enrolled_features')
    results=[];parity=0;total_frames=total_windows=total_mixtures=0;groups=set()
    for split,count in [('dev',6),('test',54)]:
        batch=json.loads((root/split/'batch_summary.json').read_text())
        if batch['completed_recordings']!=count:raise ValueError('Incomplete required feature cohort')
        dirs=sorted(p.parent for p in (root/split).glob('*/summary.json'))
        assert len(dirs)==count
        for folder in dirs:
            summary=json.loads((folder/'summary.json').read_text())
            protocol=json.loads((folder/'protocol.json').read_text())
            assert digest(folder/'protocol.json')==summary['protocol_sha256']
            assert digest(folder/'mixtures.jsonl')==summary['manifest_sha256']
            for path,expected in protocol['source_hashes'].items():assert digest(path)==expected,path
            session=summary['source_recording'];assert session not in groups;groups.add(session)
            assert summary['source_split']==split and protocol['ground_truth_used'] is False
            original=Path('results/metrics/nsd_full_cohort')/split/folder.name/'frontend'
            om=json.loads((original/'metadata.json').read_text())
            with np.load(original/'features.npz') as x:emb=x['ivectors'].copy()
            rows=read_jsonl(folder/'mixtures.jsonl');assert len(rows)==summary['expected_mixtures']
            assert [r['mixture_id'] for r in rows]==list(range(len(rows)))
            frames=windows=0
            for row in rows:
                p=folder/f"{row['mixture_id']:05d}";assert row['status']=='completed'
                assert row['source_recording']==session and row['source_split']==split
                assert digest(p/'features.npz')==row['features_sha256']
                assert digest(p/'metadata.json')==row['metadata_sha256']
                meta=json.loads((p/'metadata.json').read_text())
                assert meta['source_recording']==session and meta['source_split']==split
                commands=json.loads((p/'commands.json').read_text())
                assert len(commands)==3 and all(c['returncode']==0 for c in commands)
                with gzip.open(p/'native_logs.txt.gz','rt') as f:log=f.read()
                assert all(name in log for name in ['compute-fbank-feats','copy-feats','apply-cmvn-sliding'])
                with np.load(p/'features.npz') as f:
                    n=1+(row['generated_samples']-400)//160
                    assert f['fbank'].shape==(n,40) and row['frames']==n
                    assert np.isfinite(f['fbank']).all() and np.isfinite(f['ivectors']).all()
                    np.testing.assert_array_equal(f['ivectors'],np.stack([emb[om['speakers'].index(s)] for s in meta['speakers']]))
                    np.testing.assert_array_equal(f['decision_times_seconds'],np.arange(n)*.01)
                    expected=np.zeros_like(f['initial_activity'])
                    for seg in meta['prior']['segments']:
                        first=int(seg['start']*1000/10);last=first+int((seg['end']-seg['start'])*1000/10)
                        expected[meta['speakers'].index(seg['speaker']),first:last]=1
                    np.testing.assert_array_equal(f['initial_activity'],expected)
                    # Every successful prior full-extractor development example
                    # independently validates identical actual FBANK/label output.
                    old=Path('results/metrics/mca_adaptation_features')/split/folder.name/p.name
                    if (old/'features.npz').exists():
                        with np.load(old/'features.npz') as previous:
                            np.testing.assert_array_equal(f['fbank'],previous['fbank'])
                            np.testing.assert_array_equal(f['initial_activity'],previous['initial_activity'])
                        parity+=1
                k=math.ceil((n-800)/400)+1
                assert row['training_windows']==k and row['pcm_max_absolute_error']==0
                frames+=n;windows+=k
            assert frames==summary['native_frames'] and windows==summary['training_windows']
            results.append(dict(split=split,index=folder.name,source_recording=session,
                mixtures=len(rows),frames=frames,training_windows=windows,
                summary_sha256=digest(folder/'summary.json'),protocol_sha256=digest(folder/'protocol.json')))
            total_frames+=frames;total_windows+=windows;total_mixtures+=len(rows)
            print(json.dumps(dict(validated_recordings=len(results),split=split,index=folder.name)),flush=True)
    assert total_mixtures==25026
    failure_counts=Counter()
    for p in Path('results/metrics/mca_adaptation_features/dev').glob('*/*/receipt.json'):
        row=json.loads(p.read_text());failure_counts[row.get('error','completed')]+=1
    result=dict(status='verified_all_source_session_enrolled_native_features',recordings=len(results),
        mixtures=total_mixtures,native_frames=total_frames,training_windows=total_windows,
        independent_full_frontend_bitwise_parity_examples=parity,
        per_mixture_development_outcomes=dict(failure_counts),records=results,
        validation_seconds=time.perf_counter()-begin,validator_sha256=digest(__file__),
        full_original_MCA_reproduction=False,full_five_epoch_training_executed=False,
        qualification='Fixed source-session enrollment is an explicit interface choice; original MCA adaptation enrollment policy and trained teacher are unavailable')
    Path('results/logs/adaptation_features_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))


if __name__=='__main__':main()
