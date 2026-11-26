"""Compare the first five Table 2 posterior draws in each of two raw runs."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial_benchmark import verified


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    data = root/'data/arraydps/merl-2mix-test/0000'
    manifest = data/'manifest.json'
    row = read(manifest)
    assert all(sha(data/r['file'])==r['sha256'] for r in row['files'].values())
    checkpoint = sha(root/'models/arraydps/model_ckpt.pt')
    assert checkpoint == read(base/'locks/direct.json')['arraydps/model_ckpt.pt']['sha256']
    result = []
    estimates = set()
    for repeat in (False,True):
        role, env = ('independent','arraydps-independent') if repeat else ('primary','arraydps-gpu')
        run = root/'outputs'/('arraydps-table2-'+role)
        spec = read(run/'protocol.json')
        assert spec['executable']==str(root/'env'/env/'bin/python') and spec['independent']==repeat
        assert spec['table']==2 and spec['mixtures']==3000 and spec['trials']==5 and spec['checkpoint_sha256']==checkpoint
        scored = root/'outputs'/('arraydps-table2-independent-first-scores' if repeat else 'arraydps-table2-scores')/'0000.json'
        evaluation = read(scored)
        assert evaluation['input_manifest_sha256']==sha(manifest) and evaluation['id']==row['id'] and len(evaluation['trials'])==5
        trials=[]
        for i,score in enumerate(evaluation['trials']):
            folder=run/'0000'/f'trial{i}'
            seed=200_400_000 + int(repeat)*1_000_000_000 + i
            verified(folder,row,4,seed)
            receipt=folder/'recordings.json'
            trial=read(receipt)
            assert sha(receipt)==score['trial_receipt_sha256'] and trial['reconstruction_snr']==score['reconstruction_snr']
            assert trial['executable']==spec['executable'] and trial['device']=='cuda'
            estimates.add(trial['estimates_sha256'])
            trials.append(dict(seed=seed,receipt_sha256=sha(receipt),estimate_sha256=trial['estimates_sha256'],
                               metrics=score['metrics'],inference_seconds=trial['inference_seconds'],
                               reconstruction_snr=trial['reconstruction_snr']))
        best = max(range(5),key=lambda i:trials[i]['reconstruction_snr'])
        metrics={}
        for name in trials[0]['metrics']:
            values=[s['metrics'][name] for s in trials]
            metrics[name]=dict(mean=statistics.fmean(values),sample_std=statistics.stdev(values),
                               oracle_max=max(values),maximum_likelihood=values[best])
        if repeat:
            summary=read(scored.with_name('summary.json'))
            assert summary['files']==1 and not summary['full']
            for name,stats in metrics.items():
                assert all(math.isclose(v,summary[name]['mean_within_mixture_sample_std' if k=='sample_std' else k],abs_tol=1e-12)
                           for k,v in stats.items())
        result.append(dict(role=role,protocol=spec,protocol_sha256=sha(run/'protocol.json'),score_sha256=sha(scored),
                           metrics=metrics,likelihood_selected_trial=best,trials=trials))
    assert len(estimates)==10
    report=dict(id=row['id'],input_manifest_sha256=sha(manifest),scope='First mixture of 3,000, four microphones. '
                'Distinct prespecified local seeds; paper seeds unavailable.',steps=400,source_audio=row['original_sha256'],
                files=row['files'],runs=result)
    (base/'evidence/inputs/arraydps-table2-first-draws-pair.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print([(r['role'],r['likelihood_selected_trial'],r['metrics']['SI_SDR_dB']) for r in result])


if __name__=='__main__':
    main()
