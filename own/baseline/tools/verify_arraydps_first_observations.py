"""Verify the five posterior draws of the first MERL mixture for each completed array configuration."""
import hashlib
import json
from pathlib import Path
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial_benchmark import TABLES, verified

report = {}
for table, (speakers, channels) in TABLES.items():
    scores = root/f'outputs/arraydps-table{table}-scores/0000.json'
    if not scores.is_file():
        continue
    score = json.loads(scores.read_text())
    run = root/f'outputs/arraydps-table{table}-primary'
    protocol = json.loads((run/'protocol.json').read_text())
    assert protocol['table']==table and protocol['mixtures']==3000 and not protocol['independent']
    assert protocol['checkpoint_sha256']==json.loads((base/'locks/direct.json').read_text())['arraydps/model_ckpt.pt']['sha256']
    data = root/f'data/arraydps/merl-{speakers}mix-test/0000'
    manifest = (data/'manifest.json').read_bytes()
    row = json.loads(manifest)
    assert score['input_manifest_sha256']==hashlib.sha256(manifest).hexdigest() and score['id']==row['id']
    for meta in row['files'].values():
        assert hashlib.sha256((data/meta['file']).read_bytes()).hexdigest()==meta['sha256']
    trials = []
    assert score['index']==row['index']==0 and len(score['trials'])==protocol['trials']==5
    for i,item in enumerate(score['trials']):
        folder = run/'0000'/f'trial{i}'
        seed = speakers*100_000_000+channels*100_000+i
        verified(folder, row, channels, seed)
        receipt = (folder/'recordings.json').read_bytes()
        assert item['trial_receipt_sha256']==hashlib.sha256(receipt).hexdigest()
        trial = json.loads(receipt)
        assert item['reconstruction_snr']==trial['reconstruction_snr']
        trials.append(dict(seed=seed, receipt_sha256=item['trial_receipt_sha256'], estimates_sha256=trial['estimates_sha256'],
                           steps=trial['steps'], inference_seconds=trial['inference_seconds'],
                           reconstruction_snr=trial['reconstruction_snr'], reference_channel_metrics=item['metrics']))
    ml = max(range(len(trials)),key=lambda i:trials[i]['reconstruction_snr'])
    report[str(table)] = dict(id=row['id'],source_utterance_sha256=row['original_sha256'],waveforms=row['files'],
                              channels=list(range(1,channels+1)),speakers=speakers,expected_mixtures=3000,
                              evaluated_in_this_check=1,checkpoint_sha256=protocol['checkpoint_sha256'],
                              score_sha256=hashlib.sha256(scores.read_bytes()).hexdigest(),maximum_likelihood_trial=ml,trials=trials)
(base/'evidence/inputs/arraydps-first-observations.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v['trials'][v['maximum_likelihood_trial']]['reference_channel_metrics'] for k,v in report.items()})
