"""Check streaming output against native Lightning for every recording in an AMI split."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument('split', choices=('dev', 'test'))
split = parser.parse_args().split
base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
streaming = root/'outputs'/('lseend-streaming-'+split)
lightning = root/'outputs'/('lseend-native-'+split)
score = read(streaming/'score.json')
native_score = read(lightning/'score.json')
origin, = (r for r in read(base/'evidence/inputs/lseend-paper-population.json') if r['split'] == split)
native = {r['uid']: r for r in read(lightning/'recordings.json')}
assert score['full_split'] and not native_score['pilot']
assert origin['files'] == len(score['rows']) == native_score['records'] == score['recordings']
assert {r['uid'] for r in score['rows']} == set(native) == set(origin['sessions'])

for row in score['rows']:
    uid = row['uid']
    ref = native[uid]
    folder = streaming/uid
    assert row == read(folder/'recording.json')
    assert row['raw_sha256'] == ref['raw_sha256'] == origin['sessions'][uid]
    assert row['pcm_8k_wav_sha256'] == ref['pcm_8k_wav_sha256']
    assert digest(folder/(uid+'.npy')) == row['logits_sha256']
    assert digest(folder/(uid+'.h5')) == row['posterior_sha256']
    assert digest(lightning/ref['native_npy']) == row['lightning_logits_sha256'] == ref['native_npy_sha256']
    assert digest(lightning/(uid+'.h5')) == ref['h5_sha256']
    a, b = np.load(folder/(uid+'.npy')), np.load(lightning/ref['native_npy'])
    n = min(len(a), len(b))
    assert (len(a),len(b),n) == (row['frames'],row['lightning_frames'],row['common_frames'])
    assert a.shape[1:] == b.shape[1:] == (4,)
    assert np.count_nonzero((a[:n]>0)!=(b[:n]>0)) == row['changes_on_common_frames']
    assert float(np.max(np.abs(a[:n]-b[:n]))) == row['max_abs_logit_difference']
    with h5py.File(folder/(uid+'.h5')) as sa, h5py.File(lightning/(uid+'.h5')) as sb:
        assert sa['T_hat'].shape == a.shape and sb['T_hat'].shape == b.shape
        row['scorer_input_changes'] = int(np.count_nonzero((sa['T_hat'][:n]>.5)!=(sb['T_hat'][:n]>.5)))

components = score['components']
assert components == {k: sum(r['components'][k] for r in score['rows']) for k in components}
assert math.isclose(score['DER_percent'],100*sum(components[k] for k in ('confusion','missed detection','false alarm'))/components['total'])
published = {'dev':20.97,'test':20.76}[split]
totals = {k: sum(r[k] for r in score['rows']) for k in ('frames','lightning_frames','common_frames','changes_on_common_frames','scorer_input_changes')}
report = dict(score, **totals, command=read(streaming/'command.json'), paper_DER=published,
              lightning_DER=native_score['DER_percent'], delta_pp=score['DER_percent']-published,
              streaming_minus_lightning_pp=score['DER_percent']-native_score['DER_percent'],
              component_differences={k: v-native_score['components'][k] for k,v in components.items()})
(base/'evidence/inputs'/(streaming.name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k not in ('rows','command')})
