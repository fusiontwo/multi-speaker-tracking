"""Verify the two AMI inference paths at the model output, scorer input and aggregate levels."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


parser=argparse.ArgumentParser()
parser.add_argument('split',choices=('dev','test'))
parser.add_argument('--independent',action='store_true',help='Compare the two separately installed Lightning runs.')
args=parser.parse_args()
base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
native=root/'outputs'/('lseend-native-'+args.split)
control=root/'outputs'/('ls-ami-dev' if args.split=='dev' else 'ls-ami-main')
control_rows={}
if args.independent:
    control=native
    native=root/'outputs'/('lseend-native-independent-'+args.split)
    control_rows={r['uid']:r for r in read(control/'recordings.json')}
score=read(native/'score.json')
origin,= (r for r in read(base/'evidence/inputs/lseend-paper-population.json') if r['split']==args.split)
config=read(native/'configuration.json')
assert not score['pilot'] and config['checkpoint_sha256']==digest(root/'models/lseend/ami.ckpt')
if args.independent:
    original_config=read(control/'configuration.json')
    assert config['python']==str(root/'env/lseend-independent/bin/python')
    assert original_config['python']==str(root/'env/lseend/bin/python')
    assert dict(original_config,python=config['python'])==config
records=read(native/'recordings.json')
assert len(records)==score['records']==origin['files'] and {r['uid'] for r in records}==set(origin['sessions'])
verified=[]
for row in records:
    uid=row['uid']
    assert row['raw_sha256']==origin['sessions'][uid]
    if args.independent:
        primary=control_rows[uid]
        assert primary['raw_sha256']==row['raw_sha256'] and primary['pcm_8k_wav_sha256']==row['pcm_8k_wav_sha256']
        earlier=control/primary['native_npy']
        control_hash=primary['native_npy_sha256']
        assert digest(control/(uid+'.h5'))==primary['h5_sha256']
    else:
        earlier=control/(uid+'.npy')
        control_hash=row['wrapper_npy_sha256']
    new=native/row['native_npy']
    assert digest(earlier)==control_hash and digest(new)==row['native_npy_sha256']
    a=np.load(earlier,allow_pickle=False)
    b=np.load(new,allow_pickle=False)
    assert list(a.shape)==list(b.shape)==row['native_shape'] and a.dtype==b.dtype==np.float32
    delta=float(np.max(np.abs(a-b)))
    different=int(np.count_nonzero((a>0)!=(b>0)))
    if not args.independent:
        assert delta==row['max_abs_logit_difference'] and different==row['differing_binary_predictions']
    assert digest(native/(uid+'.h5'))==row['h5_sha256']
    with h5py.File(control/(uid+'.h5')) as first,h5py.File(native/(uid+'.h5')) as second:
        pa=first['T_hat'][:]
        pb=second['T_hat'][:]
        assert pa.shape==pb.shape==b.shape
        changed=int(np.count_nonzero((pa>.5)!=(pb>.5)))
    verified.append(dict(uid=uid,frames=a.shape[0],speaker_decisions=a.size,
                         logit_sign_changes=different,scorer_input_changes=changed,
                         max_abs_logit_difference=delta,raw_sha256=row['raw_sha256'],
                         native_npy_sha256=row['native_npy_sha256'],control_npy_sha256=control_hash))
old=read(control/'score.json')
paper={'dev':20.97,'test':20.76}[args.split]
report=dict(split=args.split,recordings=len(verified),frames=sum(i['frames'] for i in verified),
            speaker_decisions=sum(i['speaker_decisions'] for i in verified),
            differing_logit_signs=sum(i['logit_sign_changes'] for i in verified),
            differing_scorer_decisions=sum(i['scorer_input_changes'] for i in verified),
            max_abs_logit_difference=max(i['max_abs_logit_difference'] for i in verified),
            native_DER=score['DER_percent'],control_DER=old['DER_percent'],paper_DER=paper,
            delta_pp=score['DER_percent']-paper,identical_scoring_components=score['components']==old['components'],
            configuration=config,rows=verified)
if args.independent:
    report['primary_python']=original_config['python']
    report['independent_python']=config['python']
(base/'evidence/inputs'/(native.name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k not in ('rows','configuration')})
