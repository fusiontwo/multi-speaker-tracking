"""Check both raw simulation runs and the failing released checkpoint load."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
outputs=root/'outputs'
def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(runs, destination):
    scores=[read(run/'score.json') for run in runs]
    failed=outputs/'lseend-sim-native-two/test.log'
    log=failed.read_text()
    def keys(label):
        line,=[s for s in log.splitlines() if s.lstrip().startswith(label)]
        return set(re.findall(r'"(model\.[^"]+)"',line))
    missing,unexpected=keys('Missing key(s)'),keys('Unexpected key(s)')
    assert missing and missing=={k.replace('dec.attractor_decoder.layers.','dec.layers.') for k in unexpected}
    assert len(missing)==len(unexpected)
    assert len({s['python'] for s in scores})==2
    assert all(s['components']==scores[0]['components'] and s['der_percent']==scores[0]['der_percent'] for s in scores)
    assert scores[0]['recordings']==scores[1]['recordings']
    rows=scores[0]['recordings']
    assert len(rows)==2 and all(r['posterior_shape'][1]==9 for r in rows)
    for run,score in zip(runs,scores):
        assert sha(run/'native.patch')==score['patch_sha256']
        assert read(run/'command.json')[0]==score['python']
        assert str(run/'evaluation.yaml') in read(run/'command.json')
        for row in rows:
            uid=row['uid']
            for field in ('audio','reference'):
                assert sha(root/'src/lseend'/row[field])==row[field+'_sha256']
            pred,=(run/'outputs').rglob('preds/'+uid+'.npy')
            for kind,path in [('logits',pred),('features',run/(uid+'.features.npy')),('labels',run/(uid+'.labels.npy'))]:
                assert sha(path)==row[kind+'_sha256']
                assert list(np.load(path,mmap_mode='r',allow_pickle=False).shape)==row[kind+'_shape']
            with h5py.File(run/(uid+'.h5')) as h:
                post=h['T_hat'][:]
            assert list(post.shape)==row['posterior_shape']
            assert hashlib.sha256(post.tobytes()).hexdigest()==row['posterior_sha256']
    result=dict(before=dict(log_sha256=sha(failed),missing_keys=len(missing),unexpected_keys=len(unexpected),
                            renamed_keys=sorted(unexpected)),
                runs=[dict(environment=s['python'],folder=r.name,score_sha256=sha(r/'score.json'),
                           test_log_sha256=sha(r/'test.log'),configuration_sha256=sha(r/'evaluation.yaml'),
                           checkpoint_sha256=s['checkpoint_sha256']) for r,s in zip(runs,scores)],
                source_commit=scores[0]['source_commit'],records=rows,components=scores[0]['components'],
                der_percent=scores[0]['der_percent'],independent_frames=sum(r['posterior_shape'][0] for r in rows),
                scalar_posteriors=sum(int(np.prod(r['posterior_shape'])) for r in rows),complete_split=False,
                scope='Released example audio and RTTMs bearing the ts_ns4_beta9_500 identifier. The paper describes 500 test mixtures for four speakers.')
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(len(missing),result['independent_frames'],result['scalar_posteriors'],result['der_percent'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs=2,default=[outputs/'lseend-sim-native-two-decoder',
                                                         outputs/'lseend-sim-native-two-decoder-independent'])
    parser.add_argument('--output',type=Path,default=base/'evidence/inputs/lseend-simulation-two-examples.json')
    args=parser.parse_args()
    verify([path.resolve() for path in args.runs],args.output)
