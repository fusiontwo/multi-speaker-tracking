"""Trace oracle-SAD decisions to each run's own raw AMI posteriors."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def read(path):
    return json.loads(path.read_text())


def tensor(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    with h5py.File(path) as stream:
        return stream['T_hat'][:]


parser=argparse.ArgumentParser()
parser.add_argument('split',choices=('test','dev'))
args=parser.parse_args()
base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
paper=16.66 if args.split=='test' else 16.74
expected=set((root/'src/ami/lists'/(args.split+'.meetings.txt')).read_text().split())
raw_dirs=[root/'outputs'/d for d in ['ls-ami-'+('main' if args.split=='test' else 'dev'),
          'lseend-native-'+args.split,'lseend-native-independent-'+args.split]]
outputs=[p.with_name(p.name+'-oracle-sad') for p in raw_dirs]
scores=[read(p/'score.json') for p in outputs]
rows=[{r['uid']:r for r in s['inputs']} for s in scores]
for raw,score,items in zip(raw_dirs,scores,rows):
    assert Path(score['raw_run'])==raw and score['recordings']==len(expected) and items.keys()==expected
for path,name in zip(scores[1:],('lseend','lseend-independent')):
    assert path['python']==str(root/'env'/name/'bin/python')
changed=[]
repeat_changes=0
for uid in sorted(expected):
    f=uid+'.h5'
    raw=[tensor(p/f,r[uid]['posterior_sha256']) for p,r in zip(raw_dirs,rows)]
    final=[tensor(p/f,r[uid]['output_sha256']) for p,r in zip(outputs,rows)]
    assert all(t.shape==raw[0].shape for t in [*raw,*final]) and all(np.isin(t,[0,1]).all() for t in final)
    assert rows[1][uid]['raw_sha256']==rows[2][uid]['raw_sha256']
    assert rows[1][uid]['inference_wav_sha256']==rows[2][uid]['inference_wav_sha256']
    repeat_changes+=int(np.count_nonzero(final[1]!=final[2]))
    for frame in np.flatnonzero(np.any(final[0]!=final[1],axis=1)):
        p,q=raw[0][frame],raw[1][frame]
        # The release assigns a single argmax speaker if oracle speech is active
        # and every speaker posterior is below the decision threshold.
        assert not (p>.5).any() and not (q>.5).any()
        assert all(final[i][frame].sum()==1 and final[i][frame].argmax()==raw[i][frame].argmax() for i in (0,1))
        changed.append(dict(uid=uid,frame=int(frame),wrapper_posterior=p.tolist(),lightning_posterior=q.tolist(),
                            wrapper_speaker=int(p.argmax()),lightning_speaker=int(q.argmax())))
result=dict(split=args.split,recordings=len(expected),paper_DER=paper,wrapper_DER=scores[0]['DER_percent'],
            native_DER=scores[1]['DER_percent'],independent_DER=scores[2]['DER_percent'],
            delta_pp=scores[1]['DER_percent']-paper,independent_post_sad_decision_changes=repeat_changes,
            independent_components_equal=scores[1]['components']==scores[2]['components'],
            differing_wrapper_frames=changed,score_sha256=[hashlib.sha256((p/'score.json').read_bytes()).hexdigest() for p in outputs])
(base/'evidence/inputs'/f'lseend-oracle-comparison-{args.split}.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k!='differing_wrapper_frames'},'wrapper frames',len(changed))
