"""Attribute the actual archived T2 rotation differences to input positions, without running a model."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    upstream=read(HERE/'upstream.json')
    roster=read(HERE/'roster.json')
    assert sha(HERE/'roster.json')==upstream['roster_sha256'] and sha(HERE/'prepare.py')==upstream['code_sha256']
    ckpt=read(HERE/'result.json')
    folder=Path(ckpt['checkpoint']).parent
    output={}
    for split,items in roster['splits'].items():
        reports={row['id']:row for row in upstream['pairs'][split]}
        output[split]=[]
        for item in items:
            scene=item['scene']
            uid=scene['id']
            observed=reports[uid]
            path=folder/(uid+'.npz')
            assert sha(path)==observed['bundle'] and observed==read(path.with_suffix('.json'))
            with np.load(path,allow_pickle=False) as stored:
                left,right=(stored[name] for name in ('native','rotated'))
                assert len(stored['mono'])==scene['n_samples']
            k=(scene['n_samples']+2559)//2560
            assert left.dtype==right.dtype==np.float16 and left.shape==right.shape==(188,256) and 0<k<188
            for mode,x in [('native',left),('rotated',right)]:
                assert hashlib.sha256(x.tobytes()).hexdigest()==observed['conditions'][mode]['spatial_sha256']
                assert x[k:].tobytes()==x[-1:].tobytes()*(188-k)
            eligible=np.zeros(188,dtype=bool)
            eligible[observed['eligible']]=True
            assert eligible[:k].sum()==len(observed['eligible']) and not eligible[k:].any()
            delta=left.astype('f8')-right.astype('f8')
            assert np.count_nonzero(left.astype('f8')-left)==0
            energy=(delta**2).sum(axis=1)
            active=float(energy[eligible].sum())
            other=float(energy[:k][~eligible[:k]].sum())
            padded=float(energy[k:].sum())
            total=float(np.einsum('ij,ij->',delta,delta))
            assert total>0 and np.isclose(total,active+other+padded,rtol=1e-13,atol=1e-13)
            output[split].append(dict(id=uid,bundle_sha256=observed['bundle'],K=k,eligible=int(eligible.sum()),padding=188-k,
                identical_padding=left[-1].tobytes()==right[-1].tobytes(),
                changed_tail_dimensions=int(np.count_nonzero(left[-1]!=right[-1])),eligible_squared_l2=active,
                other_unpadded_squared_l2=other,padding_squared_l2=padded,total_squared_l2=total,
                padding_fraction=padded/total))
    result=dict(rows=output,upstream_sha256=sha(HERE/'upstream.json'),registration_sha256=sha(HERE/'padding-registration.md'),
                code_sha256=sha(Path(__file__)),scope='Archived pre-projector FP16 tokens for eight diagnostic pairs; no new model output.')
    p=HERE/'padding.json';q=p.with_suffix('.pending');q.write_text(json.dumps(result,indent=1)+'\n');q.replace(p)
    for split,group in output.items():
        print(split,[(r['padding'],r['changed_tail_dimensions'],round(r['padding_fraction'],4)) for r in group])


if __name__=='__main__':
    main()
