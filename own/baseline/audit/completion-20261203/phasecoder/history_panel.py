import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trace import R, trace, nnx, jax, jnp


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    assert jax.default_backend() == 'cpu'
    hp, graph, params, rest, utils = R.build(R.SMALL, seed=0)
    archive = HERE/'tensors.npz'
    with np.load(archive) as saved:
        w, g, truth = [saved[k] for k in ('wave', 'geometry', 'truth')]
        ref = {k:saved[k+'_logits'] for k in ('initial','endpoint')}
    x = utils.get_mag_phase_features(w, hparams=hp)
    target = np.abs(truth[:,None] - R.grids()[0][None]).argmin(1)
    train = HERE.parents[2]/'.artifacts/outputs/phasecoder-1p5m-retrain-20261202/train'
    state = json.loads((train/'state.json').read_bytes())
    cont = HERE.parents[1]/'phasecoder-continuous-rotation/final-params.npz'
    rows = [('48k-control',cont,None)] + [(r['tag'],train/r['params'],r) for r in state['checkpoints'] if (train/r['params']).exists()]
    bind = dict(script=sha(Path(__file__)),registration=sha(HERE/'history-panel.md'), inputs=sha(archive),state=sha(train/'state.json'))
    dest = HERE/'history-panel.json'
    out=json.loads(dest.read_bytes()) if dest.exists() else dict(binding=bind,checkpoints={})
    assert out['binding']==bind
    @jax.jit
    def evaluate(p, features, geometry):
        value = trace(nnx.merge(graph,p,rest),features,geometry)
        return tuple(value[k] for k in ('logits','cls0','cls1','relu1','representation'))
    for tag,path,r in rows:
        digest = sha(path)
        if tag in out['checkpoints']:
            assert out['checkpoints'][tag]['sha256']==digest
            continue
        p=R.tree_load(path,params)
        if r is not None:
            assert R.params_digest(p)==r['params_digest']
        arrays, changed = [], []
        for ix in range(0,len(w),8):
            feat=x[ix:ix+8]
            geom=g[ix:ix+8]
            arrays.append([np.asarray(a) for a in evaluate(p,feat,geom)])
            changed.append(np.asarray(evaluate(p,feat,np.roll(geom,1,axis=1))[0]))
        z,*rep = [np.concatenate(v) for v in zip(*arrays,strict=True)]
        pred = z.argmax(1)
        logprob = z - np.logaddexp.reduce(z,axis=1,keepdims=True)
        ordered = np.sort(z,axis=1)
        if tag in ('s1-000000','48k-control'):
            np.testing.assert_allclose(z,ref['initial' if tag=='s1-000000' else 'endpoint'],rtol=2e-5,atol=3e-5)
        out['checkpoints'][tag] = dict(sha256=digest,path=str(path),histogram=np.bincount(pred,minlength=38).tolist(),
            forced_histogram=np.bincount(z[:,:37].argmax(1),minlength=37).tolist(),
            class23=int((pred==23).sum()),entropy=float(-(np.exp(logprob)*logprob).sum(1).mean()),
            correct_logit_mean=float(z[np.arange(len(z)),target].mean()),class23_logit_mean=float(z[:,23].mean()),
            margin_mean=float((ordered[:,-1]-ordered[:,-2]).mean()), layer_variances=[float(v.var(0).mean()) for v in rep],
            geom_max_abs=float(np.abs(z-np.concatenate(changed)).max()),geom_argmax_changed=int((pred!=np.concatenate(changed).argmax(1)).sum()),
            validation=r['val']['clean'] if r is not None else None)
        tmp=dest.with_suffix('.pending')
        tmp.write_text(json.dumps(out,allow_nan=False)+'\n')
        tmp.replace(dest)
    print('verified',len(out['checkpoints']), 'saved checkpoint entries',flush=True)

if __name__=='__main__':
    main()
