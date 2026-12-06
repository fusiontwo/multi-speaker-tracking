"""Apply the fixed 48k inference graph to the two archived 512-item cohorts, retaining class-token states."""
import copy
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from trace import R, src, jax, np, jnp, nnx, trace

def main():
    assert jax.default_backend() == 'cpu'
    native = src.PARENT
    model,hp,_ = R.load_trained_model(native/'final-params.npz')
    _,_,_,utils = R.import_official()
    renderer = src.renderer()
    pool = R.load_pool(R.train_pool_files(9,900)[600:],threads=1)
    rng = np.random.default_rng(999)
    arb = src.gate._gate3d_microphones(rng,512,4)
    fork = copy.deepcopy(rng)
    circle = src.gate._gate3d_microphones(None,512,4,geometry_rng=np.random.default_rng(17),continuous=True)
    eq = src.read(native/'cpu-equivalence.json')

    @jax.jit
    def record(wave, coords):
        f = utils.get_mag_phase_features(wave,hparams=hp)
        d = trace(model,f,coords)
        b = model.transformer_block_list[1]
        inp = d['block0']
        attn = b.attention(inp)[:,0]
        resid1 = inp[:,0] + attn
        norm1 = b.layer_norm_1(resid1)
        hidden = nnx.relu(b.dense_1(norm1))
        resid2 = norm1 + b.dense_2(hidden)
        return dict(inputs=inp[:,0], attention=attn, resid1=resid1,norm1=norm1,hidden=hidden,
                    resid2=resid2, norm2=d['cls1'],relu1=d['relu1'],representation=d['representation'],logits=d['logits'])

    collected={}
    for family,arr,draw,input_key in [('circle',circle,fork,'heldout_circle'),('arbitrary',arb,rng,'original_random_arrays')]:
        data=src.gate._gate3d_source_scene(draw,arr,pool,R.grids())
        assert [src.sha(v) for v in data] == eq[input_key]
        dry,dist,mpe,_,_=data
        runs=[record(renderer(dry[i:i+8],dist[i:i+8]),mpe[i:i+8]) for i in range(0,len(dry),8)]
        measures={k:np.concatenate([np.asarray(r[k]) for r in runs]) for k in runs[0]}
        with np.load(native/'predictions.npz',allow_pickle=False) as saved:
            z=measures['logits']
            np.testing.assert_array_equal(np.column_stack([z[:,:37].argmax(1),z.argmax(1)]),saved[family+'_correct'])
            np.testing.assert_array_equal(arr,saved[family+'_mics'])
        collected.update({family+'_'+k:v for k,v in measures.items()})
    path=HERE/'cohorts.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as prev:
            assert set(prev)==set(collected)
            for k,v in collected.items():
                np.testing.assert_array_equal(v,prev[k])
    else:
        tmp=path.with_suffix('.pending')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,**collected);stream.flush();os.fsync(stream.fileno())
        tmp.replace(path)
    print('Verified both GPU argmax indices on all 1024 CPU rows', flush=True)


if __name__=='__main__':
    main()
