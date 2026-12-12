"""Trace the native class token inside each verified transformer block."""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from trace import R, jax, jnp, np, nnx, src, measures
from minimal import save

def centered(x):
    split=np.asarray(x,dtype=np.float64).reshape(4,8,-1)
    return split-split.mean(1,keepdims=True)

def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))

def cosine(a,b):
    a,b=centered(a),centered(b)
    denom=rms(a)*rms(b)
    return float(np.mean(a*b)/denom) if denom else None

def inside(block,x,ncls):
    attention=block.attention
    assert not attention.normalize_qk
    q=attention.query(x)[:,:1]
    k=attention.key(x)
    v=attention.value(x)
    def attend(query,key,value):
        z=jnp.einsum('bqhd,bkhd->bhqk',query/jnp.sqrt(query.shape[-1]),key)
        weights=jax.nn.softmax(z,axis=-1)
        out=attention.out(jnp.einsum('bhqk,bkhd->bqhd',weights,value))
        return weights[:,:,0],out[:,0]
    weights,full=attend(q,k,v)
    swap=lambda t:jnp.roll(t,1,axis=0)
    native=attention(x)[:,0]
    mixed={'swap_'+mode:attend(swap(q) if 'q' in mode else q,swap(k) if 'k' in mode else k,
                               swap(v) if 'v' in mode else v)[1]
           for mode in ('q','k','v','qkv')}
    inputs=x[:,0]
    resid1=inputs+native
    n1=block.layer_norm_1(resid1)
    pre=block.dense_1(n1)
    rel=nnx.relu(pre)
    branch2=block.dense_2(rel)
    resid2=n1+branch2
    n2=block.layer_norm_2(resid2)
    return dict(weights=weights,manual=full,attention=native,inputs=inputs,resid1=resid1,norm1=n1,
                mlp_pre=pre,mlp_relu=rel,mlp=branch2,resid2=resid2,norm2=n2,**mixed)

def main():
    assert jax.default_backend()=='cpu'
    archive=np.load(here/'tensors.npz')
    final,_,_=R.load_trained_model(src.PARENT/'final-params.npz')
    _,graph,params,rest,_=R.build(R.SMALL,seed=0)
    init=nnx.merge(graph,params,rest)
    result={}
    tensors={}
    for name,model in [('initial',init),('endpoint',final)]:
        result[name]={}
        for i,block in enumerate(model.transformer_block_list):
            x=archive[name+('_combined' if i==0 else f'_block{i-1}')]
            reference=archive[f'{name}_cls{i}']
            run=jax.jit(lambda z:inside(block,z,model.num_cls_tokens))
            packs=[run(x[j:j+8]) for j in range(0,32,8)]
            values={k:np.concatenate([np.asarray(p[k]) for p in packs]) for k in packs[0]}
            for left,right in [('manual','attention'),('swap_qkv','attention')]:
                target=values[right]
                if left=='swap_qkv':
                    target=np.roll(target.reshape(4,8,-1),1,axis=1).reshape(32,-1)
                np.testing.assert_allclose(values[left],target,atol=3e-5,rtol=3e-5)
            np.testing.assert_allclose(values['norm2'],reference,atol=3e-5,rtol=3e-5)
            neg=run(np.repeat(x[:1],8,axis=0))
            np.testing.assert_array_equal(neg['norm2'][0],neg['norm2'][7])
            weights=values['weights'].astype(np.float64)
            tokens=model.num_cls_tokens
            stages={k:dict(direction_rms=rms(centered(v)),activation_rms=rms(v),
                            pair_rms=measures(v)['mean_direction_pair_rms'])
                    for k,v in values.items() if k!='weights'}
            result[name][i]=dict(stages=stages,cls_tokens=tokens,
                patch_attention_mass_per_head=weights[:,:,tokens:].sum(-1).mean(0).tolist(),
                attention_entropy_per_head=(-weights*np.log(np.maximum(weights,1e-300))).sum(-1).mean(0).tolist(),
                residual_attention_directional_cosine=cosine(values['inputs'],values['attention']),
                residual_mlp_directional_cosine=cosine(values['norm1'],values['mlp']),
                swap_direction_rms={k:rms(values[k]-values['attention']) for k in values if k.startswith('swap_')})
            tensors.update({f'{name}_{i}_{k}':v for k,v in values.items()})
    np.savez_compressed(here/'attention-tensors.npz',**tensors)
    save(here/'attention.json',result)

if __name__=='__main__':
    main()
