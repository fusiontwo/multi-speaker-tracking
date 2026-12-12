"""Replay a single authenticated PhaseCoder optimizer update under component-level interventions."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import FunctionType
import jax
import jax.numpy as jnp
import numpy as np

HERE=Path(__file__).resolve().parent
REPLAY=HERE.parent
ROOT=REPLAY.parents[3]
NATIVE=ROOT/'recipes/phasecoder_1p5m_gates_20261202.py'
sys.path.insert(0,str(NATIVE.parent))
load=lambda path:json.loads(path.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def replace_capture(fn, name, value):
    names=fn.__code__.co_freevars
    assert names.count(name)==1
    cells=list(fn.__closure__)
    cells[names.index(name)]=(lambda x: lambda: x)(value).__closure__[0]
    return FunctionType(fn.__code__,fn.__globals__,fn.__name__,fn.__defaults__,tuple(cells))


def load_leaves(path,template):
    items,definition=jax.tree_util.tree_flatten_with_path(template)
    with np.load(path,allow_pickle=False) as raw:
        keys=[jax.tree_util.keystr(k) for k,_ in items]
        assert set(keys)==set(raw.files)
        leaves=[]
        for k,(_,v) in zip(keys,items,strict=True):
            a=raw[k]
            assert a.shape==v.shape and a.dtype==v.dtype
            leaves.append(jnp.asarray(a))
    return definition.unflatten(leaves)


def same(actual,expected):
    for a,b in zip(jax.tree.leaves(actual),jax.tree.leaves(expected),strict=True):
        np.testing.assert_array_equal(np.asarray(a),np.asarray(b))

def store(path,value):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(value,indent=1,allow_nan=False)+'\n')
    tmp.replace(path)


def run(scope, done):
    assert jax.default_backend()=='gpu'
    assert done['binding']['device']==jax.devices()[0].device_kind and done['binding']['xla_flags']==os.environ.get('XLA_FLAGS')
    assert sha(NATIVE)==done['original_sha256']
    assert float(scope['ms'])==1
    step=scope['step']
    loss=scope['loss_fn']
    assert loss.__code__.co_freevars.count('W3')==1 and step.__wrapped__.__code__.co_freevars.count('loss_fn')==1
    weights=np.array([1.,1.,.5],dtype='f4')
    tests={'az':(1,0,0),'el':(0,1,0),'dist':(0,0,1),'aux':(0,1,1),'az_el':(1,1,0),'az_dist':(1,0,1),'zero':(0,0,0)}
    changed={n:replace_capture(loss,'W3',jnp.asarray(weights*np.asarray(flags,dtype='f4'))) for n,flags in tests.items()}
    steps={n:jax.jit(replace_capture(step.__wrapped__,'loss_fn',fn)) for n,fn in changed.items()}
    def classes(p):
        return np.concatenate([np.asarray(scope['predict_both'](p,w[i:i+128],g[i:i+128]))
            for w,g in scope['cohorts'].values() for i in range(0,len(w),128)])
    import phasecoder_1p5m_retrain_20261202 as release
    @jax.jit
    def logits(params,waves,coords):
        model=scope['nnx'].merge(scope['gd'],params,scope['rest'])
        features=scope['ut'].get_mag_phase_features(waves,hparams=scope['hp'])
        return release.forward_logits(model,features,coords*scope['ms'])[0]
    def geometry_effect(params):
        labels=scope['te'][3][:,0]
        result={}
        for name,(waves,coordinates) in scope['cohorts'].items():
            index=np.arange(len(labels))
            crossed=coordinates[index[:,None],scope['order']]
            def evaluate(coords):
                return np.concatenate([np.asarray(logits(params,waves[i:i+128],coords[i:i+128]))
                                       for i in range(0,len(labels),128)])
            normal,permuted=evaluate(coordinates),evaluate(crossed)
            pred=normal.argmax(1)
            result[name]=dict(n=len(labels),class_counts=np.bincount(pred,minlength=normal.shape[1]).tolist(),
                              correct_logit=float(normal[index,labels].mean()),class23_logit=float(normal[:,23].mean()),
                              changed_argmax=int(np.count_nonzero(pred!=permuted.argmax(1))),
                              max_logit_change=float(np.max(np.abs(normal-permuted))),
                              mean_absolute_logit_change=float(np.mean(np.abs(normal-permuted))))
        return result
    result={}
    for event,path in done['events'].items():
        if path in result:continue
        entry=REPLAY/path
        info=load(entry/'event.json')
        assert info['exact_native_model_and_adam_replay']
        receipt=HERE/f'loss-event-{info["step"]}.json'
        identity=dict(source=sha(entry/'event.json'),code=sha(Path(__file__)),design=sha(HERE/'loss-registration.md'))
        if receipt.exists():
            saved=load(receipt)
            assert saved['identity']==identity
            result[path]=saved['result']
            continue
        assert all(sha(entry/k)==v for k,v in info['files'].items())
        p=load_leaves(entry/'before.npz',scope['params'])
        q=load_leaves(entry/'after.npz',scope['params'])
        st=load_leaves(entry/'adam-before.npz',scope['st'])
        st_new=load_leaves(entry/'adam-after.npz',scope['st'])
        with np.load(entry/'last-minibatch.npz',allow_pickle=False) as f:
            batch=tuple(jnp.asarray(f[k]) for k in ('spc','dist','mpe','lab'))
        orig,state,cost=step(p,st,*batch)
        same((orig,state),(q,st_new))
        before,end=classes(p),classes(q)
        with np.load(entry/'class-indices.npz',allow_pickle=False) as ix:
            np.testing.assert_array_equal(before,ix['before'])
            np.testing.assert_array_equal(end,ix['after'])
        target=info['direction_class']
        assert np.all(end==target) and not np.all(before==target)
        reset=tuple(v._replace(mu=jax.tree.map(jnp.zeros_like,v.mu),nu=jax.tree.map(jnp.zeros_like,v.nu)) if hasattr(v,'mu') else v for v in st)
        assert sum(hasattr(v,'mu') for v in st)==1
        candidates={n:(fn,st) for n,fn in steps.items()}
        candidates.update(full_fresh_moments=(step,reset),zero_fresh_moments=(steps['zero'],reset))
        rows={}
        vectors={}
        for which,(fn,optimizer) in candidates.items():
            alt,_,v=fn(p,optimizer,*batch)
            predicted=classes(alt)
            mask=np.any(before!=target,axis=1)
            hit=np.all(predicted==target,axis=1)
            rows[which]=dict(loss=float(v),jointly_target=int(hit.sum()),newly_changed=int(hit[mask].sum()),sufficient=bool(hit.all()))
            vectors[which]=predicted
        w=scope['render'](*batch[:2])
        gr={}
        for n in ('az','el','dist'):
            tree=jax.jit(jax.grad(changed[n]))(p,w,batch[2],batch[3])
            gr[n]=np.concatenate([np.asarray(v).ravel().astype('f8') for k,v in jax.tree_util.tree_flatten_with_path(tree)[0]
                                  if k[0].key not in ('dense_azimuth','dense_elevation','dense_dist')])
        shared={k:float(np.linalg.norm(v)) for k,v in gr.items()}
        cos={a+'/'+b:float(gr[a].dot(gr[b])/(shared[a]*shared[b])) if shared[a]*shared[b]>0 else None for a,b in [('az','el'),('az','dist'),('el','dist')]}
        witness=HERE/f'loss-event-{info["step"]}.npz'
        np.savez(witness,**vectors)
        result[path]=dict(step=info['step'],target=target,n=1024,control_exact=True,loss=float(cost),trials=rows,
                          shared_gradient_norm=shared,shared_gradient_cosine=cos,source=sha(entry/'event.json'),classes=sha(witness),
                          geometry_before=geometry_effect(p),geometry_after=geometry_effect(q),
                          minibatch_azimuth_counts=np.bincount(np.asarray(batch[3])[:,0],minlength=38).tolist())
        store(receipt,dict(identity=identity,result=result[path]))
    marker=REPLAY/('cursor.json' if done.get('partial') else 'complete.json')
    dest=HERE/('loss-partial.json' if done.get('partial') else 'loss.json')
    store(dest,dict(events=done['events'],results=result,code=sha(Path(__file__)),
                    design=sha(HERE/'loss-registration.md'),native_replay=sha(marker),partial=bool(done.get('partial'))))


if __name__=='__main__':
    if '--committed-events' in sys.argv:
        cursor=load(REPLAY/'cursor.json')
        assert all(sha(REPLAY/path/'event.json')==value for path,value in cursor['event_manifests'].items())
        done=dict(events=cursor['events'],binding=cursor['binding'],original_sha256=cursor['binding']['recipe'],partial=True)
    else:
        done=load(REPLAY/'complete.json')
    text=NATIVE.read_text()
    anchor='        hist, losses, t0 = [], [], time.time()\n        for k in range(steps + 1):'
    assert text.count(anchor)==1 and sha(NATIVE)==done['original_sha256']
    original=load(ROOT/'audit/phasecoder-continuous-rotation/result.json')
    sys.argv=[str(NATIVE),'gate3d',json.dumps([original['config']])]
    # Native cmd_gate3d initializes the exact held-out worlds once and exits before taking any training update.
    os.environ['P15_CONTINUOUS_DIR']=str(HERE)
    code=compile(text.replace(anchor,'        intervene(locals(), verified)\n        return\n'+anchor),str(NATIVE),'exec')
    exec(code,dict(__file__=str(NATIVE),__name__='__main__',intervene=run,verified=done))
