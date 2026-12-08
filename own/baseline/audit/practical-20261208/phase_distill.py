"""Small CPU training intervention using the public 6M on identical reverberant waveforms.

Diagnostic modified objective only. The native recipe and both original Adam
trajectories are read-only. Train scenes use a registered training RIR shard
and train-clean-100; the fixed endpoint is evaluated on dev-clean and VALBANK.
"""
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from phase_room_rotation import forward, p


def main():
    r = p.R
    scope, template = p.native.setup()
    parent = r.tree_load(p.PARENT,template)[0]
    student = forward(scope['gd'],scope['rest'],scope['hp'],scope['ut'])
    cu, mh, _, ut = r.import_official()
    hp = mh.HParams()
    gd, trained, rest = nnx.split(cu.load_model(checkpoint_path=r.tb.CKPT,hparams=hp),nnx.Param,...)
    teacher = forward(gd,rest,hp,ut)
    render = r.make_fns(scope['gd'],scope['rest'],scope['hp'],scope['ut'])['wave']
    optimizer = optax.adam(1e-4)
    def loss(params, wave, geo, target, label):
        logits = student(params,wave,geo)[0]
        supervised = optax.softmax_cross_entropy_with_integer_labels(logits,label)
        distilled = optax.softmax_cross_entropy(logits, jax.nn.softmax(target))
        return (supervised+distilled).mean()/2
    @jax.jit
    def update(params,state,wave,geo,target,label):
        objective, gradient = jax.value_and_grad(loss)(params,wave,geo,target,label)
        change,state = optimizer.update(gradient,state,params)
        return optax.apply_updates(params,change), state, objective
    training = r.Window()
    training.set([371],wait=False)
    validation = r.Window()
    validation.shards = {0:r.load_shard(r.VALBANK)}
    validation.keys, validation.counts = [0],[len(validation.shards[0]['length'])]
    tr, dv = r.train_pool_files(0,96), r.val_pool_files(96)
    assert {f.parent.parent.name for f in tr}.isdisjoint(f.parent.parent.name for f in dv)
    training_pool, dev_pool = [r.load_pool(files,threads=1) for files in (tr,dv)]
    rng = np.random.default_rng(784522)
    params,state = parent,optimizer.init(parent)
    losses = []
    for step in range(64):
        b = r.assemble(rng,(4,7)[step%2],8,training,training_pool,label_empty_context=True)
        wave = render(r.to_device(b))
        target = teacher(trained,wave,b['mpe'])[0]
        params,state,value = update(params,state,wave,b['mpe'],target,b['lab'][:,0])
        losses.append(float(value))
    assert np.isfinite(losses).all()
    output = r.OUT/'practical-distillation-64.npz'
    r.tree_save(output,params)
    result = dict(local_updates=64,examples=512,training_shard_sha256=p.native.sha(r.shard_path(371)),
        dev_rir_sha256=p.native.sha(r.VALBANK),parent_sha256=p.native.sha(p.PARENT),
        diagnostic_checkpoint_sha256=p.native.sha(output),loss_by_update=losses,development={})
    for channels in (4,7):
        b = r.assemble(np.random.default_rng(61553+channels),channels,128,validation,dev_pool,label_empty_context=True)
        wave = render(r.to_device(b))
        voiced = b['keep_s'].astype(bool)
        scores = {}
        for name,fn,weights in [('parent',student,parent),('modified',student,params),('public',teacher,trained)]:
            logits = np.concatenate([np.asarray(fn(weights,wave[i:i+8],b['mpe'][i:i+8])[0]) for i in range(0,128,8)])
            labels = np.stack([logits[:,:r.NO_AZ].argmax(1),logits.argmax(1)],1)
            scores[name] = p.G._gate3d_azimuth_metrics(labels[voiced],b['truth'][voiced,0],r.grids()[0])
            scores[name]['silent_correct'] = int((labels[~voiced,1]==r.NO_AZ).sum())
            scores[name]['silent_total'] = int((~voiced).sum())
        result['development'][channels] = scores
    r.write_json(here/'phase-distill.json',result)


if __name__ == '__main__':
    main()
