"""Direct geometry interventions on a fixed development source stream."""
import inspect
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

def measure(base,scope,state,mics,pool,dest):
    if dest.exists():return
    R=base.R
    # Expose the encoder CLS just before the released two-layer readout.
    src=inspect.getsource(R.forward_logits)
    record='    x = model.dense_1(x[:, 0])'
    assert src.count(record)==1
    src=src.replace(record,'    cls_hidden = x[:, 0]\n'+record).replace('model.dense_elevation(x), x','model.dense_elevation(x), x, cls_hidden')
    space={'MIC_LAYOUT':R.MIC_LAYOUT}
    exec(compile(src,str(Path(R.__file__)), 'exec'),space)
    forward=space['forward_logits']
    @jax.jit
    def outputs(params,wave,coords):
        mod=scope['nnx'].merge(scope['gd'],params,scope['rest'])
        logits,_,_,readout,cls=forward(mod,scope['ut'].get_mag_phase_features(wave,hparams=scope['hp']),coords)
        return logits,readout,cls
    # This stream uses the training-side utterance pool and never selects a checkpoint.
    dry,dist,xyz,labels,truth=base.native.gate._gate3d_source_scene(np.random.default_rng(18605),mics,pool,R.grids())
    wave=np.asarray(scope['render'](dry,dist))
    perm=[2,0,3,1]
    arms=[('normal',wave,xyz),('zero_embedding',wave,np.zeros_like(xyz)),
          ('coordinates_only',wave,xyz[:,perm]),('unrelated_geometry',wave,np.roll(xyz,1,axis=0)),
          ('consistent_channels_coordinates',wave[:,:,perm],xyz[:,perm]),('channels_only',wave[:,:,perm],xyz)]
    results={}
    for k,w,x in arms:
        logits,z,hid=map(np.asarray,outputs(state,w,x))
        pred=logits.argmax(1)
        idx=np.arange(len(truth))
        correct=logits[idx,labels[:,0]]
        wrong=logits.copy()
        wrong[idx,labels[:,0]]=-np.inf
        if k=='normal':
            ref=(logits,z,hid,pred)
        forced=logits[:,:R.NO_AZ].argmax(1)
        angle=R.grids()[0][forced]
        errors=np.abs((angle-truth+180)%360-180)
        results[k]=dict(forced_mae=float(errors.mean()),forced_acc10=float(100*np.mean(errors<=10)),emitted=int((pred!=R.NO_AZ).sum()),embedding_mae=float(np.mean(np.abs(x-xyz))),encoder_cls_mae=float(np.mean(np.abs(ref[2]-hid))),
            readout_mae=float(np.mean(np.abs(ref[1]-z))),logit_mae=float(np.mean(np.abs(ref[0]-logits))),
            max_logit_difference=float(np.max(np.abs(ref[0]-logits))),changed_argmax=int(np.count_nonzero(pred!=ref[3])),
            correct_logit=float(correct.mean()),margin=float(np.mean(correct-wrong.max(1))),
            classes=np.bincount(pred,minlength=logits.shape[1]).tolist())
    # An oracle with the simulated range and noiseless delays bounds physical
    # ambiguity independently of the trained classifier.
    probe_rng=np.random.default_rng(18605)
    assert np.array_equal(probe_rng.uniform(-180,180,len(mics)),truth)
    radii=probe_rng.uniform(1.,3.,len(mics))
    degrees=np.arange(-180,180)
    angles=np.deg2rad(degrees)
    candidates=radii[:,None,None]*np.stack([np.cos(angles),np.sin(angles),np.zeros(len(degrees))],axis=1)
    distances=np.linalg.norm(candidates[:,:,None,:]-mics[:,None,:,:],axis=-1)
    delays=distances-distances.mean(axis=-1,keepdims=True)
    ref_delay=dist-dist.mean(axis=-1,keepdims=True)
    residual=np.mean((delays-ref_delay[:,None,:])**2,axis=-1)
    oracle=degrees[residual.argmin(axis=1)]
    errors=np.abs((oracle-truth+180)%360-180)
    far=np.abs((degrees[None,:]-truth[:,None]+180)%360-180)>=20
    best_far=np.sqrt(np.where(far,residual,np.inf).min(axis=1))*16000./343.
    xy=mics[:,:,:2]-mics[:,:,:2].mean(axis=1,keepdims=True)
    sing=np.linalg.svd(xy,compute_uv=False)
    R.write_json(dest,dict(results=results,n=len(truth),source='controlled development; training utterance pool',
                  ideal_range_known_tdoa_oracle_mae=float(errors.mean()),ideal_range_known_tdoa_acc10=float(np.mean(errors<=10)*100),
                  best_nonlocal_tdoa_residual_samples_percentiles=np.percentile(best_far,[10,50,90]).tolist(),
                  planar_rank_deficient=int((sing[:,1]<1e-8).sum()),planar_condition_median=float(np.median(sing[:,0]/sing[:,1]))))
