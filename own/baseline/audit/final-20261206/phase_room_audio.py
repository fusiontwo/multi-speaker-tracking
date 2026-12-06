"""Controlled transfer from anechoic 4-channel training into the registered clean room simulation."""
import numpy as np
import jax
import jax.numpy as jnp

class RoomAudio:
    def __init__(self,P,fns,elevation_scale=1.,route_auxiliary=False,routed_transfer=False,elevation_ramp=False,distance_ramp=False):
        self.distance_ramp=distance_ramp
        self.elevation_ramp=elevation_ramp
        self.routed_transfer=routed_transfer
        self.P=P
        self.fns=fns
        self.direct_four=[]
        r=P.R
        scope=dict(R=r,jax=jax,jnp=jnp,f=jnp.fft.rfftfreq(r.NFFT,1./r.FS))
        P.native.nested('render',scope)
        self.anechoic=scope['render']
        def loss(params,wave,mpe,lab):
            la,le,ld=fns['eval_wave'](params,wave,mpe,lab)[:3]
            wa,we,wd=r.LOSS_W
            return jnp.mean(wa*la+we*elevation_scale*le+wd*ld)
        self.route_auxiliary=route_auxiliary
        if route_auxiliary:
            def azimuth_loss(params,wave,mpe,lab):
                return r.LOSS_W[0]*jnp.mean(fns['eval_wave'](params,wave,mpe,lab)[0])
            def routed(params,wave,mpe,lab,fraction):
                inputs=(params,wave,mpe,lab)
                value,full=jax.value_and_grad(loss)(*inputs)
                az=jax.grad(azimuth_loss)(*inputs)
                def select(path,all_heads,azimuth):
                    key=jax.tree_util.keystr(path)
                    if 'dense_elevation' in key or 'dense_dist' in key:return all_heads
                    return azimuth + fraction*(all_heads-azimuth)
                return value,jax.tree_util.tree_map_with_path(select,full,az)
            self.grad_wave=jax.jit(routed)
        else:self.grad_wave=jax.jit(jax.value_and_grad(loss))

    def direct(self,b,flat_elevation=False):
        # Both microphones and source below use the exact augmented reference frame of this sampled RIR.
        angles=np.nan_to_num(b['truth'],nan=0.)
        az,el=np.deg2rad(angles[:,:2]).T
        if flat_elevation:el=np.zeros_like(el)
        radius=np.where(b['keep_s']>0,angles[:,2],1.)
        source=radius[:,None]*np.stack((np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)),axis=1)
        dist=np.linalg.norm(source[:,None,:]-b['mics'],axis=-1)
        wave=self.anechoic(jnp.asarray(b['spc']),jnp.asarray(dist,dtype='f4'))
        return wave*jnp.asarray(b['keep_s'])[:,None,None]

    def gradient(self,params,rng,step,micro,win,pool):
        r=self.P.R
        channels=int(rng.integers(3,9))
        aux=np.random.default_rng([147811,step,micro])
        if step<=1000 or (step<=2000 and aux.random()>(step-1000)/1000):channels=4
        b=r.assemble(rng,channels,128,win,pool,None)
        if self.distance_ramp:
            from phase_source_support import source_variant
            # Keep elevation, speaker, angle, geometry and sampler draws intact.
            # Direct paths are rendered again from these physically changed ranges.
            fraction=float(np.clip((step-250)/750.,0.,1.))
            distances=b['truth'][:,2]
            b=source_variant(b,np.clip(distances,1.,3.),fraction,1.)
        if self.elevation_ramp:
            from phase_source_support import source_variant
            fraction=float(np.clip((step-250)/750.,0.,1.))
            b=source_variant(b,b['truth'][:,2],1.,fraction)
        if step>(5500 if self.routed_transfer else 4500):return self.fns['grad_step'](params,r.to_device(b))
        wave=self.direct(b) if step<=4500 else self.fns['wave'](r.to_device(b))
        if 3000<step<=4500:
            reverberant=self.fns['wave'](r.to_device(b))
            selector=jnp.asarray(aux.random(128)<=(step-3000)/1500)[:,None,None]
            wave=jnp.where(selector,reverberant,wave)
        inputs=(params,wave,jnp.asarray(b['mpe']),jnp.asarray(b['lab']))
        if self.route_auxiliary:return self.grad_wave(*inputs,jnp.float32(max(0,step-4500)/1000))
        return self.grad_wave(*inputs)

    def acoustic_probe(self,params):
        r=self.P.R
        win=r.Window()
        win.shards={0:r.load_shard(r.VALBANK)}
        win.keys=[0];win.counts=[len(win.shards[0]['length'])]
        voices=r.load_pool(r.val_pool_files())
        # The development labels, utterance, geometry, dropout and reference frame
        # are shared. Only evaluation inputs are changed in these counterfactuals.
        # Process a microphone count at a time to keep RAM below the native worker budget.
        kinds=('direct','flat_elevation_direct','direct_at_native_rms','reverberant_at_direct_rms')
        hits={kind:[] for kind in kinds}
        for n in range(3,9):
            batches={kind:[] for kind in kinds}
            rng=np.random.default_rng([r.SEED_VAL,n,0])
            for _ in range(r.CFG['val_per_mics']//128):
                b=r.assemble(rng,n,128,win,voices,None)
                direct=self.direct(b)
                if n==4:self.direct_four.append((np.asarray(direct),b['mpe'],b['lab'],b['truth']))
                rms=lambda wave:jnp.sqrt(jnp.mean(wave**2,axis=(1,2),keepdims=True))
                native=self.fns['wave'](r.to_device(b))
                native_rms=rms(native)
                direct_rms=rms(direct)
                gain=native_rms/jnp.maximum(direct_rms,1e-12)
                waves=(direct,self.direct(b,flat_elevation=True),direct*gain,
                       native*direct_rms/jnp.maximum(native_rms,1e-12))
                for kind,wave in zip(kinds,waves):
                    pred=self.fns['eval_wave'](params,wave,jnp.asarray(b['mpe']),jnp.asarray(b['lab']))[4]
                    speech=b['keep_s'].astype(bool)
                    err=r.circ(r.grids()[0][np.asarray(pred)[speech]],b['truth'][speech,0])
                    batches[kind].append(err)
            for kind,parts in batches.items():
                errors=np.concatenate(parts)
                hits[kind].append(dict(channels=n,n=len(errors),hits=int(sum(errors<=10)),mae=float(errors.mean()),
                                       acc10=float(100*np.mean(errors<=10))))
        return {kind:dict(per_C=rows,n=sum(x['n'] for x in rows),
                          acc10=100*sum(x['hits'] for x in rows)/sum(x['n'] for x in rows),
                          mae=sum(x['mae']*x['n'] for x in rows)/sum(x['n'] for x in rows))
                for kind,rows in hits.items()}

    def first_label_groups(self,params,rng_state,win,pool):
        r=self.P.R
        rng=np.random.default_rng()
        rng.bit_generator.state=rng_state
        rng.integers(3,9)
        batch=r.assemble(rng,4,128,win,pool,None)
        wave=self.direct(batch)
        logits=self.fns['eval_wave'](params,wave,batch['mpe'],batch['lab'])
        losses=np.stack([np.asarray(v) for v in logits[:3]],axis=1)
        speech=batch['keep_s'].astype(bool)
        truth=batch['truth'][speech]
        groups={'speech':speech,'no_source':~speech}
        for name,mask in [('within_1_to_3m',(truth[:,2]>=1)&(truth[:,2]<=3)),('outside_1_to_3m',(truth[:,2]<1)|(truth[:,2]>3))]:
            combined=np.zeros_like(speech)
            combined[speech]=mask
            groups[name]=combined
        return dict(heads=['azimuth','elevation','distance'],
                    loss_by_group={k:dict(n=int(v.sum()),mean=losses[v].mean(0).tolist()) for k,v in groups.items() if v.any()},
                    true_elevation_percentiles=np.percentile(truth[:,1],[0,25,50,75,100]).tolist(),
                    true_distance_percentiles=np.percentile(truth[:,2],[0,25,50,75,100]).tolist(),
                    exposure=128,optimizer_updates=0)

    def shared_head_gradients(self,params,rng_state,win,pool):
        r=self.P.R
        rng=np.random.default_rng()
        rng.bit_generator.state=rng_state
        rng.integers(3,9)
        batch=r.assemble(rng,4,128,win,pool,None)
        wave=self.direct(batch)
        def heads(p):
            values=self.fns['eval_wave'](p,wave,jnp.asarray(batch['mpe']),jnp.asarray(batch['lab']))[:3]
            return jnp.stack([jnp.mean(x) for x in values])
        jac=jax.jacrev(heads)(params)
        gram=np.zeros((3,3),dtype=np.float64)
        for path,value in jax.tree_util.tree_flatten_with_path(jac)[0]:
            name=jax.tree_util.keystr(path)
            if any(k in name for k in ('dense_azimuth','dense_elevation','dense_dist')):continue
            block=np.asarray(value,dtype=np.float64).reshape(3,-1)
            gram+=block@block.T
        norms=np.sqrt(np.diag(gram))
        return dict(heads=['azimuth','elevation','distance'],loss=np.asarray(heads(params)).tolist(),
                    shared_gradient_norms=norms.tolist(),shared_gradient_cosines=(gram/np.outer(norms,norms)).tolist(),
                    speech=int(batch['keep_s'].sum()),batch_size=len(batch['keep_s']),optimizer_updates=0)

    def trace_four(self,params,validation):
        # On a restart, regenerate only four-channel counterfactual development waveforms.
        r=self.P.R
        if not self.direct_four:
            win=r.Window()
            win.shards={0:r.load_shard(r.VALBANK)}
            win.keys=[0];win.counts=[len(win.shards[0]['length'])]
            voices=r.load_pool(r.val_pool_files())
            rng=np.random.default_rng([r.SEED_VAL,4,0])
            for _ in range(r.CFG['val_per_mics']//128):
                b=r.assemble(rng,4,128,win,voices,None)
                self.direct_four.append((np.asarray(self.direct(b)),b['mpe'],b['lab'],b['truth']))
        predictions=[]
        for i,(wave,mpe,labels,truth) in enumerate(self.direct_four):
            sl=slice(128*i,128*(i+1))
            assert np.array_equal(labels,validation['lab'][sl])
            assert np.array_equal(mpe,validation['mpe'][sl])
            pred=self.fns['eval_wave'](params,wave,mpe,labels)[4]
            predictions.append(np.asarray(pred))
        pred=np.concatenate(predictions)
        speech=validation['lab'][:,0]!=r.NO_AZ
        err=r.circ(r.grids()[0][pred[speech]],validation['truth'][speech,0])
        hist=np.bincount(pred[speech],minlength=r.NO_AZ)
        return dict(mae=float(err.mean()),acc10=float(100*np.mean(err<=10)),n=len(err),hist=hist.tolist())
