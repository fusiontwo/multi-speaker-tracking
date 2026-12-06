import os
import numpy as np
from pathlib import Path
import jax
import jax.numpy as jnp
from recovery import file_hash, sync_directory


HERE=Path(__file__).resolve().parent
attempt=None
previous=None
events={}
def check(k,params,st,predict,cohorts,scope,beta1,component_probe=None):
    global previous
    if len(events)==2 or k==0 and previous is not None:
        return
    def vector(n,weights):
        return np.concatenate([np.asarray(predict(weights,w[i:min(n,i+128)],geo[i:min(n,i+128)]))
                               for w,geo in cohorts.values() for i in range(0,n,128)])
    small=vector(8,params)
    grid=int(small[0,0])
    if (small==grid).all() and grid<37 and ("first_constant" not in events or grid==23 and "first_plus50" not in events):
        all_values=vector(512,params)
        if (all_values==grid).all():
            assert previous is not None and k>0
            before,old_state=previous
            path=attempt/("step-"+str(k))
            name=str(path.relative_to(HERE))
            path.mkdir()
            preceding=vector(512,before)
            assert preceding.shape==all_values.shape==(1024,2)
            assert not (preceding==grid).all()
            np.savez(path/"class-indices.npz",before=preceding,after=all_values)
            for label,tree in (("before",before),("after",params),("adam-before",old_state),("adam-after",st)):
                leaves,structure=jax.tree_util.tree_flatten_with_path(tree)
                np.savez(path/(label+".npz"),**{jax.tree_util.keystr(key):np.asarray(value) for key,value in leaves})
            spc,dist,mpe,lab=[scope[x] for x in ("spc","dist","mpe","lab")]
            np.savez(path/"last-minibatch.npz",spc=spc,dist=dist,mpe=mpe,lab=lab)
            # Replay the one native, deterministic update without advancing training.
            rp,rs,native_loss=scope["step"](before,old_state,*map(jnp.asarray,(spc,dist,mpe,lab)))
            for actual,expected in zip(jax.tree.leaves((rp,rs)),jax.tree.leaves((params,st)),strict=True):
                np.testing.assert_array_equal(np.asarray(actual),np.asarray(expected))
            del rp,rs
            wave=scope["render"](jnp.asarray(spc),jnp.asarray(dist))
            loss,grad=jax.jit(jax.value_and_grad(scope["loss_fn"]))(before,wave,mpe,lab)
            old_adam,= [s for s in old_state if hasattr(s,"mu")]
            new_adam,= [s for s in st if hasattr(s,"mu")]
            assert int(new_adam.count)==k==1+int(old_adam.count)
            squares=error=0.
            max_abs=0.
            for old,new,g in zip(jax.tree.leaves(old_adam.mu),jax.tree.leaves(new_adam.mu),
                                 jax.tree.leaves(grad),strict=True):
                derived=(np.asarray(new,dtype="f8")-beta1*np.asarray(old,dtype="f8"))/(1-beta1)
                delta=derived-np.asarray(g,dtype="f8")
                squares+=float((derived**2).sum())
                error+=float((delta**2).sum())
                max_abs=max(max_abs,float(np.abs(delta).max()))
            def norms(tree):
                return {jax.tree_util.keystr(key):float(np.linalg.norm(np.asarray(v,dtype="f8")))
                        for key,v in jax.tree_util.tree_flatten_with_path(tree)[0]}
            component_result=None
            if component_probe is not None:
                component_result,classes=component_probe(before,params,lambda p:vector(512,p),preceding,all_values,grid)
                np.savez(path/"component-classes.npz",**classes)
            info=dict(parameter_group_interventions=component_result,step=k,previous_lr=float(scope["sched"](k-1)),loss=float(loss),native_step_loss=float(native_loss),
                      exact_native_model_and_adam_replay=True,first_moment_gradient_relative_l2=(error/max(squares,1e-30))**.5,
                      first_moment_gradient_max_abs=max_abs,direction_class=grid,
                      azimuth_deg=10*grid-180,cohorts=[512,512],grad_norms=norms(grad),
                      update_norms=norms(jax.tree_util.tree_map(lambda a,b:a-b,params,before)),
                      files={p.name:file_hash(p) for p in sorted(path.glob("*.npz"))})
            for witness in info["files"]:
                with (path/witness).open("rb") as stream:
                    os.fsync(stream.fileno())
            import phasecoder_1p5m_retrain_20261202 as release
            release.write_json(path/"event.json",info)
            sync_directory(attempt)
            events.setdefault("first_constant",name)
            if grid==23:events.setdefault("first_plus50",name)
    previous=(params,st)
