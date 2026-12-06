"""Check the exact next Adam update and next two RNG streams after a replay restart."""
import json
from pathlib import Path
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import optax

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[3] / "recipes")]
import phasecoder_1p5m_retrain_20261202 as release
import recovery
import observe


def transition_test(root):
    observe.HERE=root
    observe.attempt=root/"event-test"
    observe.attempt.mkdir()
    observe.previous=None
    observe.events={}
    p={"w":jnp.array([0.],dtype=jnp.float32)}
    lr=.01
    tx=optax.adamw(lr,**release.CFG["adamw"])
    st=tx.init(p)
    def loss_fn(weights,wave,geometry,labels):
        return jnp.mean((weights["w"]-wave)**2)
    def render(s,d):
        return s+d
    @jax.jit
    def step(weights,state,s,d,g,l):
        loss,gradient=jax.value_and_grad(loss_fn)(weights,render(s,d),g,l)
        changes,state=tx.update(gradient,state,weights)
        return optax.apply_updates(weights,changes),state,loss
    def predict(weights,wave,xyz):
        cls=jnp.where(weights["w"][0]>0,23,(wave%2)+1)
        return jnp.stack((cls,cls),axis=1)
    cohorts={k:(jnp.arange(512),jnp.zeros(512)) for k in ("circle","arbitrary")}
    s=jnp.ones(1);d=g=l=jnp.zeros(1)
    args=dict(step=step,render=render,loss_fn=loss_fn,sched=lambda _:lr,spc=s,dist=d,mpe=g,lab=l)
    beta=release.CFG["adamw"]["b1"]
    observe.check(0,p,st,predict,cohorts,args,beta)
    updated,moments,_=step(p,st,s,d,g,l)
    observe.check(1,updated,moments,predict,cohorts,args,beta)
    assert observe.events["first_plus50"]==observe.events["first_constant"]
    event=root/observe.events["first_plus50"]
    receipt=json.loads((event/"event.json").read_bytes())
    assert receipt["exact_native_model_and_adam_replay"] and receipt["first_moment_gradient_relative_l2"]<1e-6
    assert all(recovery.file_hash(event/key)==digest for key,digest in receipt["files"].items())
    with np.load(event/"class-indices.npz") as witnesses:
        assert len(np.unique(witnesses["before"]))==2 and np.all(witnesses["after"]==23)


def main():
    assert jax.default_backend() == "cpu"
    tx = optax.adamw(1e-4, **release.CFG["adamw"])
    params = {"w": jnp.array([1., -2., 3.])}
    optimizer = tx.init(params)
    samples, geometry = np.random.default_rng(1000), np.random.default_rng(571)

    @jax.jit
    def update(p, o, x):
        grad = {"w": 2 * x * p["w"]}
        delta, new_state = tx.update(grad, o, p)
        return optax.apply_updates(p, delta), new_state

    def advance(p, o, a, b):
        return update(p, o, jnp.asarray(a.normal(size=3) + b.uniform(size=3), dtype=jnp.float32))

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        attempt = root / "attempt-test"
        attempt.mkdir()
        binding = {"test": "restart"}
        assert recovery.load(root, release, binding, params, optimizer, samples, geometry)[0] == -1
        for _ in range(1000):
            params, optimizer = advance(params, optimizer, samples, geometry)
        seed_history = [{"step": 1000}]
        recovery.save(root, attempt, release, binding, 1000, params, optimizer,
                      samples, geometry, seed_history, {})
        alt_samples, alt_geometry = np.random.default_rng(1), np.random.default_rng(2)
        k, restored, moments, history, events = recovery.load(
            root, release, binding, params, optimizer, alt_samples, alt_geometry)
        assert k == 1000 and seed_history == history and not events
        expected = advance(params, optimizer, samples, geometry)
        resumed = advance(restored, moments, alt_samples, alt_geometry)
        for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(resumed), strict=True):
            np.testing.assert_array_equal(a, b)
        assert alt_samples.bit_generator.state == samples.bit_generator.state
        assert alt_geometry.bit_generator.state == geometry.bit_generator.state
        receipt = json.loads((root / "cursor.json").read_bytes())
        with (root / receipt["state"]).open("ab") as f:
            f.write(b"fault injection in disposable test")
        try:
            recovery.load(root, release, binding, params, optimizer, samples, geometry)
        except AssertionError:
            pass
        else:
            raise AssertionError("corrupt state was accepted")
        transition_test(root)
        print("PASS: exact 1001st AdamW update, both sample streams, corrupt payload rejection and 1024-item transition")


if __name__ == "__main__":
    main()
