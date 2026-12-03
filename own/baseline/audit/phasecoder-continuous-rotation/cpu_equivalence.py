"""Compare the gate3d host generators on the real K4 utterance pool."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu')
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT), str(OUT.parents[1] / 'recipes')]
import jax
import numpy as np
import phasecoder_1p5m_gates_20261202 as gates
from legacy_scene import generator

R = gates.R


class TracedRNG:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def uniform(self, lo, hi, n):
        values = self.rng.uniform(lo, hi, n)
        if lo == 1.0 and hi == 3.0:
            self.ranges = values
        return values

    def __getattr__(self, name):
        return getattr(self.rng, name)


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def main():
    start = time.monotonic()
    assert jax.default_backend() == 'cpu'
    pool = R.load_pool(R.train_pool_files(9, 900))
    assert len(pool) == 900
    grids = R.grids()
    legacy = generator(R, 4, grids)
    angles = np.random.default_rng(4242).uniform(0, 2*np.pi, 4)
    angles[0] = 0.3
    phases = angles[:, None] + 2*np.pi*np.arange(4)[None, :]/4
    bank = .045 * np.stack([np.cos(phases), np.sin(phases), np.zeros_like(phases)], axis=-1)
    old, new, cont = (TracedRNG(1000) for _ in range(3))
    geom = [np.random.default_rng(571) for _ in range(3)]
    batches = []
    for i in range(4):
        ref = legacy(old, 128, pool[:600], bank, geom[0])
        k4 = gates._gate3d_microphones(new, 128, 4, bank, geom[1])
        obs = gates._gate3d_source_scene(new, k4, pool[:600], grids)
        circle = gates._gate3d_microphones(cont, 128, 4, geometry_rng=geom[2], continuous=True)
        fresh = gates._gate3d_source_scene(cont, circle, pool[:600], grids)
        assert all(np.array_equal(a, b) for a,b in zip(ref, obs))
        assert all(np.array_equal(ref[k], fresh[k]) for k in (0,3,4))
        assert old.bit_generator.state == new.bit_generator.state == cont.bit_generator.state
        assert np.array_equal(old.ranges, cont.ranges)
        np.testing.assert_allclose(np.linalg.norm(circle, axis=2), .045, atol=1e-15, rtol=0)
        np.testing.assert_allclose(circle[:, 1, :2], circle[:, 0, [1, 0]] * [-1, 1], atol=1e-15, rtol=0)
        assert not circle[:,:,2].any() and len(np.unique(circle[:,0,0])) == 128
        batches.append(dict(batch=i, k4=[sha(a) for a in ref], continuous=[sha(a) for a in fresh],
                            ranges=sha(cont.ranges), microphone_xyz=sha(circle)))
    a,b = TracedRNG(999), TracedRNG(999)
    te = legacy(a, 512, pool[600:])
    arb = gates._gate3d_microphones(b,512,4)
    paired = TracedRNG(0)
    paired.bit_generator.state = copy.deepcopy(b.bit_generator.state)
    actual = gates._gate3d_source_scene(b,arb,pool[600:],grids)
    circle = gates._gate3d_microphones(None,512,4,geometry_rng=np.random.default_rng(17),continuous=True)
    same = gates._gate3d_source_scene(paired,circle,pool[600:],grids)
    assert all(np.array_equal(x,y) for x,y in zip(te, actual))
    assert all(np.array_equal(te[k], same[k]) for k in (0,3,4))
    assert np.array_equal(a.ranges, paired.ranges)
    assert a.bit_generator.state == b.bit_generator.state == paired.bit_generator.state
    rp = np.random.default_rng(5)
    old_order = np.stack([np.roll(np.arange(4),1+int(rp.integers(3))) for _ in range(512)])
    new_order = (np.arange(4)[None,:] - np.random.default_rng(5).integers(1,4,512)[:,None])%4
    assert np.array_equal(old_order,new_order) and np.all(old_order != np.arange(4))
    m = gates._gate3d_azimuth_metrics(np.array([[0,37],[36,36]]), np.array([179.,-179.]), grids[0])
    assert m['hits10']==2 and m['full_hits10']==1 and m['abstained']==1 and m['full_acc10']==50.
    assert gates._gate3d_azimuth_metrics(np.array([[0,37]]),np.array([0.]),grids[0])['emitted_mae'] is None
    result = dict(passed=True, backend=jax.default_backend(), seconds=time.monotonic()-start, pool_size=len(pool),
                  fields=['dry','mic_distances','mpe','labels','azimuth'], train_batches=batches, batch_size=128,
                  train_common_fields_bitwise=['dry','azimuth','range','labels','source_rng_state'],
                  test_n=512, original_random_arrays=[sha(x) for x in te], heldout_circle=[sha(x) for x in same],
                  test_ranges=sha(a.ranges), test_geometry_order=sha(old_order),
                  recipe_sha256=R.tb.sha256(Path(gates.__file__)), protocol_sha256=R.tb.sha256(OUT/'PROTOCOL.md'))
    R.write_json(OUT/'cpu-equivalence.json',result)
    print('CPU inputs matched: four K4/continuous batches and all 512 legacy random-array examples.', flush=True)


if __name__ == '__main__':
    main()
