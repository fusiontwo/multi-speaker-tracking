"""Exact generator RNG replay without materializing six million waveforms."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import softmax

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import HERE, ORIGINAL, R, gate, digest


def replay_constant(counts):
    bias = np.zeros(counts.shape[1])
    m = bias.copy()
    v = bias.copy()
    for t, count in enumerate(counts, 1):
        g = softmax(bias) - count/128
        m = .9*m + .1*g
        v = .999*v + .001*g*g
        lr = 1e-4 * min((t-1)/200, 1.)
        bias -= lr*(m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1e-8)+1e-4*bias)
    p = softmax(bias)
    return dict(argmax=int(p.argmax()), probability=p.tolist(), plus50_rank=int(1+(p>p[23]).sum()))


def main():
    started=time.monotonic()
    pool=R.load_pool(R.train_pool_files(9,900), threads=1)
    assert len(pool)==900
    pool=pool[:600]
    limits=[len(x)-R.FRAME+1 for x in pool]
    eq=json.loads((ORIGINAL/'cpu-equivalence.json').read_text())
    rng=np.random.default_rng(1000)
    grid=R.grids()
    batch=np.zeros((48000,38),np.uint8)
    dist=np.zeros(13,dtype=np.int64)
    hits=np.zeros(37,dtype=np.int64)
    checked=[]
    for k in range(48000):
        validate=k in (0,1,2,3,1000,16000,32000,47999)
        if validate:
            ref=deepcopy(rng)
        az=rng.uniform(-180,180,128)
        radius=rng.uniform(1,3,128)
        for _ in range(128):
            rng.integers(0,limits[rng.integers(600)])
        lab=np.column_stack((np.abs(grid[0]-az[:,None]).argmin(1),np.full(128,8),
                             np.abs(grid[2]-radius[:,None]).argmin(1))).astype('i4')
        batch[k]=np.bincount(lab[:,0],minlength=38)
        dist+=np.bincount(lab[:,2],minlength=13)
        hits+=(np.abs((az[:,None]-grid[0]+180)%360-180)<=10).sum(0)
        if validate:
            mics=gate._gate3d_microphones(None,128,4,geometry_rng=np.random.default_rng(571),continuous=True)
            _,_,_,actual,truth=gate._gate3d_source_scene(ref,mics,pool,grid)
            assert np.array_equal(actual,lab) and np.array_equal(az,truth) and rng.bit_generator.state==ref.bit_generator.state
            if k<4:
                assert digest(lab)==eq['train_batches'][k]['continuous'][3]
            checked.append(k)
    assert np.all(batch.sum(1)==128)
    with R.atomic_output(HERE/'train-histograms.npz','wb') as f:
        np.savez_compressed(f,azimuth_by_batch=batch)
    def desc(x):
        return dict(n=int(x.sum()),counts=x.tolist(),mode=int(x.argmax()),plus50_rank=int(1+(x>x[23]).sum()))
    out=dict(train_examples=int(batch.sum()),verified_zero_based_batches=checked,
             azimuth=desc(batch.sum(0)),elevation=[0]*8+[48000*128]+[0]*9,range=dist.tolist(),
             constant_hits10=hits.tolist(),trailing={str(t):desc(batch[-t:].sum(0)) for t in (1,10,100,1000)},
             chronological_bias_adam=replay_constant(batch),reversed_bias_adam=replay_constant(batch[::-1]),
             seconds=time.monotonic()-started)
    R.write_json(HERE/'counts.json',out)
    print('full-stream mode and +50 rank',out['azimuth']['mode'],out['azimuth']['plus50_rank'],flush=True)


if __name__=='__main__':
    main()
