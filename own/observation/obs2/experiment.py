"""A1 matched-window subset experiment. Run with one BLAS thread per worker."""
import itertools
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.io import wavfile

OUT = Path(__file__).resolve().parent
OBS1 = OUT.parent / 'obs1'
sys.path.insert(0, str(OBS1))
import measure as m
sys.path.insert(0, str(m.DEFAULT_NIGHT.parents[1]))
from recover16.qc import POS, R_SPK

D = pd.read_csv(OBS1 / 'pair_windows.csv')
EP = m.DEFAULT_NIGHT / 'episodes/A1'
QC = m.read_json(EP / 'qc.json')
SLOTS = sorted(QC['slots'], key=lambda s: s['slot'])
AZ = np.deg2rad([s['start']['az'] for s in SLOTS])
DIST = cdist(R_SPK * np.c_[np.cos(AZ), np.sin(AZ)], POS)
P = m.PAIRS
LOOK = np.zeros((9,9), int)
LOOK[P[:,0],P[:,1]] = LOOK[P[:,1],P[:,0]] = np.arange(len(P))
TRUTH = LOOK[D.seat_a-1,D.seat_b-1]
PILOT = (1,8)  # opposite corners, one-based 2 and 9
CACHE = OUT / 'cache'
CACHE.mkdir(exist_ok=True)
MICS = np.arange(16)
# Real Hermitian coordinates: all diagonals, upper triangle real and imaginary.
I,J = np.triu_indices(16,1)
L,R = np.r_[MICS,I,I],np.r_[MICS,J,J]


def waves():
    result = []
    for i in range(1,17):
        rate, w = wavfile.read(EP/'unzipped_16channel'/f'A1-mic-{i:02}.wav', mmap=True)
        assert rate == m.FS and w.dtype == np.int32 and len(w)==QC['capture_frames']
        result.append(w)
    return result


def covariance(x):
    z = x.transpose(1,2,0)
    return (z @ z.conj().swapaxes(1,2)) / x.shape[0]


def pack(c):
    return np.concatenate((c[...,MICS,MICS].real,c[...,I,J].real,c[...,I,J].imag),axis=-1)


def cache_features():
    w = waves()
    cal = np.stack([covariance(m.spectrum(w,s['start']['frame']-160,60)) for s in SLOTS])
    np.save(CACHE/'cal.npy',cal)
    path = CACHE/'features.npy'
    if path.exists() and (CACHE/'rms.npy').exists():
        return
    # Contiguous per microphone product, frequency and then window for efficient GEMM.
    n = len(D)
    features = np.empty((256,cal.shape[1],n),np.float64)
    energy = np.empty((n,16))
    for k,t in enumerate(D.end_frame):
        x = m.spectrum(w,t-m.BACK,m.CONTEXT)
        features[:,:,k] = pack(covariance(x)).T
        energy[k] = [np.mean((v[t-m.BACK:t-m.END_GAP].astype(float)/2**31)**2) for v in w]
    np.save(CACHE/'rms.npy',energy)
    np.save(CACHE/'features-tmp.npy',features)
    (CACHE/'features-tmp.npy').replace(path)


def weights(cal, channels):
    c = np.array(channels)
    sub = cal[:,:,c,:][:,:,:,c]
    u = np.linalg.eigh(sub)[1][...,-1].transpose(1,2,0)
    a,b = u[:,:,P[:,0]],u[:,:,P[:,1]]
    dot = (a.conj()*b).sum(axis=1)
    residual = b-a*dot[:,None,:]
    length = np.linalg.norm(residual,axis=1)
    assert length.min()>1e-8
    v = residual/length[:,None,:]
    def projection(vec):
        return vec[:,:,None,:]*vec[:,None,:,:].conj()
    single = projection(u)
    proj = np.concatenate([single,single[:,:,:,P[:,0]]+projection(v)],axis=-1)
    i,j = np.triu_indices(len(c),1)
    diag = np.arange(len(c))
    packed = np.concatenate([proj[:,diag,diag,:].real,2*proj[:,i,j,:].real,2*proj[:,i,j,:].imag],axis=1)
    coords = np.flatnonzero(np.isin(L,c)&np.isin(R,c))
    condition = (1+abs(dot))/length
    return np.ascontiguousarray(packed.transpose(2,1,0).reshape(45,-1)),coords,abs(dot)**2,condition


def compute(channels, verify=False):
    coeff,coords,sim,cond = weights(CAL,channels)
    data = F[coords]
    scores = coeff @ data.reshape(len(coords)*F.shape[1],-1)
    total = data[:len(channels)].sum(axis=(0,1))
    scores /= total
    if verify:
        w = waves()
        c = list(channels)
        x = m.spectrum([w[i] for i in c],D.end_frame.iloc[0]-m.BACK,m.CONTEXT)
        u = np.stack([m.template([w[i] for i in c],s['start']['frame']) for s in SLOTS],axis=2)
        dot = (u[:,:,P[:,0]].conj()*u[:,:,P[:,1]]).sum(axis=1)
        s,j = m.projection_scores(x,u,dot,verify=len(c)>2)
        np.testing.assert_allclose(scores[:,0],np.r_[s,j]/(abs(x)**2).mean(axis=0).sum(),atol=2e-9)
    if len(channels)==2:
        np.testing.assert_allclose(scores[9:],1,atol=1e-8)
    order = np.argsort(-scores[:9],axis=0)
    indiv = LOOK[order[0],order[1]].astype('u1')
    joint = scores[9:].argmax(axis=0).astype('u1')
    ranked = np.partition(scores[9:],-2,axis=0)
    margin = ranked[-1]-ranked[-2]
    if len(channels)==2:
        joint[:] = 255
    diag = [sim.mean(),np.median(cond),np.quantile(cond,.95),cond.max(),
            np.mean(margin<=1e-9),np.median(margin),np.min(1+((1-sim)>1e-14).astype(int))]
    return indiv,joint,margin.astype('f4'),ranked[-1].astype('f4'),diag,sim.mean(axis=0),np.median(cond,axis=0)


def proximity(pair,k,balanced):
    d = DIST[P[pair]]
    if not balanced:
        return tuple(sorted(np.argsort(d.min(axis=0),kind='stable')[:k]))
    chosen = []
    for step in range(k):
        chosen.append(next(x for x in np.argsort(d[step%2],kind='stable') if x not in chosen))
    return tuple(sorted(chosen))


def spread(k):
    selected = [1]
    while len(selected)<k:
        d = cdist(POS,POS[selected]).min(axis=1)
        selected.append(int(d.argmax()))
    return tuple(sorted(selected))


def catalog(k):
    allsets = list(itertools.combinations(range(16),k))
    rng = np.random.default_rng(20261209+k)
    rand = sorted(rng.choice(len(allsets),min(192,len(allsets)),replace=False))
    cs = allsets
    np.savez(OUT/f'catalog-{k}.npz',channels=cs,random=[cs.index(allsets[i]) for i in rand])
    return cs


def init():
    global F,CAL
    F=np.load(CACHE/'features.npy',mmap_mode='r')
    CAL=np.load(CACHE/'cal.npy')


def batch(task):
    k,idx,cs=task
    dest=CACHE/f'k{k}-{idx:04d}.npz'
    if dest.exists():
        with np.load(dest) as z:
            assert np.array_equal(z['channels'],cs)
        return
    rows=[compute(c,verify=idx==0 and j==0) for j,c in enumerate(cs)]
    tmp=dest.with_suffix('.tmp.npz')
    fields=('individual','joint','margin','energy','diag','similarity','condition')
    np.savez_compressed(tmp,channels=cs,**dict(zip(fields,map(np.array,zip(*rows)))))
    tmp.replace(dest)


def run():
    cache_features()
    init()
    ind,joint,*_=compute(tuple(MICS),verify=True)
    assert np.array_equal(ind,LOOK[D.ranked_first-1,D.ranked_second-1])
    assert np.array_equal(joint,LOOK[D.joint_a-1,D.joint_b-1])
    print('Verified full array',sum(ind==TRUTH),sum(joint==TRUTH),len(D),flush=True)
    for k in (16,4,2,3,6,8,12):
        cs=catalog(k)
        tasks=[(k,i,cs[i:i+16]) for i in range(0,len(cs),16)]
        start=time.monotonic()
        with mp.get_context('fork').Pool(4,initializer=init) as pool:
            for i,_ in enumerate(pool.imap_unordered(batch,tasks),1):
                if i%16==0 or i==len(tasks):
                    print(f'K={k} {i}/{len(tasks)} blocks ({len(cs)} subsets), {time.monotonic()-start:.1f}s',flush=True)


if __name__=='__main__':
    run()
