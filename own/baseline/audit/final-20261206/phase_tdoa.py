"""Measure waveform-derived bearing identifiability in the same clean room development inputs."""
from pathlib import Path
import itertools
import sys
import time
import numpy as np

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
import phase as P
from phase_room_audio import RoomAudio

def directions(wave,mics,fs):
    # irfft(X_i * conj(X_j)) peaks at the propagation delay of i minus j.
    # In the far field (m_j-m_i) dot u equals that difference times sound speed.
    pairs=np.array(list(itertools.combinations(range(mics.shape[1]),2)))
    i,j=pairs.T
    basis=mics[:,j]-mics[:,i]
    lags=[]
    F=np.fft.rfft(wave,n=8192,axis=1)
    for left,right in pairs:
        cp=F[:,:,left]*F[:,:,right].conj()
        phat=cp/np.maximum(abs(cp),1e-12)
        corr=np.fft.irfft(phat,n=8192,axis=1)
        allowed=np.linalg.norm(mics[:,right]-mics[:,left],axis=1)*fs/343.
        limit=int(np.ceil(allowed.max()))
        samples=np.arange(-limit,limit+1)
        nearest=corr[:,samples]
        peaks=np.argmax(np.where(abs(samples[None,:])<=np.ceil(allowed[:,None]),nearest,-np.inf),axis=1)
        lag=samples[peaks];rows=np.arange(len(wave))
        l,c,r=(corr[rows,(lag+off)%8192] for off in (-1,0,1))
        denominator=l-2*c+r
        delta=np.divide(.5*(l-r),denominator,out=np.zeros_like(c),where=abs(denominator)>1e-10)
        lags.append(lag+np.clip(delta,-.5,.5))
    delays=np.stack(lags,axis=1)*343./fs
    uu,ss,vh=np.linalg.svd(basis,full_matrices=False)
    # Three noncollinear microphones span a plane. Direction normal to that
    # plane admits two signs when distances are approximated in the far field.
    rank=2 if mics.shape[1]==3 else 3
    vec=np.einsum('bij,bi->bj',vh[:,:rank],np.einsum('bji,bj->bi',uu[:,:,:rank],delays)/ss[:,:rank])
    def az(v):return np.rad2deg(np.arctan2(v[:,1],v[:,0]))
    if rank==2:
        normal=vh[:,-1]
        component=np.sqrt(np.maximum(0,1-np.sum(vec*vec,axis=1)))
        return az(vec+component[:,None]*normal),az(vec-component[:,None]*normal),ss[:,-2]/ss[:,0]
    return az(vec),None,ss[:,-1]/ss[:,0]

def run():
    path=P.OUT/'array-frame/physical-development.json'
    if path.exists():return
    start=time.time();R=P.R
    s,_=P.native.setup();f=R.make_fns(s['gd'],s['rest'],s['hp'],s['ut'])
    room=RoomAudio(P,f)
    win=R.Window();win.shards={0:R.load_shard(R.VALBANK)}
    win.keys=[0];win.counts=[len(win.shards[0]['length'])]
    voices=R.load_pool(R.val_pool_files())
    init=time.time()-start
    start=time.time()
    rows={};examples=[]
    for channels in range(3,9):
        rng=np.random.default_rng([R.SEED_VAL,channels,0])
        for batch in range(R.CFG['val_per_mics']//128):
            b=R.assemble(rng,channels,128,win,voices,None)
            valid=b['keep_s'].astype(bool)
            for name,w in [('direct',room.direct(b)),('room',f['wave'](R.to_device(b)))]:
                wave=np.asarray(w)
                for i in range(0,128,16):
                    sl=slice(i,i+16)
                    pred,other,sv=directions(wave[sl],b['mics'][sl],R.FS)
                    for k in np.flatnonzero(valid[sl]):
                        idx=i+k;truth=float(b['truth'][idx,0])
                        error=float(R.circ(pred[k],truth))
                        other_error=None if other is None else float(R.circ(other[k],truth))
                        examples.append(dict(acoustics=name,channels=channels,idx=int(batch*128+idx),az=truth,
                            az1=float(pred[k]),az2=None if other is None else float(other[k]),error=error,
                            mirror_min_error=min(error,other_error) if other is not None else None,
                            positive_singular_ratio=float(sv[k]),wave_rms=float(np.sqrt(np.mean(wave[idx]**2)))))
    def stats(errors):
        x=np.array(errors)
        return dict(n=len(x),mae=float(x.mean()),hits=int((x<=10).sum()),acc10=float(100*(x<=10).mean()))
    for name in ('direct','room'):
        for channels in range(3,9):
            group=[r for r in examples if r['channels']==channels and r['acoustics']==name]
            item=dict(zero_wave=sum(v['wave_rms']==0 for v in group))
            if channels==3:item['oracle_two_solution']=stats([r['mirror_min_error'] for r in group])
            else:
                item['one_solution']=stats([r['error'] for r in group])
                ordered=sorted(group,key=lambda r:r['positive_singular_ratio'])
                n=len(ordered)//4
                item['least_conditioned_quarter']=stats([r['error'] for r in ordered[:n]])
                item['best_conditioned_quarter']=stats([r['error'] for r in ordered[-n:]])
            rows[f'{name}/{channels}']=item
    R.write_json(path.with_name('physical-directions.json'),examples)
    R.write_json(path,dict(conditions=rows,scoring='no tuning; zero-wave speech-labelled rows retained; three-mic pair has an oracle lower error only',initialization_seconds=init,inference_evaluation_seconds=time.time()-start,updates=0))
if __name__=='__main__':run()
