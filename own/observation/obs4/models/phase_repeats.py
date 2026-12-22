"""OFFLINE DIAGNOSTIC. One meeting repeatedly captured. Independent two-seat fit."""
import json
import sys
from pathlib import Path
from time import perf_counter
import hashlib
import numpy as np
import soundfile as sf
from scipy.fft import rfft

from models.phase_a1 import N01, UMA
from inference.physical import pcm

RAW=Path("results/raw")
P=N01.parent/'programs/Bmr031'
F=np.arange(5,64,3)
def segment(qc,slots,program):
    n=qc["capture_frames"]//3840
    ticks=np.arange(n*24)*160+80
    y=[]
    bounds=[]
    keep=np.ones(len(ticks),bool)
    for s in slots:
        p=next(p for p in program["participants"] if p["id"]==s["participant"])
        m0,m1=p["markers_s"]
        rate=(s["end"]["frame"]-s["start"]["frame"])/(m1-m0)
        start=s["start"]["frame"]+(program["content_start_s"]-m0)*rate
        keep&=(ticks>=start)&(ticks<start+rate*program["content_len_s"])
        edges=np.array([[a,b] for a,b,_ in p["segments_s"]])
        j=np.searchsorted(ticks,start+edges*rate)
        on=np.bincount(j[:,0],minlength=len(ticks)+1)-np.bincount(j[:,1],minlength=len(ticks)+1)
        y.append(on[:-1].cumsum()>0)
        bounds.append((rate,m0))
    z=(np.array(y).T&keep[:,None]).reshape(n,24,9)
    sel=(z==z[:,:1]).all((1,2))&(z[:,0].sum(1)==2)
    pos=3840*np.flatnonzero(sel)
    power=np.zeros((len(pos),9))
    for i,(s,(rate,m0)) in enumerate(zip(slots,bounds)):
        with sf.SoundFile(P/(s["participant"]+".flac")) as f:
            span=np.rint(((pos[:,None]+np.array([0,3840])-s["start"]["frame"])/rate+m0)*f.samplerate).astype(int)
            for j in np.flatnonzero(z[sel,0,i]):
                a,b=span[j]
                f.seek(a)
                power[j,i]=np.square(f.read(b-a)).mean()
    ok=(power>0).sum(1)==2
    power=power[ok]
    d,w=np.argsort(-power,axis=1)[:,:2].T
    return pos[ok],d,w,10*np.log10(power.max(1)/power[np.arange(len(w)),w])

def stft(x):
    return rfft(x.reshape(-1,15,256,16)*np.hanning(256).astype("f")[None,None,:,None],axis=2)[:,:,F].transpose(0,2,1,3)

def extract(row,pos,slots):
    cal_start=np.array([s["start"]["frame"]-160 for s in slots])
    sweeps=np.zeros((9,11520,16),dtype="f")
    filled=np.zeros(9,int)
    z=[]
    offset=0
    for data in pcm(row):
        frames=data.reshape(-1,16)
        stop=offset+len(frames)
        for i,s in enumerate(cal_start):
            a,b=max(s,offset),min(s+11520,stop)
            if a<b:
                sweeps[i,a-s:b-s]=frames[a-offset:b-offset]
                filled[i]+=b-a
        indices=pos[(pos>=offset)&(pos<stop)]
        if len(indices):
            z.append(stft(data[(indices-offset)//3840]))
        offset=stop
    assert np.all(filled==11520)
    z=np.concatenate(z)
    assert len(z)==len(pos)
    sweep=stft(sweeps).reshape(9,3,len(F),15,16).transpose(2,0,4,1,3).reshape(len(F),9,16,-1)
    cov=sweep@sweep.conj().swapaxes(2,3)
    cal=np.linalg.eigh(cov)[1][...,-1].transpose(0,2,1)
    return z,cal

def predict(z,h,oracle=None):
    # Project each candidate steering vector off the selected direction before matching.
    energy=np.square(abs(z)).sum(-1,keepdims=True)
    z=z/np.sqrt(energy+1e-12+energy.mean((1,2),keepdims=True)*.001)
    h=h/np.sqrt((abs(h)**2).sum(1,keepdims=True)+1e-9)
    score=np.square(np.abs(z@h.conj())).mean((1,2))
    first=score.argmax(1) if oracle is None else oracle
    score[np.arange(len(z)),first]=-np.inf
    raw=np.stack([first,score.argmax(1)],1)
    a=h[:,:,first].transpose(2,0,1)[...,None]
    orth=h[None]-a*(a.conj()*h[None]).sum(2,keepdims=True)
    denom=np.square(abs(orth)).sum(2)+.04
    gain=(np.square(abs(z@orth.conj())).mean(2)/denom).mean(1)
    gain[np.arange(len(z)),first]=-np.inf
    return raw,np.stack([first,gain.argmax(1)],1)

def run(ep):
    path=N01/'episodes'/ep
    meta=json.loads((path/'episode.json').read_text())
    qc=json.loads((path/'qc.json').read_text())
    prog=json.loads((P/'program.json').read_text())
    assert qc['verdict']=='pass' and not meta['gains'] and meta['program_sha256']==prog['sha256']
    slots=sorted(qc['slots'],key=lambda x:x['slot'])
    pos,d,w,gap=segment(qc,slots,prog)
    files=sorted(path.glob("*.wv"))
    row=dict(paths=list(map(str,files)),samples=qc["capture_frames"])
    z,cal=extract(row,pos,slots)
    az=np.radians([s["start"]["az"] for s in slots])
    src=.30*np.stack([np.cos(az),np.sin(az),np.zeros_like(az)],1)
    tau=(np.linalg.norm(UMA[:,None]-src,axis=2)-.30)/343
    geom=np.exp(-2j*np.pi*16000/256*F[:,None,None]*tau[None]).astype('complex64')
    arrays=dict(pos=pos,d=d,w=w,gap=gap)
    for name,h in [('direction',geom),('calibrated',cal)]:
        out=[]
        for j in range(0,len(z),32):
            chunk=z[j:j+32]
            raw,est=predict(chunk,h)
            oracle=predict(chunk,h,d[j:j+32])[1]
            out.append((raw,est,oracle))
        for mode,pred in zip(('raw','estimated','ORACLE'),map(np.concatenate,zip(*out))):
            arrays[name+'_'+mode]=pred
    if ep=='A1':
        baseline=np.load(RAW/'N01_spatial.npz')
        checks={k:float(np.max(np.abs(arrays[k]-baseline[k]))) for k in ('pos','d','w','gap')}
        for key,ref in [('direction_raw','fixed16_raw'),('direction_estimated','fixed16_null'),('calibrated_estimated','estimated_calibrated'),('direction_ORACLE','ORACLE_direction'),('calibrated_ORACLE','ORACLE_calibrated')]:
            checks[key]=int(np.any(arrays[key]!=baseline[ref],axis=1).sum())
        (RAW/'phase_repeats_check.json').write_text(json.dumps(checks,indent=2)+'\n')
        print('A1 checks',checks,flush=True)
    row.update(stream=meta['play']['stream_sha256'],program=prog['sha256'],sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files])
    (RAW/f'phase_repeats_{ep}.json').write_text(json.dumps(row,indent=2)+'\n')
    np.savez(RAW/f'phase_repeats_{ep}.npz',**arrays)
    print(ep,len(d),{k:round((pred==w[:,None]).any(1).mean(),3) for k,pred in arrays.items() if pred.ndim==2},flush=True)

if __name__=='__main__':
    t=perf_counter()
    for ep in sys.argv[1:] or 'A1 A2 A3 A4 B1 B2 B3 B4'.split():
        if not (RAW/f'phase_repeats_{ep}.npz').exists():
            run(ep)
        print('elapsed',round(perf_counter()-t,2),flush=True)
