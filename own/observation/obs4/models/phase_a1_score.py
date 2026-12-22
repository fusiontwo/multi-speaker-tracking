"""Offline A1 diagnostics. Only the scorer can see metadata or source tracks."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from models.phase_a1 import N01, A1, ROOT
from models.phase_probe import delta

def merge(intervals):
    result=[]
    for a,b in sorted(intervals):
        if b<=a:
            continue
        if result and a<=result[-1][1]:
            result[-1][1]=max(result[-1][1],b)
        else:
            result.append([a,b])
    return np.array(result).reshape(-1,2).T

def labels(ends):
    pdir=ROOT/'uma16-data-gen/data/programs/Bmr031'
    meta=json.loads((pdir/'program.json').read_text())
    qc=json.loads((A1/'qc.json').read_text())
    slots=sorted(qc["slots"],key=lambda r:r["slot"])
    people={p['id']:p for p in meta["participants"]}
    assert np.all(ends<=qc['capture_frames'])
    reference=np.zeros((len(ends),len(slots)),bool)
    touches=reference.copy()
    power=np.zeros(reference.shape,float)
    for i,slot in enumerate(slots):
        p=people[slot["participant"]]
        m0,m1=p["markers_s"]
        fs=(slot["end"]["frame"]-slot["start"]["frame"])/(m1-m0)
        bounds=(ends[:,None]-np.array([4000,0])-slot["start"]["frame"])/fs+m0
        lo,hi=(bounds-meta['content_start_s']).T
        a,b=merge([(x,y) for x,y,_ in p["segments_s"]])
        touches[:,i]=(np.searchsorted(a,hi,side="left")>np.searchsorted(b,lo,side="right"))
        a,b=merge([(x,y) for x,y,l in p["segments_s"] if l])
        if not len(a):
            continue
        k=np.searchsorted(a,lo,side="right")-1
        reference[:,i]=(k>=0)&(hi<=b[k])&(lo>=0)&(hi<=meta["content_len_s"])
        with sf.SoundFile(pdir/(p["id"]+".flac")) as f:
            for j in np.flatnonzero(reference[:,i]):
                start,stop=np.rint(f.samplerate*bounds[j]).astype(int)
                assert 0<=start<stop<=len(f)
                f.seek(int(start))
                power[j,i]=(f.read(int(stop-start))**2).mean()
    stable=(touches==reference).all(-1)
    return reference,stable,power

def score(idx,gt,overlap,weak,solo,step,origin):
    angles=(origin+idx*step)%360
    dist=delta(angles[:,None],gt[None,:])
    valid=idx<37
    out={}
    for key,mask,col in [('solo',solo,0),('dominant',overlap,0),('weak',overlap,1)]:
        err=dist[np.arange(len(idx)),weak[:,col]]
        supported=mask&valid
        out[key]=dict(n=int(mask.sum()),returned=int(supported.sum()),
                      mae_returned=float(err[supported].mean()),
                      acc10=float((valid&(err<=10))[mask].mean()),
                      acc15=float((valid&(err<=15))[mask].mean()))
    return out

def main(four=False):
    stem='results/raw/phase_A1'+('_4' if four else '')
    if four:
        with np.load('results/raw/array_N01.npz') as d:
            idx=d['az'].argmax(-1)
            ends=np.arange(1,len(idx)+1)*3840
            keep=(ends>=4000)&(ends<=json.loads((A1/'qc.json').read_text())['capture_frames'])
            idx,ends=idx[keep],ends[keep]
        timing=None
    else:
        with np.load('results/raw/phase_A1.npz') as d:
            idx=d["az"].argmax(-1)
            ends=d["ends"]
            timing=d["inference_ms"]
    act,stable,power=labels(ends)
    rank=np.argsort(-np.where(act,power,-1),axis=1)
    s=stable&(act.sum(1)==1)
    ov=stable&(act.sum(1)==2)&((power>0).sum(1)==2)
    nominal=(95-36*np.arange(9))%360
    probe=json.loads((N01/'probe-1/probe.json').read_text())["slot_az"]
    sweep=np.array([probe[f"S{i+1:02d}"] for i in range(9)])
    assert np.all(delta(nominal,sweep)<=15)
    report=dict(frames=len(ends),seconds=float(ends[-1]/16000),p50_p95_p99_ms=None if four else np.percentile(timing,[50,95,99]).tolist(),
                rtf=None if four else float(timing.sum()/1000/(ends[-1]/16000)),nominal=nominal.tolist(),sweep=sweep.tolist(),
                dropped_two_silent=int((stable&(act.sum(1)==2)&~ov).sum()))
    for ref,gt in [('nominal',nominal),('sweep',sweep)]:
        for label,step,origin in [('signed',10,-180),('colab',360/37,0)]:
            report[f"{ref}_{label}"]=score(idx,gt,ov,rank,s,step,origin)
        common=(ends%15360==0)
        report[f"{ref}_paired_signed"]=score(idx,gt,ov&common,rank,s&common,10,-180)
    np.savez(stem+"_reference.npz",ends=ends,active=act,stable=stable,power=power,nominal=nominal,sweep=sweep)
    Path(stem+'_stats.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)

if __name__=='__main__':
    import sys
    main('--four' in sys.argv)
