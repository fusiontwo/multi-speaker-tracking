"""Sparse verifier on eager proposals, with the same fixed/uncertain candidate reservations as the inexpensive arm."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import kaldiio
import numpy as np
import pandas as pd
import soundfile as sf
from common import BASE, HERE, OUT, SCRATCH, CONFIG, cohort, digest, read, save, unit
from active import profiles
from inventory import load_features
from signals import BAND,FS,STEER,stft,expit
from features import kaldi
from verify_spatial import Verifier

BASELINE='immediate_at_defer'


def select(wave,row,b,j,angles):
    xm=np.stack([sf.read(row['files'][i],start=b*FS,frames=FS,dtype='float32')[0] for i in CONFIG['primary_mics']],axis=1)
    z=stft(xm);phase=z/np.maximum(abs(z),1.e-7)
    steered=STEER[:,CONFIG['primary_mics'],:][:,:,angles].conj().transpose(0,2,1)@phase/4
    direction=expit(15*(abs(steered[:,j])**2-abs(steered[:,1-j])**2))[BAND]
    y=stft(wave.T)[BAND]
    power=abs(y)**2
    energies=power.sum(axis=(0,2))
    support=(power*direction[:,None]).sum(axis=(0,2))/np.maximum(energies,1.e-9)
    relative=energies/max(1.e-8,float((abs(z[BAND,0])**2).sum()))
    key=int(np.argmax(support*np.minimum(1.,relative/.06)))
    return key,float(support[key]),float(relative[key])


def collect(stage):
    requests=pd.read_csv(OUT/(stage+'_verification_requests.csv.gz'))
    # One 15 s reservation out of four. No expensive pass on other blocks or on the guarded base.
    requests=requests[(requests.base==BASELINE)&(requests.epoch%4==0)]
    output=[];cold=perf_counter()
    with TemporaryDirectory(dir=SCRATCH) as folder, (Path(folder)/'worker.log').open('w') as log:
        verify=Verifier(folder)
        worker=subprocess.Popen([str(BASE/'.venv-gpu/bin/python'),str(HERE/'code/gpu_stream.py')],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            if worker.stdout.readline()!=b'READY\n':raise RuntimeError('SpatialNet worker did not initialize')
            startup=perf_counter()-cold
            for row in cohort(stage):
                sid=row['session'];req=requests[requests.session==sid]
                if req.empty:continue
                f=load_features(sid);trace=pd.read_csv(OUT/'blind'/stage/(sid+'.csv.gz'))
                events=trace[trace.policy==BASELINE].to_dict('records');prof,_=profiles(events,f);cached={}
                for r in req.itertuples():
                    e=events[r.ix];b,j=r.block,r.branch
                    if r.ix not in cached:
                        tick=perf_counter()
                        worker.stdin.write((json.dumps(dict(block=b,files=row['files']))+'\n').encode());worker.stdin.flush()
                        raw=worker.stdout.read(2*16000*4)
                        if len(raw)!=128000:raise RuntimeError('Incomplete SpatialNet waveform pair')
                        wave=np.frombuffer(raw,dtype='<f4').reshape(2,FS);forward=perf_counter()-tick
                        slot,direction,energy=select(wave,row,b,j,f['angle'][b].astype(int))
                        q=np.clip(np.rint(wave[slot]*32768),-32768,32767).astype('int16')
                        with TemporaryDirectory(dir=folder) as w:
                            work=Path(w)
                            with kaldiio.WriteHelper('ark:'+str(work/'wave')) as writer:writer('q',(FS,q))
                            x=unit(verify.transform@(kaldi(work,verify.net)['q']-verify.mean))
                        p=prof[r.ix];a=p['ac']@x
                        identity=(1-float(a.max()) if len(a) else 2.)/2 if e['action']=='NEW' else (1+float(a[p['keys'].index(e['track'])]))/2
                        agree=(float(p['o'].a@x)+1)/2
                        conf=(.45*identity+.35*agree+.20*direction)*min(1,energy/.04)
                        cached[r.ix]=dict(confidence=conf,energy=energy,direction=direction,stream=slot,
                                          forward_s=forward,seconds=perf_counter()-tick)
                    output.append(dict(session=sid,ix=r.ix,epoch=r.epoch,selection=r.selection,block=b,branch=j,**cached[r.ix]))
        finally:
            worker.stdin.close();rc=worker.wait()
            if rc:raise RuntimeError('Frozen SpatialNet failed, code '+str(rc))
    path=OUT/(stage+'_separator_requests.csv.gz')
    pd.DataFrame(output).to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    save(OUT/(stage+'_separator_receipt.json'),dict(weight='c8171efb401ba7e7f436bb48d392921a28e8bd41c6c8a3ef5fd8178838a50c8c',
        startup_s=startup,unique_completed=len(set((r['session'],r['ix']) for r in output)),requests=digest(path),
        scope='One resident GPU worker; actual seven-channel read and forward, CPU stream selection, Kaldi embedding and gate latency.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);collect(p.parse_args().split)
