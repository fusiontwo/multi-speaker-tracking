"""Attribute main-take windows from disjoint earlier calibration audio with all ten candidates."""
import csv
import json
import os
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.fft import rfft
from common.data_adapters.audio_features import Voice,unit
root=Path(__file__).resolve().parents[3];rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
dst=Path(__file__).resolve().parents[1]/'results'/rid/'ten_speaker_probe'
previous=next((root/'experiments').glob('E08*/results/'+rid+'/earnings16/features'))
cfg=json.loads((dst/'design.json').read_text())
registration=json.loads((dst/'enrollment.json').read_text());roster=sorted(registration)
with (dst/'blind_audio.csv').open() as f:audio=list(csv.DictReader(f))
engine=Voice();pairs=np.triu_indices(16,1)
freq=np.fft.rfftfreq(512,1/16000);band=(freq>=300)&(freq<=3500);window=np.hanning(512).astype('float32')
def feature(reader,row):
    start=int(np.ceil(float(row['start'])*16000));end=int(np.floor(float(row['end'])*16000))
    reader.seek(start);x=reader.read(end-start,dtype='float32')
    lattice=np.lib.stride_tricks.sliding_window_view(x,512,axis=0)[::256]
    z=rfft(lattice*window,axis=-1)[:,:,band];cross=z[:,pairs[0]]*z[:,pairs[1]].conj()
    phase=(cross/np.maximum(abs(cross),1e-12)).mean(0,dtype=np.complex128).astype('complex64')
    return engine(x[:,0]),phase
with sf.SoundFile(cfg['paths']['prior']) as reader:
    registration_features={r['id']:feature(reader,r) for r in audio if r['recording']=='prior'}
profiles=[registration_features[registration[s]] for s in roster]
masks={k:np.rint(np.linspace(0,15,k)).astype(int) for k in [2,4,6,8,12,16]}
rows=[]
with sf.SoundFile(cfg['paths']['main']) as reader:
    # Verify that the separate implementation extracts the same vectors as the full-take cache.
    q=next(r for r in audio if r['recording']=='main' and .95<=float(r['end'])-float(r['start'])<=1.05)
    voice,phase=feature(reader,q)
    with np.load(previous/(q['id']+'.npz')) as cached:
        assert np.allclose(phase,cached['phase'],rtol=1e-5,atol=1e-6) and np.allclose(voice,cached['voice'],rtol=1e-5,atol=1e-6)
for row in audio:
    if row['recording']!='main':continue
    with np.load(previous/(row['id']+'.npz')) as data:
        v=data['voice'];phase=data['phase']
    def add(method,k,scores):
        rows.append(dict(id=row['id'],method=method,k=k,prediction=roster[np.argmax(scores)],candidates=len(scores),
                         scores=json.dumps(dict(zip(roster,map(float,scores))))))
    add('ECAPA',1,[float(v@p[0]) for p in profiles])
    for k,ch in masks.items():
        mask=np.isin(pairs[0],ch)&np.isin(pairs[1],ch)
        signal=unit(phase[mask].ravel())
        add('phase',k,[np.vdot(signal,unit(p[1][mask].ravel())).real for p in profiles])
temp=dst/'audio_predictions.partial'
with temp.open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
temp.replace(dst/'audio_predictions.csv')
