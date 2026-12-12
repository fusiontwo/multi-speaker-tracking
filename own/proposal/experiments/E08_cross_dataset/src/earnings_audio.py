"""Attribute the physical Earnings-21 replay from waveform features and prior enrolled identities."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.fft import rfft
from common.data_adapters.audio_features import Voice, unit
dst=Path(__file__).resolve().parents[1]/'results'/os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')/'earnings16'
raw=Path(json.loads((dst/'protocol.json').read_text())['raw'])
folder=dst/'features'
folder.mkdir(exist_ok=True)
with (dst/'blind_audio.csv').open() as stream:
    windows=list(csv.DictReader(stream))
references=json.loads((dst/'blind_profiles.json').read_text())
engine=Voice()
pairs=np.triu_indices(16,1)
freq=np.fft.rfftfreq(512,1/16000);band=(freq>=300)&(freq<=3500)
window=np.hanning(512).astype('float32')

def extract(reader,start,end):
    # Stream aligned FFT blocks even for 160 s source turns.
    frames=1+(end-start-512)//256
    assert frames>0
    phat=np.zeros((120,int(band.sum())),dtype=np.complex128)
    for i in range(0,frames,32):
        count=min(32,frames-i)
        reader.seek(start+256*i)
        block=reader.read(512+256*(count-1),dtype='float32')
        lattice=np.lib.stride_tricks.sliding_window_view(block,512,axis=0)[::256]
        spectrum=rfft(lattice*window,axis=-1)[:,:,band]
        cross=spectrum[:,pairs[0]]*spectrum[:,pairs[1]].conj()
        phat+=(cross/np.maximum(abs(cross),1e-12)).sum(axis=0,dtype=np.complex128)
    voice=[];energy=np.zeros(16);reader.seek(start)
    for offset in range(0,end-start,16000):
        block=reader.read(min(16000,end-start-offset),dtype='float32')
        voice.append(block[:,0].copy())
        energy+=np.square(block,dtype='float64').sum(0)
    return engine(np.concatenate(voice)),(phat/frames).astype('complex64'),energy/(end-start)

with sf.SoundFile(raw) as reader:
    assert reader.samplerate==16000 and reader.channels==16
    receipt=dst/'source_pcm_verified.json'
    if not receipt.exists():
        digest=hashlib.sha256()
        for block in reader.blocks(blocksize=8192,dtype='int32'):
            digest.update(block.astype('<i4',copy=False).tobytes())
        claimed=json.loads((dst/'protocol.json').read_text())['original_pcm_sha256']
        assert digest.hexdigest()==claimed
        temporary=receipt.with_suffix('.partial')
        temporary.write_text(json.dumps(dict(pcm_sha256=digest.hexdigest(),frames=len(reader),channels=reader.channels,rate=reader.samplerate,
                                  representation='little-endian interleaved int32 PCM, excludes WAV header'))+'\n')
        temporary.replace(receipt)
    for w in windows:
        path=folder/(w['id']+'.npz')
        if path.exists():continue
        start,end=int(np.ceil(float(w['start'])*16000)),int(np.floor(float(w['end'])*16000))
        voice,phase,energy=extract(reader,start,end)
        tmp=path.with_suffix('.partial')
        with tmp.open('wb') as f:np.savez(f,voice=voice,phase=phase,energy=energy)
        tmp.replace(path)
features={}
for w in windows:
    with np.load(folder/(w['id']+'.npz')) as f:
        features[w['id']]=dict(voice=f['voice'],phase=f['phase'],energy=f['energy'])
masks={}
for k in [2,4,6,8,12,16]:
    masks[k]={'channel index spread':np.rint(np.linspace(0,15,k)).astype(int),
              'first K indices':np.arange(k)}
    for seed in [7,19,31]:
        masks[k][f'random {seed}']=np.sort(np.random.default_rng(seed).permutation(16)[:k])
def classify(target,registry):
    scores={who:float(np.vdot(target,unit(np.mean(vals,axis=0))).real) for who,vals in registry.items()}
    return max(scores,key=scores.get),json.dumps(scores)
records=[]
for q in references:
    target=features[q['id']]
    profile=q['references']
    who,scores=classify(target['voice'],{s:[features[u]['voice'] for u in us] for s,us in profile.items()})
    records.append(dict(panel=q['panel'],id=q['id'],method='ECAPA',k=1,mask='1',accessed=1,prediction=who,scores=scores))
    for k,strategies in masks.items():
        for method,indices in (strategies|{'target energy':np.argsort(-target['energy'])[:k]}).items():
            select=np.isin(pairs[0],indices)&np.isin(pairs[1],indices)
            assert select.sum()==k*(k-1)//2
            def projection(f):
                return unit(f['phase'][select].ravel())
            registry={s:[projection(features[u]) for u in us] for s,us in profile.items()}
            who,scores=classify(projection(target),registry)
            records.append(dict(panel=q['panel'],id=q['id'],method='phase '+method,k=k,mask=' '.join(str(int(i+1)) for i in sorted(indices)),
                                accessed=16 if method=='target energy' else k,prediction=who,scores=scores))
tmp=dst/'audio_predictions.partial'
with tmp.open('w') as stream:
    w=csv.DictWriter(stream,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
tmp.replace(dst/'audio_predictions.csv')
