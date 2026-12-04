"""Distant-room-only WOLF attribution with a fixed eight-microphone phase profile."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from scipy.fft import rfft
from scipy.signal import resample_poly
import soundfile as sf
from .audio_features import ROOT, Voice, np, unit

def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def features(row, paths, voice):
    start, end = round(float(row['start'])*48000), round(float(row['end'])*48000)
    blocks = []
    for p in paths:
        with sf.SoundFile(p) as f:
            assert f.samplerate==48000 and f.channels==1 and start<end<=len(f)
            f.seek(start)
            blocks.append(f.read(end-start, dtype='float32'))
    x = resample_poly(np.stack(blocks,axis=1),1,3,axis=0)
    v = voice(x[:,0])
    frames = np.lib.stride_tricks.sliding_window_view(x,512,axis=0)[::256]
    freq = np.fft.rfftfreq(512,1/16000)
    spec = rfft(frames*np.hanning(512),axis=-1)[:,:,(freq>=300)&(freq<=3500)]
    i,j = np.triu_indices(8,1)
    cross = spec[:,i]*spec[:,j].conj()
    phase = (cross/np.maximum(abs(cross),1e-12)).mean(axis=0)
    return v,unit(phase.flatten())

def classify(game, references, blind, output, voice):
    if output.is_file():
        return
    assert all(set(r)=={'id','start','end'} for r in blind)
    assert max(float(r['end']) for r in references)<=min(float(r['start']) for r in blind)
    paths=[ROOT.parents[1]/'wolf-dataset'/game/'audio'/f'{game}_array{i}.wav' for i in range(1,9)]
    refs=defaultdict(list)
    for row in references:
        refs[row['speaker']].append(features(row,paths,voice))
    centers={s:tuple(unit(np.mean(v,axis=0)) for v in zip(*items)) for s,items in refs.items()}
    assert all(len(items)==3 for items in refs.values())
    results=[]
    for row in blind:
        v=features(row,paths,voice)
        pred=dict(id=row['id'])
        for j,name in enumerate(['Acoustic','phase_profile']):
            scores={s:float(np.vdot(pair[j],v[j]).real) for s,pair in centers.items()}
            pred[name],pred[name+'_scores']=max(scores,key=scores.get),json.dumps(scores)
        results.append(pred)
    temp=output.with_suffix('.partial')
    with temp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader();writer.writerows(results)
    temp.replace(output)
