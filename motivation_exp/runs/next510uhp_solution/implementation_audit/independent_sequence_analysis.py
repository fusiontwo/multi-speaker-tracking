"""Full-recording, per-microphone code-sequence detection without room templates.

The known one-second code spacing is preserved while searching all start times.
No cross-microphone phase summation, device direction, or expected start window.
Report raw target and deterministic never-transmitted control scores.
"""
import argparse,json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal

def detect(x,refs,sr=16000):
    sos=signal.butter(4,[650,4800],fs=sr,btype='bandpass',output='sos')
    x=signal.sosfiltfilt(sos,x,axis=0)
    curves=[]
    for p in refs:
        p=signal.sosfiltfilt(sos,p)
        c=signal.fftconvolve(x,p[::-1,None],mode='valid',axes=0)
        e=signal.fftconvolve(x*x,np.ones((len(p),1)),mode='valid',axes=0)
        n=c/np.sqrt(np.maximum(e,1e-20)*np.sum(p*p))
        # Maximum per-channel energy allows unknown direction/polarity.
        curves.append(np.max(n*n,axis=1))
    length=min(len(v)-k*sr for k,v in enumerate(curves))
    aligned=np.stack([v[k*sr:k*sr+length] for k,v in enumerate(curves)])
    score=np.sqrt(np.mean(aligned,axis=0))
    i=int(np.argmax(score))
    return dict(score=float(score[i]),first_code_s=i/sr,
                ncc_at_consistent_spacing=np.sqrt(aligned[:,i]).tolist())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);a=ap.parse_args()
    assert (a.folder/'completion.json').exists()
    protocol=json.loads((a.folder/'protocol.json').read_text());bank=np.load(a.folder/'probes.npz')
    rng=np.random.default_rng(5101106)
    # Same-band, same-length decoys. Fixed seed and count; never transmitted.
    noise_sos=signal.butter(4,[700,4500],fs=16000,btype='bandpass',output='sos')
    n=len(bank['A0'])
    decoys=[[signal.sosfilt(noise_sos,rng.normal(size=n))*signal.windows.tukey(n,.2)
             for k in range(3)] for _ in range(8)]
    rows=[]
    for label,assignments in protocol['cases']:
        x,sr=sf.read(a.folder/label/'raw.wav',dtype='float32',always_2d=True)
        targets={key:detect(x,[bank[f'{key}{k}'] for k in range(3)],sr) for key in ['A','B']}
        negatives=[detect(x,d,sr) for d in decoys]
        row=dict(label=label,targets=targets,decoys=negatives,maximum_decoy_score=max(d['score'] for d in negatives),
            silent_channels=np.flatnonzero(np.max(abs(x),axis=0)==0).tolist())
        rows.append(row)
        print(label,[(k,round(v['score'],3),round(v['first_code_s'],3)) for k,v in targets.items()],
            'max_decoy',round(row['maximum_decoy_score'],3),flush=True)
    (a.folder/'sequence_analysis.json').write_text(json.dumps(dict(rows=rows,
        note='Raw scores and controls; no threshold claimed as a calibrated statistical false-positive rate.'),indent=2))

if __name__=='__main__':main()
