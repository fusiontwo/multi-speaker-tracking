"""Recording-side geometry cross-check, using only enrollment intervals and unlabeled pair delays."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf
from build import ROOT, M, write_csv

def residuals(x,xy):
    n=512; fs=16000; up=16
    if len(x)<n:x=np.pad(x,((0,n-len(x)),(0,0)))
    frames=np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[::256]
    spectra=np.fft.rfft(frames*np.hanning(n),axis=-1)
    i,j=np.triu_indices(7,1)
    cross=spectra[:,i]*spectra[:,j].conj()
    phat=(cross/np.maximum(abs(cross),1e-12)).mean(axis=0)
    freq=np.fft.rfftfreq(n,1/fs)
    phat[:,(freq<300)|(freq>3500)]=0
    corr=np.fft.irfft(phat,n=n*up,axis=-1)
    lag=np.arange(-8*up,8*up+1)
    delay=lag[np.argmax(corr[:,lag],axis=1)]/up
    # Fit an unconstrained horizontal slowness, identical two DOF for both maps.
    def rms(coords):
        matrix=coords[i]-coords[j]
        fit=matrix@np.linalg.lstsq(matrix,delay,rcond=None)[0]
        return float(np.mean((fit-delay)**2)**.5)
    return rms(xy),rms(xy[[3,1,5,0,4,2,6]])

def main():
    with (M/"S/enrollment.csv").open() as f: rows=list(csv.DictReader(f))
    angles=np.deg2rad(np.arange(0,360,60))
    xy=.0425*np.vstack(([0,0],np.stack([np.cos(angles),np.sin(angles)],axis=1)))
    results=defaultdict(list)
    for r in rows:
        audio=[]
        for p in json.loads(r["channels"]):
            with sf.SoundFile(ROOT/"data"/p) as f:
                assert f.channels==1 and f.samplerate==16000
                a=round(float(r["start_time"])*16000);b=round(float(r["end_time"])*16000)
                f.seek(a); audio.append(f.read(b-a,dtype="float32"))
        results[r["meeting_id"]].append(residuals(np.column_stack(audio),xy))
    report=[]
    for mid,pairs in results.items():
        nominal,permuted=np.median(pairs,axis=0)
        report.append(dict(meeting_id=mid,n_enrollment=len(pairs),rms_nominal_samples=nominal,
                      rms_permuted_samples=permuted,nominal_lower=int(nominal<permuted)))
    write_csv(ROOT/"reports/array_check.csv",report)
    print("Lower median residual with published ordering:",sum(r["nominal_lower"] for r in report),"/",len(report))
if __name__=="__main__":main()
