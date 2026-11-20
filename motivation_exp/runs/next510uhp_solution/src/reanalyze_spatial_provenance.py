"""Reuse old recordings to test whether a second open device reradiates code A.

This is supporting array evidence, not a near-speaker microphone measurement.
"""
import json
import numpy as np
import soundfile as sf
from scipy import signal
from common import R,PREVIOUS,dump

def main():
    results=[]
    for label in ['same_0_1','same_1_0','different_0_4']:
        j=json.loads((PREVIOUS/f'results/usb_open_close/{label}/result.json').read_text());x,sr=sf.read(j['raw'],dtype='float64')
        rows=[r for r in j['rows'] if r['event']=='first'];spectra=[]
        for r in rows:
            a=round(r['code']['time']*sr);segment=x[a:a+4096]
            y=np.fft.rfft(segment*signal.windows.tukey(len(segment),.15)[:,None],axis=0);spectra.append(y)
        ref=(abs(spectra[0])**2+abs(spectra[1])**2).sum(axis=1);freq=np.fft.rfftfreq(4096,1/sr)
        keep=(freq>650)&(freq<4500)&(ref>np.percentile(ref[(freq>650)&(freq<4500)],50))
        h=spectra[0][keep];power0=float((abs(h)**2).sum());sub=[]
        for r,y in zip(rows,spectra):
            y=y[keep];cos=abs((h.conj()*y).sum(axis=1))/np.sqrt((abs(h)**2).sum(axis=1)*(abs(y)**2).sum(axis=1)+1e-40)
            sub.append(dict(time=r['expected'],median_spatial_cosine=float(np.median(cos)),relative_power_db=float(10*np.log10((abs(y)**2).sum()/power0))))
        results.append(dict(label=label,rows=sub))
    dump(R/'results/spatial_provenance_reanalysis.json',dict(results=results,
         caveat='Global temporal phase cancels in spatial cosine. Old audio at previous loud volume; no new playback. Uncalibrated room drift and noise remain; this cannot prove literal silence at all other cabinets.'))
    print(results)

if __name__=='__main__':main()
