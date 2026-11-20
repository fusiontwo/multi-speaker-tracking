"""Search nominal and fixed-48k clock hypotheses across whole quiet captures."""
import json
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from common import R,dump
from uma16_playback_validator import matched_curve,prepare_template

def main():
    bank=np.load(R/'data/usbfs_pair/probes.npz');prot=json.loads((R/'data/usbfs_pair/protocol.json').read_text());results=[]
    for rate,num,den in [(32000,2,3),(16000,1,3)]:
        label=f'usbfs_pair_{rate//1000}k_acoustic';run=json.loads((R/f'results/{label}/run.json').read_text());x,sr=sf.read(run['raw'],dtype='float32')
        for m in prot['marks']:
            for name,n,d in [('nominal_requested_rate',1,1),('hypothetical_fixed_48k_DAC',num,den)]:
                p=resample_poly(bank[m['key']],n,d);z=matched_curve(x,prepare_template(p,m['device']));i=int(np.argmax(abs(z)))
                results.append(dict(requested_rate=rate,device=m['device'],marker=m['key'],hypothesis=name,global_max_z=float(abs(z[i])),global_peak_s=i/sr+.008))
    dump(R/'results/lower_rate_full_recording_search.json',dict(rows=results,
        limitation='Diagnostic full-recording searches, not an exhaustive distorted-waveform detector. A random global peak does not establish correct waveform/rate. No nominal lower-rate output was validated.'))
    print('global maximum matched scores',[(rate,max(r['global_max_z'] for r in results if r['requested_rate']==rate)) for rate in [32000,16000]])

if __name__=='__main__':main()
