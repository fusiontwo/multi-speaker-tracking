"""Receiver-band and independent-tone checks, preserving original decisions."""
import json
import numpy as np
import soundfile as sf
from scipy import signal
from hardware_validation import R,dump,peak
from usb_stream_isolation_test import tone_measure


def main():
    cfg=np.load(R/'data/calibration/templates.npz')
    sos=signal.butter(4,[500,5800],fs=16000,btype='bandpass',output='sos')
    probes=np.array([signal.sosfiltfilt(sos,p) for p in cfg['probes']])
    comparisons=[]
    for label in ['usb_stream_isolation','legacy_exact','legacy_normalized','rewire02_persistent','rewire03_restored']:
        r=json.loads((R/f'results/{label}/result.json').read_text())
        x,sr=sf.read(r['raw'],dtype='float32',always_2d=True)
        filtered=signal.sosfiltfilt(sos,x,axis=0)
        rows=[]
        for d in range(10):
            if label=='usb_stream_isolation':offset=1.0  # Original metadata recovery caveat.
            elif label.startswith('legacy_'):offset=0.0  # CLI startup included in broad search.
            else:offset=next(t['host_start'] for t in r['timings'] if t['device']==d)
            code=peak(filtered,probes[d],2+1.2*d+offset)
            base_label='rewire02_direct_solo' if label=='rewire02_persistent' and d==6 else f'isolated_{d:02}'
            base=json.loads((R/f'results/hardware/{base_label}.json').read_text())['rows'][d]
            tones=[tone_measure(x,sr,float(cfg['frequencies'][d]+71*k),t+.3*k+offset)
                   for t in [17,20,23] for k in range(2)]
            relative=[float(10*np.log10((a['power']+1e-30)/(b['power']+1e-30))) for a,b in zip(tones,base['tones'])]
            rows.append(dict(device=d,bandlimited_slot_code=code,slot_code_present=code['ncc']>.15,
                             overlap_tones=tones,overlap_tone_relative_db=relative,
                             overlap_tone_present=bool(all(q['snr_db']>10 for q in tones) and min(relative)>-20),reference=base_label))
        comparisons.append(dict(label=label,rows=rows))
        print(label,'slot codes',[z['device'] for z in rows if z['slot_code_present']],
              'simultaneous tones',[z['device'] for z in rows if z['overlap_tone_present']],flush=True)
    dump(R/'results/usb_path_intervention_detector_check.json',dict(comparisons=comparisons,
         method='Added receiver 500..5800 Hz bandpass after relocated source showed poor broadband NCC. Same 0.15 threshold; applied retrospectively to pre-change negative controls as well. Original raw NCC remains available.',
         tone_rule='All six overlapping tone bursts SNR>10 dB and power>reference-20 dB. Relocated cabinet uses new-location solo measurement.',
         limitations='Code and tone share UMA acquisition. No claim of perfect detector sensitivity or literal silence in undetected cabinets.'))


if __name__=='__main__':main()
