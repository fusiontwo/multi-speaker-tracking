"""Quiet-probe matched filtering with measured 16-channel transfer templates.

The z threshold is a diagnostic gate calibrated against non-target probes and
background; it is not a claim of certified false-alarm probability in a room.
"""
import numpy as np
import soundfile as sf
from scipy import signal
from common import PREVIOUS

def prepare_template(probe16,device):
    h=np.load(PREVIOUS/'data/measured_transfer.npz')['impulse_responses'][device]
    out=signal.fftconvolve(probe16[:,None],h,axes=0)
    # Late IR estimates contain more calibration noise; retain 96 ms tail.
    return out[:len(probe16)+1536]

def matched_curve(x,template):
    sos=signal.butter(4,[650,4800],fs=16000,btype='bandpass',output='sos')
    x=signal.sosfiltfilt(sos,x,axis=0)
    template=signal.sosfiltfilt(sos,template,axis=0)
    c=signal.fftconvolve(x,template[::-1],mode='valid',axes=0).sum(axis=1)
    scale=np.median(abs(c-np.median(c)))/.67448975+1e-25
    return c/scale

def detect(x,probe16,device,expected,lo=-.1,hi=.45):
    z=matched_curve(x,prepare_template(probe16,device))
    left=max(0,round((expected+lo)*16000));right=min(len(z),round((expected+hi)*16000))
    if right<=left:return dict(present=False,reason='outside recording')
    i=left+int(np.argmax(abs(z[left:right])))
    # Template contains the legacy arbitrary 128-sample reference delay.
    return dict(present=bool(abs(z[i])>=8),matched_z=float(abs(z[i])),
        template_start_s=i/16000,estimated_signal_start_s=i/16000+.008,
        expected_s=expected,threshold=8,
        caveat='Physical transfer estimated earlier at same speaker placement; absolute delay includes capture and DAC chain.')

def verify_probe_events(raw,events,probe_bank,device_for_event):
    x,sr=sf.read(raw,dtype='float32',always_2d=True)
    assert sr==16000 and x.shape[1]==16
    rows=[]
    for e in events:
        d=device_for_event(e);p=probe_bank[e['probe_id']]
        result=detect(x,p,d,e['expected_raw_s'])
        rows.append(dict(**e,detection=result))
    return rows
