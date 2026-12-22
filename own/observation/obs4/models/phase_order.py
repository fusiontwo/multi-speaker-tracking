"""Paired test of MPE order with 9 Bmr031 source excerpts (diagnostics only)."""
import json

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from models.phase import PhaseCoder
from models.phase_a1 import ROOT, UMA


def stimuli():
    pdir = ROOT / "uma16-data-gen/data/programs/Bmr031"
    meta = json.loads((pdir / "program.json").read_text())
    excerpts = []
    for p in meta["participants"]:
        if not (pdir / (p["id"] + ".flac")).is_file():
            continue
        with sf.SoundFile(pdir / (p["id"] + ".flac")) as f:
            assert f.samplerate == 48000
            for lo, hi, lexical in p["segments_s"]:
                if lexical and hi - lo >= .4:
                    f.seek(round((meta["content_start_s"]+(lo+hi)/2-.14)*48000))
                    y = resample_poly(f.read(4480*3),1,3)
                    if y.std() > 0.003:
                        excerpts.append(.04*y/y.std())
                        break
    assert len(excerpts)==9
    angles = np.tile(np.arange(0,360,10),len(excerpts))
    speech = np.repeat(np.array(excerpts),36,axis=0)
    theta = np.radians(angles)
    src = np.stack((np.cos(theta),np.sin(theta),np.zeros_like(theta)),axis=1)
    # Nonlinear 4ch UMA-like square, no center mic. Constant source radius 1m.
    xyz = UMA[[1,7,8,14]]*.8
    dist = np.linalg.norm(src[:,None]-xyz[None],axis=-1)
    phase = -2j*np.pi*np.fft.rfftfreq(speech.shape[1],1/16000)[None,:,None]*(dist[:,None]-1)/343
    data = np.fft.irfft(np.fft.rfft(speech,axis=1)[:,:,None]*np.exp(phase)/dist[:,None],axis=1)
    return data[:,240:-240].astype('float32'), xyz, angles


def stats(prob, gt, step=360/37, origin=0):
    idx = prob.argmax(-1)
    err = np.abs((origin+idx*step-gt+180)%360-180)
    return dict(n=len(gt),abstentions=int((idx==37).sum()),mae=float(err[idx<37].mean()),
                acc10=float(((idx<37)&(err<=10)).mean()),acc15=float(((idx<37)&(err<=15)).mean()))

if __name__ == '__main__':
    x, xyz, gt = stimuli()
    model = PhaseCoder()
    d = dict(gt=gt,xyz=xyz)
    for corrected, name in enumerate(["repeat","tile"]):
        p = np.concatenate([model(x[i:i+6],xyz,corrected)["az"].numpy() for i in range(0,len(x),6)])
        d[name] = p
        print(name, stats(p,gt),stats(p,gt,10,-180))
        print(np.stack((gt[:36],p[:36].argmax(-1)),axis=1).T)
    np.savez("results/raw/phase_order.npz",**d)
