"""Narrowband SRP-PHAT summed over all 21 microphone pairs."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.fft import rfft

MODALITY = "S"
INPUTS = {"channels"}

def angular(a,b):
    return abs((a-b+180)%360-180)

def circular(angles):
    z = np.exp(1j*np.deg2rad(angles)).mean()
    if abs(z) < 1e-9: raise ValueError("Undefined enrollment circular mean")
    return float(np.rad2deg(np.angle(z))%360), float(abs(z))

class Model:
    def __init__(self,cfg,base,data):
        self.cfg, self.data = cfg, data
        self.fs,self.n,self.hop = cfg["sample_rate"],cfg["nfft"],cfg["hop"]
        theta = np.deg2rad(cfg["channel_degrees"][1:])
        self.xy = np.vstack(([0.,0.],cfg["radius_m"]*np.stack([np.cos(theta),np.sin(theta)],axis=1)))
        self.i,self.j = np.triu_indices(7,1)
        self.grid = np.arange(0,360,cfg["grid_step_deg"])
        direction = np.stack([np.cos(np.deg2rad(self.grid)), np.sin(np.deg2rad(self.grid))],axis=1)
        dt = direction @ (self.xy[self.i]-self.xy[self.j]).T / cfg["speed_m_s"]
        freq = np.fft.rfftfreq(self.n,1/self.fs)
        self.band = (freq>=cfg["band_hz"][0]) & (freq<=cfg["band_hz"][1])
        self.steer = np.exp(-2j*np.pi*dt[:,:,None]*freq[self.band]).astype("complex64").reshape(len(self.grid),-1)
        self.window = np.hanning(self.n).astype("float32")

    def estimate(self,waveform):
        if len(waveform)<self.n:
            waveform = np.pad(waveform,((0,self.n-len(waveform)),(0,0)))
        frames = np.lib.stride_tricks.sliding_window_view(waveform,self.n,axis=0)[::self.hop]
        spectra = rfft(frames*self.window,axis=-1)[:,:,self.band]
        cross = spectra[:,self.i,:]*spectra[:,self.j,:].conj()
        if not np.any(abs(cross)>0): raise ValueError("No cross-spectral energy")
        phat = (cross/np.maximum(abs(cross),1e-12)).mean(axis=0)
        scores = (self.steer @ phat.ravel()).real
        return int(self.grid[np.argmax(scores)])

    def doa(self,r):
        from audio import read
        x = np.column_stack([read(self.data/p,r,self.fs) for p in json.loads(r["channels"])])
        return self.estimate(x)

    def enroll(self,rows):
        profile, details = {}, {}
        for s in sorted({r["speaker"] for r in rows}):
            items={r["utterance_id"]:self.doa(r) for r in rows if r["speaker"]==s}
            mean, resultant = circular(list(items.values()))
            profile[s]=mean
            details[s]={"doa_by_utterance":items, "representative_deg":mean,
                        "resultant_length":resultant,
                        "deviations_deg":[angular(v,mean) for v in items.values()]}
        return profile,details

    def predict(self,r,profile):
        doa=self.doa(r)
        distances={s:angular(doa,v) for s,v in profile.items()}
        return min(distances,key=distances.get),"ok",{"doa_deg":doa,"angular_distance":distances}
