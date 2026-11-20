"""Optional near-cabinet listening test; synthetic labels are calibration only.

Default prepares files without playback. --concurrent records the UMA while
the original player repeats each cabinet's number for 40 seconds. Human
observations must be supplied by a person; this program never fabricates them.
"""
import argparse
import concurrent.futures as cf
import ctypes as ct
import ctypes.util
import json
import subprocess

import numpy as np
import soundfile as sf
from scipy import signal

from hardware_validation import B,R,discover,dump,hw


def prepare():
    out=R/'data/cabinet_listen'
    out.mkdir(exist_ok=True)
    if (out/'manifest.json').exists():return out
    lib=ct.CDLL(ctypes.util.find_library('espeak-ng'))
    lib.espeak_Initialize.argtypes=[ct.c_int,ct.c_int,ct.c_char_p,ct.c_int]
    sr=lib.espeak_Initialize(1,0,None,0)
    if sr<=0:raise RuntimeError('espeak initialization failed')
    chunks=[]
    callback_type=ct.CFUNCTYPE(ct.c_int,ct.POINTER(ct.c_short),ct.c_int,ct.c_void_p)
    def on_audio(ptr,n,events):
        if ptr and n:chunks.append(np.ctypeslib.as_array(ptr,shape=(n,)).copy())
        return 0
    callback=callback_type(on_audio)
    lib.espeak_SetSynthCallback.argtypes=[callback_type]
    lib.espeak_SetSynthCallback(callback)
    lib.espeak_SetVoiceByName.argtypes=[ct.c_char_p]
    lib.espeak_SetVoiceByName(b'en-us')
    lib.espeak_Synth.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_uint,ct.c_int,ct.c_uint,ct.c_uint,ct.POINTER(ct.c_uint),ct.c_void_p]
    names=['one','two','three','four','five','six','seven','eight','nine','ten'];rows=[]
    for d,name in enumerate(names):
        chunks.clear();text=f'Speaker number {name}.'.encode()+b'\0';buf=ct.create_string_buffer(text)
        result=lib.espeak_Synth(buf,len(text),0,0,0,1,None,None)
        lib.espeak_Synchronize()
        if result or not chunks:raise RuntimeError('speech label synthesis failed')
        voice=np.concatenate(chunks).astype(np.float32)/32768
        voice=signal.resample_poly(voice,48000,sr)
        voice*=.18/(np.max(abs(voice))+1e-12)
        wave=np.zeros(40*48000,np.float32)
        for t in range(2,38,4):
            n=min(len(voice),3*48000);wave[t*48000:t*48000+n]=voice[:n]
        path=out/f'speaker_{d+1:02}.wav'
        sf.write(path,np.repeat(wave[:,None],2,axis=1),48000,subtype='PCM_16')
        rows.append(dict(spoken_number=d+1,diagnostic_index=d,file=str(path),label=f'Speaker number {name}'))
    lib.espeak_Terminate()
    dump(out/'manifest.json',dict(scenario='synthetic spoken identification labels, not distinct human speakers',rows=rows,source_peak=.18,seconds=40))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--concurrent',action='store_true');a=p.parse_args()
    out=prepare()
    if not a.concurrent:
        print('Prepared only; no sound emitted:',out);return
    result=R/'results/cabinet_listen'
    if result.exists():raise RuntimeError('Refusing to overwrite previous listening session')
    result.mkdir()
    dump(result/'devices.json',discover())
    command=['python3',str(B.parent/'play_10_speakers.py'),'--audio-dir',str(out),'--speaker-volume','100']
    pool=cf.ThreadPoolExecutor(1);jobs=[]
    def run():
        p=subprocess.run(command,capture_output=True,text=True,timeout=50)
        return dict(command=command,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
    def begin():jobs.append(pool.submit(run))
    try:
        raw=hw.record('cabinet_listen',45,begin);playback=jobs[0].result()
    finally:pool.shutdown(wait=True)
    dump(result/'run.json',dict(raw=str(raw),playback=playback,human_observations=None,
         caveat='A person must check which physical cabinet produces its own spoken label. Nearby speakers may be audible at a silent cabinet.'))


if __name__=='__main__':main()
