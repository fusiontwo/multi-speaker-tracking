"""List stable USB IDs, or play short identification pulses from one output.

Run with the project's Python after sourcing scripts/env.sh. No speaker or
microphone is moved. --list is read-only; --device-index explicitly selects
the output that will sound. The original mixer controls are restored.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import numpy as np
import soundfile as sf
from aslbench.common import ROOT
from aslbench.hardware_recheck import mixer


def main():
    p=argparse.ArgumentParser();p.add_argument('--list',action='store_true');p.add_argument('--device-index',type=int);a=p.parse_args()
    spec=importlib.util.spec_from_file_location('identify_player',ROOT.parents[1]/'play_10_speakers.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sinks=module.discover_speakers('UACDemo')
    print(json.dumps([dict(index=i,usb_bus=s['properties']['device.bus_path'],alsa_card=s['properties']['alsa.card'],
        schematic_number=None) for i,s in enumerate(sinks)],ensure_ascii=False,indent=2),flush=True)
    if a.device_index is None:return
    if a.list:p.error('Use either --list or --device-index')
    if not 0<=a.device_index<len(sinks):p.error('Device index is outside the listed outputs')
    card=sinks[a.device_index]['properties']['alsa.card'];controls=['PCM Playback Volume','PCM Playback Switch']
    saved={c:mixer(card,c) for c in controls};old=signal.getsignal(signal.SIGTERM)
    def stop(signum,frame):raise InterruptedError('Restoring output controls')
    signal.signal(signal.SIGTERM,stop)
    try:
        subprocess.run(['amixer','-c',card,'sset','PCM','25%','unmute'],check=True,capture_output=True)
        rate=48000;t=np.arange(round(.15*rate))/rate
        pulse=.04*np.sin(2*np.pi*900*t)*np.hanning(len(t))
        wave=np.zeros(round((.5+(a.device_index+1)*.3)*rate),np.float32)
        for i in range(a.device_index+1):
            at=round((.3+i*.3)*rate);wave[at:at+len(pulse)]=pulse
        with tempfile.TemporaryDirectory(prefix='asl-identify-') as folder:
            path=Path(folder)/'pulse.wav';sf.write(path,np.column_stack([wave,wave]),rate,subtype='PCM_16')
            subprocess.run(['aplay','-D','hw:'+card+',0',str(path)],check=True,timeout=10)
    finally:
        for c,v in saved.items():
            if mixer(card,c,v)!=v:raise RuntimeError('Failed to restore output mixer')
        signal.signal(signal.SIGTERM,old)


if __name__=='__main__':main()
