import importlib.metadata
import json
import subprocess
from pathlib import Path
from .common import ROOT, dump, provenance

COMMANDS = {
    'system':['uname','-a'], 'cpu':['lscpu'], 'ram':['free','-b'],
    'disk':['df','-B1',str(ROOT)], 'gpu':['nvidia-smi'], 'usb':['lsusb','-t'],
    'capture':['arecord','-l'], 'playback':['aplay','-l'],
    'mixer':['amixer','-c','UMA16v2','contents'],
    'sources':['pactl','--format=json','list','sources'],
    'sinks':['pactl','--format=json','list','sinks'],
}

def main():
    out = provenance({'experiment':'AUDIT-001'})
    for name, cmd in COMMANDS.items():
        p = subprocess.run(cmd,capture_output=True,text=True,timeout=20)
        out[name] = dict(command=cmd,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
    out['alsa_streams']={str(p):p.read_text() for p in Path('/proc/asound').glob('card*/stream0')}
    out['packages']={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    dump(ROOT/'results/audit/environment.json', out)
    print('Saved results/audit/environment.json')

if __name__ == '__main__': main()
