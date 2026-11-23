"""Hash checked inputs, model revisions, prompts and committed baseline state."""
import platform
import subprocess
from .common import *

def main():
    manifest=read(ROOT/'protocol.json');weights={}
    for name in ('community1','text'):
        path=MODEL/name
        weights[name]=dict(receipt=read(MODEL/(name+'.receipt.json')),digests={str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file() and '.cache' not in p.parts})
    asr=next((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').iterdir())
    weights['asr']={str(p.name):sha(p) for p in asr.iterdir() if p.is_file()}
    receipt=read('results/metrics/independent_audit/receipt.json')
    weights['spatialnet']=receipt['weights']['SpatialNet'];weights['phasecoder']=receipt['weights']['PhaseCoder']
    save(ROOT/'inputs.json',dict(weights=weights,protocol=sha(ROOT/'protocol.json'),endpoints=sha(ROOT/'endpoints.json'),
        inputs={p:sha(p) for s in manifest['roster'] for p in s['paths']},
        nominal_geometry=sha('results/metrics/phasecoder_probe_all_dev/geometry.json'),
        baseline=manifest['baseline'],python=platform.python_version(),device=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip()))
if __name__=='__main__':main()
