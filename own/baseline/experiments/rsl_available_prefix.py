"""Run the fixed PhaseCoder protocol on checksum-verified audio already recovered from the release."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from evaluation.io import digest
from experiments import rsl_test_localization as native
from experiments.rsl_recovered_test import evaluate
from scripts.serial_experiments import save


def main():
    root=native.ROOT
    folder=root/'recovered_first60';folder.mkdir(exist_ok=True)
    base=native.RELEASE
    journal=base/'members.jsonl'
    if not journal.exists():journal=base/'members.recovery.jsonl.partial'
    names=[]
    with journal.open() as handle:
        for l in handle:
            if not l.endswith('\n'):break
            z=json.loads(l)
            if 'test_data' in Path(z['path']).parts and z['path'].lower().endswith('.wav'):
                names.append(z)
                if len(names)==60:break
    if len(names)!=60 or len({r['path'] for r in names})!=60:raise ValueError('Waiting for 60 unique complete publisher WAVs')
    sys.path.insert(0,str(Path('vendor/phasecoder').resolve()))
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    from phasecoder_jax import phasecoder_model
    layout=json.loads((native.GEOM/'protocol.json').read_text());source=json.loads((native.GEOM/'summary.json').read_text())
    if not source['ordering_accepted'] or source['labels_by_wav']!=[1,2,3,4]:raise ValueError('Unverified geometry')
    model,count=load_published_ocdbt('vendor/phasecoder/checkpoints/v1')
    if count!=95:raise ValueError('Incomplete official checkpoint')
    coords=phasecoder_model.arbitrary_mic_geometry_embeddings(np.asarray(layout['physical_xyz_m'],dtype='float32'))
    receipts={};before=0;t=time.perf_counter()
    for row in names:
        key=Path(row['path']).stem;p=root/key/'complete.json';before+=int(p.exists())
        evaluate(row,model,coords)
        info=json.loads(p.read_text())
        if info['input_sha256']!=row['sha256'] or info['protocol_sha256']!=digest(root/'protocol.json'):raise ValueError('Changed source inference')
        for mode in info['outputs']:
            if digest(root/key/(mode['mode']+'.npz'))!=mode['sha256']:raise ValueError('Changed official head probabilities')
        receipts[key]=digest(p)
        if len(receipts)%10==0:print('verified',len(receipts),flush=True)
    save(folder/'completion.json',dict(receipts=receipts,reused=before,recordings=len(names),stage_elapsed_s=time.perf_counter()-t,
         protocol_sha256=digest(root/'protocol.json'),selection='First 60 verified evaluation WAVs in original TAR order. Repeated model outputs are verified against native full-directory receipts. The final inventory and whole-file release checksum are a separate milestone.'))


if __name__=='__main__':main()
