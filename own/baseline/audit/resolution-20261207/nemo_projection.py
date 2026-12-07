"""Check whether eliminating the measured output difference restores each downstream update."""
from pathlib import Path
import json
import sys
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'completion-20261203/nemotron'))
import first_chunk

def read(p):
    return json.loads(p.read_bytes())

def main():
    folder=here/'nemo-second'
    original=[np.load(folder/side/'posterior.npy') for side in 'AB']
    results={}
    for mode in ('first','all'):
        paths=[folder/('double-'+mode)/s for s in 'AB']
        traces=[read(p/'trace.json') for p in paths]
        probes=[read(p/'projection.json') for p in paths]
        equal = {k: probes[0][k]==probes[1][k] for k in ('input','weight','bias','result')}
        assert equal['weight'] and equal['bias']
        if equal['input']:
            assert equal['result']
        if mode=='first':
            assert equal['input'] and probes[0]['original']!=probes[1]['original']
        pred=[np.load(p/'posterior.npy') for p in paths]
        for ref,out in zip(original,pred,strict=True):
            np.testing.assert_array_equal(out[:,:24],ref[:,:24])
        changed = [a['name'] for a,b in zip(traces[0]['calls'],traces[1]['calls'],strict=True)
                   if a['output']!=b['output']]
        results[mode]=dict(stages=first_chunk.compare(*traces),projection=probes,equality=equal,
            unequal_module_outputs=len(changed),last_unequal_module=changed[-1] if changed else None,
            unequal_native=int(np.count_nonzero(original[0]!=original[1])),
            unequal_controlled=int(np.count_nonzero(pred[0]!=pred[1])),
            posterior_equal_meetings=int((pred[0]==pred[1]).all(axis=(1,2)).sum()))
    (folder/'projection-comparison.json').write_text(json.dumps(results,indent=1)+'\n')

if __name__=='__main__':main()
