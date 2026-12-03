"""Replay selected multichannel audio, check historical mono RIR representation and input windows."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import C, DATA, HERE, rosters, rot, write
import pllm_render as render


def main():
    scenes=rosters('test')
    ref=json.loads((HERE/'encoder.json').read_text())
    z=np.load(DATA/'mrir-test.npz')
    keys=z['keys'].tolist()
    offsets=np.cumsum([0,*z['lens']])
    data=z['data']
    rows={}
    for r in ref['rows']:
        sid=r['id']
        sc=scenes[sid]
        meta,x=render.render(json.dumps(sc),want_mrir=True)
        assert x.shape==(sc['n_samples'],8) and rot.digest(x.tobytes())==r['channels_sha256']
        padded=np.pad(x,((0,C.WIN+C.HOP),(0,0)))
        w=np.stack([padded[i*C.HOP:i*C.HOP+C.WIN] for i in range(r['K'])]+[np.zeros((C.WIN,8),'f4')])
        assert rot.digest(w.tobytes())==r['windows_sha256']
        for j,h in enumerate(meta['mrir']):
            i=keys.index(f'{sid}/{j}')
            scale=np.abs(h).max()
            assert z['scale'][i]==scale and np.array_equal(data[offsets[i]:offsets[i+1]],(h/scale).astype('f2'))
        rows[sid]=dict(samples=len(x),retained_RIRs=len(meta['mrir']),replayed_wave_sha256=rot.digest(x.tobytes()))
    write(HERE/'replay.json',rows)


if __name__=='__main__':
    main()
