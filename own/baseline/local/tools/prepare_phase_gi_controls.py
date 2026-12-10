"""Recover labeled four-microphone waveforms from the PhaseCoder comparison paper's demo."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
REV = 'af865978c783f309fc929f0f2499769a1c5499d5'
folder = ROOT/'data/phase-gi-controls'
with urlopen(f'https://api.github.com/repos/BaekMS/GI-DOAEnet/git/trees/{REV}?recursive=1', timeout=30) as stream:
    tree = json.load(stream)
assert tree['sha']==REV and not tree['truncated']
blobs = {e['path']:e['sha'] for e in tree['tree'] if e['type']=='blob'}
items = []
for i in range(2):
    rel = f'sample_input/4/{i}.pkl'
    src = folder/rel
    if src.is_file():
        raw = src.read_bytes()
    else:
        with urlopen(f'https://raw.githubusercontent.com/BaekMS/GI-DOAEnet/{REV}/{rel}', timeout=30) as stream:
            raw = stream.read()
    assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==blobs[rel]
    src.parent.mkdir(exist_ok=True, parents=True)
    if not src.is_file():
        src.write_bytes(raw)
    data = pd.read_pickle(src)
    assert len(data)==1
    data = data.iloc[0]
    signals = {name:np.asarray(data[name]) for name in ('input_audio','vad','mic_coordinate','spherical_position')}
    assert signals['input_audio'].shape==(4,64000) and signals['mic_coordinate'].shape==(4,3)
    assert signals['vad'].shape==(2,64000) and int(data['n_channel'])==4
    path = folder/f'{i}.npz'
    np.savez_compressed(path,**signals)
    items.append(dict(path=path.name,source=rel,git_blob=blobs[rel],source_sha256=hashlib.sha256(raw).hexdigest(),
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest(),speakers=int(data['n_spk'])))
(folder/'manifest.json').write_text(json.dumps(dict(commit=REV,items=items),indent=2)+'\n')
