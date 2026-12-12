import importlib
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent
PARENT=BASE.parents[1]
sys.path.insert(0,str(PARENT))
from shared import (ART,CFG,GATE,HOLD,RELEASE,ROOT,TREE,get_pt,read,sha,dump,put,save_pt,
                    tensor_hash,state_hash,route,targets)
from contextlib import contextmanager
ORIG=PARENT/(PARENT/'submitted').read_text().split()[1]
LOCAL=BASE/'patched'
MODEL='network_TACDeFTAN2.py'
DATA='dataset.py'

def modules():
    # Bind exactly two private modules before importing the release trainer.
    from src import training
    training.__path__.insert(0,str(LOCAL))
    ds=importlib.import_module('src.training.dataset')
    net=importlib.import_module('src.training.network_TACDeFTAN2')
    assert Path(ds.__file__)==LOCAL/DATA and Path(net.__file__)==LOCAL/MODEL
    return ds,net

def dataset(ds,split):
    cfg=read(CFG)
    key,seed=('train_data',230) if split=='gate' else ('val_data',42)
    return ds.LibriSpeechTSEDataset(**cfg[key],random_seed=seed,return_source_components=True)

def render(ds,i):
    from gates import collate
    import torch
    x=ds[i]
    s=dict(batch=collate([x]),images=x['source_components'],cues=torch.stack([ds._get_azim_vector(a) for a in x['metadata']['source_azimuths_deg']]))
    a,b,c=s['images']
    assert torch.equal((a+b)+c,s['batch']['mixture'][0]) and torch.equal(a,s['batch']['target'][0])
    return s

def record(s):
    return dict(mix=tensor_hash(s['batch']['mixture']),images=tensor_hash(s['images']),cues=tensor_hash(s['cues']),
                cue_hashes=[tensor_hash(c) for c in s['cues']],source_hashes=[tensor_hash(w) for w in s['images']],
                geometry=tensor_hash(s['batch']['mic_xyz']),mask=tensor_hash(s['batch']['mic_mask']),
                enrollment=tensor_hash(s['batch']['enrollment']),power=s['images'][:,0].double().square().mean(-1).tolist())
