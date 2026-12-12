"""Observe the published VBx call without changing its inputs in the benchmark arm."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.clustering import VBxClustering

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
audio, dest, tree = map(Path, sys.argv[1:4])
forced = int(sys.argv[4])
original = VBxClustering.__call__
pipeline = Pipeline.__call__
observations = []

def observe(model, *args, **kwargs):
    state = {}
    def trace(frame, event, arg):
        if frame.f_code is original.__code__:
            if event == 'return':
                values = frame.f_locals
                for key in ('num_clusters','min_clusters','max_clusters','auto_num_clusters','constrained_assignment'):
                    v = values.get(key)
                    state[key] = str(v) if v is not None else None
                if 'sp' in values:
                    posterior=np.asarray(values['sp'])
                    finite=bool(np.isfinite(posterior).all())
                    state['vbx_mixing_weights']=dict(shape=list(posterior.shape),dtype=str(posterior.dtype),
                        sha256=hashlib.sha256(posterior.tobytes()).hexdigest(),all_finite=finite,
                        total=float(posterior.sum()) if finite else None,
                        minimum=float(posterior.min()) if finite else None,
                        maximum=float(posterior.max()) if finite else None,
                        above_native_cutoff=int(np.count_nonzero(posterior>1e-7)))
                else:
                    state['vbx_mixing_weights']=None
                arr = np.asarray(arg[0])
                state['hard_shape'] = list(arr.shape)
                state['hard_sha256'] = hashlib.sha256(arr.tobytes()).hexdigest()
                state['centroids'] = int(arg[2].shape[0])
            return trace
    def fit(*args, **kw):
        state['kmeans_calls'] += 1
        return kmeans(*args, **kw)
    state['kmeans_calls'] = 0
    state['incoming'] = {k:str(kwargs.get(k)) for k in ('num_clusters','min_clusters','max_clusters')}
    from sklearn.cluster import KMeans
    kmeans = KMeans.fit
    old = sys.gettrace()
    try:
        with patch.object(KMeans, 'fit', fit):
            sys.settrace(trace)
            output = original(model,*args,**kwargs)
    finally:
        sys.settrace(old)
    assert 'hard_sha256' in state
    observations.append(state)
    return output

def predict(*args, **kwargs):
    if forced:
        assert 'num_speakers' not in kwargs
        kwargs['num_speakers'] = forced
    return pipeline(*args, **kwargs)

assert not os.getenv('CUDA_VISIBLE_DEVICES')
entry = ROOT / 'recipes/community_dependency_probe.py'
sys.argv = [str(entry),str(audio),str(dest),'--source-tree',str(tree)]
with patch.object(VBxClustering,'__call__',observe), patch.object(Pipeline,'__call__',predict):
    runpy.run_path(str(entry),run_name='__main__')
assert len(observations)==1
out=dest/'vbx.json'
tmp=out.with_suffix('.pending')
tmp.write_text(json.dumps(dict(forced=forced,observation=observations[0],driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=1)+'\n')
tmp.replace(out)
