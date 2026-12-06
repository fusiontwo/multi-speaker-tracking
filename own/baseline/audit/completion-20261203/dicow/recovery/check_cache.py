"""Exercise the actual wrapper's hit path and fail closed on a different request or data."""
import importlib.util
from pathlib import Path
import tempfile
import types
import sys
import os
import json
import torch
import numpy as np

root = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location('wrapper',root/'recipes/dicow_batch_checkpoints.py')
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)

def check(directory, change):
    directory.mkdir()
    os.environ['EXPERIMENT_PATH'] = str(directory)
    w.identity = lambda *_: {'control':'synthetic'}
    class Trainer:
        def prediction_step(self,*args,**kwargs):
            raise AssertionError('unexpected new computation on a cache hit')
    tr = types.ModuleType('utils.trainers')
    tr.CustomTrainer=Trainer
    sys.modules['utils.trainers']=tr
    w.install(directory)
    instance=Trainer()
    instance.args=types.SimpleNamespace(device=torch.device('cpu'))
    instance.model=types.SimpleNamespace(generation_config=types.SimpleNamespace(to_dict=lambda: {}))
    data=directory/'00000.npz'
    np.savez_compressed(data,tokens=np.array([1],dtype='int64'),labels=np.array([2],dtype='int64'))
    inputs={'labels': torch.tensor([2])}
    record=dict(index=0,inputs=w.input_signature(inputs),kwargs={},generation={},ignore_keys=None,prediction_loss_only=False)
    w.write(data.with_suffix('.json'),dict(request=record,sha256=w.sha(data),raw_run=str(directory)))
    if change=='data':
        with data.open('ab') as f:
            f.write(b'x')
    if change=='request':
        inputs['labels']+=1
    try:
        result=instance.prediction_step(instance.model,inputs,False)
    except AssertionError as e:
        assert change and not e.args
    else:
        assert not change and [int(x) for x in result[1:]]==[1,2]
with tempfile.TemporaryDirectory() as d:
    for c in ('','data','request'):
        check(Path(d)/(c or 'unchanged'),c)
print('existing native wrapper: recovery hit, altered input rejected, corrupt payload rejected')
