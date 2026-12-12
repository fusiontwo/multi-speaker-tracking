"""Read immutable NPZ members once inside the pinned local evaluation Store constructor."""
from pathlib import Path
import hashlib
import json
import os
import time
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent


class EvaluationArrays:
    def __getattr__(self, name):
        return getattr(np,name)

    @staticmethod
    def load(path,*args,**kwargs):
        array = np.load(path,*args,**kwargs)
        if Path(path).name not in ('mrir-test.npz','rsl-mono.npz'):
            return array
        with array:
            return {key:array[key] for key in array.files}


def load_store(model_module,split,*,record=True):
    # Change only this module's NumPy lookup during construction. Its original
    # byte-pinned Store code still performs every slice, cast and multiplication.
    start = time.monotonic()
    with patch.object(model_module,'np',EvaluationArrays()):
        store = model_module.Store(split)
    if record:
        receipt = dict(split=split,pid=os.getpid(),seconds=time.monotonic()-start,scenes=len(store.scenes),
                       loader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       native_store_sha256=hashlib.sha256(Path(model_module.__file__).read_bytes()).hexdigest())
        with (HERE/'gemma-evaluation-loader.jsonl').open('a') as stream:
            stream.write(json.dumps(receipt)+'\n')
    return store
