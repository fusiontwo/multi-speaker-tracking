"""Preserve each native inference batch of the four unfinished August recordings."""
import functools
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'completion-20261203/community'))
import august_full as august
from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization

unfinished={'01443','02138','02470','02722'}
signature=hashlib.sha256((august.OUT/'run.json').read_bytes()).hexdigest()
store=august.OUT.parent/'august-resume-batches'
native=SpeakerDiarization.apply

def tensor_bytes(t):
    if not isinstance(t,torch.Tensor) or t.device.type!='cpu':
        raise ValueError('Expected native CPU tensor')
    a=t.detach().contiguous().numpy()
    return a.shape,a.dtype.str,hashlib.sha256(memoryview(a).cast('B')).hexdigest()

def cached(fn,stage,folder):
    index=0
    @functools.wraps(fn)
    def call(*args,**kwargs):
        nonlocal index
        label=f'{stage}-{index:06d}';index+=1
        inputs=[tensor_bytes(t) for t in args]
        named={k:tensor_bytes(v) if v is not None else None for k,v in kwargs.items()}
        inputs=json.loads(json.dumps(dict(args=inputs,kwargs=named,run=signature)))
        data=folder/(label+'.npy')
        receipt=folder/(label+'.json')
        if receipt.exists():
            saved=json.loads(receipt.read_bytes())
            if saved['inputs']!=inputs:raise RuntimeError(f'Changed native inputs at {receipt}')
            output=np.load(data,allow_pickle=False)
            if saved['output']!=hashlib.sha256(output.tobytes()).hexdigest():raise RuntimeError(f'Incomplete batch {data}')
            return output
        if os.environ.get('COMMUNITY_BATCH_READ_ONLY')=='1':
            raise FileNotFoundError(f'Missing previously committed native output {data}')
        output=fn(*args,**kwargs)
        if not isinstance(output,np.ndarray) or output.dtype.hasobject:raise ValueError(f'Unsupported output in {stage}')
        temp=data.with_suffix('.pending')
        with temp.open('wb') as f:
            np.save(f,output,allow_pickle=False);f.flush();os.fsync(f.fileno())
        temp.replace(data)
        august.store(receipt,dict(inputs=inputs,output=hashlib.sha256(output.tobytes()).hexdigest()))
        return output
    return call

@functools.wraps(native)
def apply(self,file,*args,**kwargs):
    uid=file['uri']
    if uid not in unfinished:
        return native(self,file,*args,**kwargs)
    folder=store/uid;folder.mkdir(parents=True,exist_ok=True)
    embed=self._embedding
    emb_call=cached(embed.__call__,'embedding',folder)
    original_call=type(embed).__call__
    def embedding(instance,*values,**named):
        if instance is embed:return emb_call(*values,**named)
        return original_call(instance,*values,**named)
    segment=cached(self._segmentation.infer,'segmentation',folder)
    with patch.object(self._segmentation,'infer',segment), patch.object(type(embed),'__call__',embedding):
        return native(self,file,*args,**kwargs)

def retained_hashes():
    receipt=august.OUT/'run.json'
    bind=august.read(receipt)
    original=august.sha
    graph={Path(august.__file__).resolve():bind['driver'],
           august.HERE/'august-full-registration.md':bind['registration'],
           august.BASE/'recordings.json':bind['manifest'],august.BASE/'protocol/test.uem':bind['uem']}
    code=august.ART/'src/community-benchmark-20250814/src/pyannote/audio'
    graph.update((code/rel,digest) for rel,digest in bind['source'].items())
    graph.update((august.ART/'models/community'/rel,digest) for rel,digest in bind['weights'].items())
    recorded=receipt.stat().st_mtime_ns
    expected={path.absolute():(digest,recorded) for path,digest in graph.items()}
    roster=august.BASE/'recordings.json'
    for row in august.read(roster):
        uid=row['uri']
        if uid in unfinished:
            expected[august.DATA/(uid+'.wav')]=(row['input_sha256'],roster.stat().st_mtime_ns)
            expected[august.BASE/'protocol/truth'/(uid+'.rttm')]=(row['reference_sha256'],roster.stat().st_mtime_ns)
    def sha(path):
        bound=expected.get(path.absolute())
        if bound and max(path.lstat().st_ctime_ns,path.stat().st_ctime_ns)<=bound[1]:
            return bound[0]
        return original(path)
    return sha

if __name__=='__main__':
    with patch.object(SpeakerDiarization,'apply',apply),patch.object(august,'sha',retained_hashes()):
        august.main()
