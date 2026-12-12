"""Retain the native call tensors and PCM associated with each archived speaker batch."""
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from utils import evaluation
from models.dixtral.modeling_dixtral import DixtralForConditionalGeneration as Model

here = Path(__file__).resolve().parent
out = Path(os.environ['EXPERIMENT_PATH'])
sys.path.insert(0,str(here))
from batch_cache import Batches, digest as content_hash, write as durable_write

binding=json.loads(os.environ['DIXTRAL_REPLAY_BINDING'])
runtime=json.loads((out/'runtime.json').read_bytes())
for field in ('python','code','source_modified','device','inputs','checkpoint','packages','wave_or_mask_transform_sha256'):
    assert runtime[field]==binding['runtime'][field],field
assert binding['cohort'] in ('ami','nsf') and torch.cuda.device_count()==1
assert binding['observer']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
assert binding['cache']==hashlib.sha256((here/'batch_cache.py').read_bytes()).hexdigest()
gpu,=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader,nounits'],text=True).splitlines()
binding['hardware']=dict(gpu=gpu,torch=str(torch.__version__),
                         cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
cache=Batches(here/('batch-cache-'+binding['cohort']),binding,binding['roster'])
origins=[]
original = here / 'observer.py'
expected = json.loads((here/'preflight.json').read_bytes())['observer_sha256']
assert hashlib.sha256(original.read_bytes()).hexdigest() == expected
text = original.read_text()
check = 'assert set(generated)==set(scored) and len(generated)==6'
assert text.count(check) == 1
expected_n = int(os.environ['DIXTRAL_EXPECTED_STREAMS'])
assert expected_n in (4, 6)
original_generate = Model.generate
original_process = evaluation.process_session
calls = []
audio = {}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def saved(path, array):
    pending = path.with_suffix('.pending')
    with pending.open('wb') as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)
    return dict(path=path.name, file_sha256=sha(path), bytes_sha256=hashlib.sha256(array.tobytes()).hexdigest())


def rng_state():
    np_name,state,pos,has_gauss,gauss=np.random.get_state()
    return dict(python=random.getstate(),numpy=[np_name,state.tolist(),pos,has_gauss,gauss],
                cpu=torch.get_rng_state().numpy().tobytes().hex(),
                cuda=torch.cuda.get_rng_state().numpy().tobytes().hex())


def restore_rng(value):
    version,data,gauss=value['python']
    random.setstate((version,tuple(data),gauss))
    name,data,pos,has_gauss,gauss=value['numpy']
    np.random.set_state((name,np.asarray(data,dtype=np.uint32),pos,has_gauss,gauss))
    def byte_state(key):
        return torch.from_numpy(np.frombuffer(bytes.fromhex(value[key]),dtype=np.uint8).copy())
    torch.set_rng_state(byte_state('cpu'))
    torch.cuda.set_rng_state(byte_state('cuda'))


def generate(self, *args, **kwargs):
    tensors = {}
    for name, value in kwargs.items():
        if torch.is_tensor(value):
            cpu = value.detach().contiguous().cpu()
            raw = cpu.reshape(-1).view(torch.uint8).numpy()
            tensors[name] = dict(shape=list(cpu.shape),dtype=str(cpu.dtype),
                                 **saved(out/f'generate-{len(calls):03}-{name}.npy',raw))
    assert 'input_ids' in tensors and 'input_features' in tensors and 'stno_mask' in tensors
    calls.append(tensors)
    assert not args and not self.training and not self.generation_config.do_sample
    owners=[list(k) for k in ns['ctx']['keys']]
    prompt=kwargs['input_ids']
    options={k:v.to_dict() if hasattr(v,'to_dict') else v for k,v in kwargs.items() if not torch.is_tensor(v)}
    request=dict(tensors={k:dict(shape=v['shape'],dtype=v['dtype'],sha256=v['bytes_sha256'],
                                 stride=list(kwargs[k].stride()),device=str(kwargs[k].device)) for k,v in tensors.items()},
                 options=options,model_generation_config=self.generation_config.to_dict(),
                 autocast=torch.is_autocast_enabled(),tf32=torch.backends.cuda.matmul.allow_tf32,
                 cudnn_tf32=torch.backends.cudnn.allow_tf32,deterministic=torch.are_deterministic_algorithms_enabled())
    config_before=content_hash(request['model_generation_config'])
    verified_stateful=False
    def native():
        result=original_generate(self,*args,**kwargs)
        assert result.dtype==torch.int64 and result.device==prompt.device and result.ndim==2
        assert torch.equal(result[:,:prompt.shape[1]],prompt)
        after=rng_state()
        after['config_after']=content_hash(self.generation_config.to_dict())
        after['model_cache']=getattr(self,'_cache',None) is not None
        return result,result.tolist(),after
    def restore(ids,after):
        nonlocal verified_stateful
        if after['config_after']!=config_before or after['model_cache']:
            # Native generation mutated model-level state. Recreate and verify this boundary.
            result,actual_ids,actual_after=native()
            assert actual_ids==ids and content_hash(actual_after)==content_hash(after)
            verified_stateful=True
            return result
        result=torch.tensor(ids,dtype=torch.int64,device=prompt.device)
        assert torch.equal(result[:,:prompt.shape[1]],prompt)
        restore_rng(after)
        return result
    result,origin=cache.resolve(owners,request,rng_state(),native,restore)
    if verified_stateful:
        origin['origin']='native-stateful-verification'
    origins.append(origin)
    return result


def process(tokens, tokenizer, speaker, cut, *args, **kwargs):
    if cut.id not in audio:
        data = cut.load_audio()
        assert data.ndim == 2 and data.shape[1] == cut.num_samples
        audio[cut.id] = dict(start=cut.start, duration=cut.duration, sample_rate=cut.sampling_rate,
                             shape=list(data.shape), dtype=str(data.dtype), **saved(out/f'pcm-{cut.id}.npy',data))
    return original_process(tokens, tokenizer, speaker, cut, *args, **kwargs)


ns = dict(__name__='__main__',__file__=str(original))
with patch.object(Model,'generate',generate), patch.object(evaluation,'process_session',process):
    exec(compile(text.replace(check,check[:-1]+str(expected_n)),str(original),'exec'), ns)
rows = list(map(json.loads,(out/'generated.jsonl').read_bytes().splitlines()))
assert set(audio)=={r['cut'] for r in rows}
assert len(calls)==len({tuple(map(tuple,r['batch'])) for r in rows})
for call in calls:
    assert any(all(n in r['inputs'] and r['inputs'][n]['sha256']==v['bytes_sha256'] for n,v in call.items()) for r in rows)
assert cache.index==len(binding['roster'])==len(origins)
durable_write(out/'observed-inputs.json',dict(calls=calls,audio=audio,native_batches=binding['roster'],origins=origins,
                                             cache_binding=cache.binding,observer_sha256=sha(Path(__file__)),native_observer=expected))
