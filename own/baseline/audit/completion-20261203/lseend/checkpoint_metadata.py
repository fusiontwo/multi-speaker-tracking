"""Inspect the content schema of the previously authenticated AMI release without loading tensor data."""
from collections import Counter, OrderedDict, defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import struct
import sys
import zipfile

HERE=Path(__file__).resolve().parent
ART=(HERE.parents[2]/'.artifacts').resolve()


def tensor(storage,offset,shape,strides,requires_grad,hooks):
    assert not requires_grad and not hooks and len(shape)==len(strides)
    length=math.prod(shape)
    assert offset>=0 and len(storage)==3 and length<=storage[2]
    return dict(storage=storage[0],device=storage[1],elements=length,shape=list(shape),stride=list(strides))


class Schema(pickle.Unpickler):
    def find_class(self,module,name):
        safe={('collections','defaultdict'):defaultdict,('collections','OrderedDict'):OrderedDict,
              ('__builtin__','float'):float,('torch','FloatStorage'):'fp32',
              ('torch._utils','_rebuild_tensor_v2'):tensor}
        if (module,name) not in safe:
            raise ValueError(f'Unrecognized metadata symbol {module}.{name}')
        return safe[module,name]

    def persistent_load(self,pid):
        tag,dtype,key,device,numel=pid
        assert tag=='storage' and dtype=='fp32' and isinstance(numel,int)
        return key,device,numel


def main(read_counters=False):
    prior=json.loads((HERE/'public-checkpoint.json').read_bytes())
    source=ART/'models/lseend/ami.ckpt'
    assert prior['matches'] and prior['bytes']==source.stat().st_size
    with zipfile.ZipFile(source) as z:
        p,=[path for path in z.namelist() if path.endswith('/data.pkl')]
        prefix=p.removesuffix('data.pkl')
        blob=z.read(p)
        state=Schema(io.BytesIO(blob)).load()
        assert type(state) is defaultdict and state.default_factory is float
        assert all(isinstance(k,str) and k.startswith('model.') and isinstance(v,dict) and 'shape' in v for k,v in state.items())
        member_size={info.filename.removeprefix(prefix+'data/'):info.file_size for info in z.infolist() if info.filename.startswith(prefix+'data/')}
        assert set(member_size)=={v['storage'] for v in state.values()}
        assert all(member_size[v['storage']]>=4*v['elements'] for v in state.values())
        rest=[n.removeprefix(prefix) for n in z.namelist() if not n.startswith(prefix+'data/') and n!=p]
        assert set(rest)<= {'version','byteorder','.data/serialization_id'}
        if read_counters:
            scalars={}
            for key,v in state.items():
                if key.endswith('.num_batches_tracked'):
                    assert v['shape']==[] and member_size[v['storage']]==4
                    value,=struct.unpack('<f',z.read(prefix+'data/'+v['storage']))
                    assert math.isfinite(value) and value>=0
                    scalars[key]=value
            assert len(scalars)==4
    result=dict(prior_file_sha256=prior['local_sha256'],file_bytes=source.stat().st_size,pickle_sha256=hashlib.sha256(blob).hexdigest(),
                pickle_bytes=len(blob),scalar_dtype='float32',storage_device_counts=dict(Counter(v['device'] for v in state.values())),
                checkpoint_tensor_entries=len(state),unique_storages=len(member_size),total_tensor_elements=sum(v['elements'] for v in state.values()),
                input_projection_shape=state['model.enc.encoder.input_projection.linear.weight']['shape'],
                checkpoint_top_level='collections.defaultdict(float) with model.* tensor keys only',
                additional_zip_members=sorted(rest),explicit_training_step=False,explicit_optimizer_state=False,
                explicit_dataset_split=False,explicit_resampler_or_eval_config=False,
                tensors={k:v['shape'] for k,v in state.items()})
    if read_counters:
        result.update(batchnorm_counters=scalars,nonintegral_counters=sum(not x.is_integer() for x in scalars.values()),
                      payload_bytes_read=16)
    p=HERE/'checkpoint-metadata.json' 
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=1)+'\n')
    os.replace(temp,p)
    print({k:v for k,v in result.items() if k in ('checkpoint_tensor_entries','unique_storages','input_projection_shape','total_tensor_elements','storage_device_counts','additional_zip_members')})


if __name__=='__main__':
    main(sys.argv[1:]==['--four-counters'])
