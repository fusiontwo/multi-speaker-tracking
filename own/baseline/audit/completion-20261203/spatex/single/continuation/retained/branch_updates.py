"""Read the registered fixed-4 direction tensors and Adam moments without loading the network."""
from array import array
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import struct
import sys
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
ART=(ROOT/'.artifacts').resolve()
PARENT=ART/'outputs/spatex-fixed4-retrain-20261202/run/1.pt'
PARENT_SHA='35e6745b525d733f2cb791e4a48bdc78d66f94641e1d1fbc0cbfe5e6283ddbb6'


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


@dataclass
class Tensor:
    storage: tuple
    offset: int
    shape: tuple
    strides: tuple


def tensor(storage,offset,shape,strides,requires_grad,hooks):
    assert not requires_grad and not hooks and len(shape)==len(strides)
    return Tensor(storage,offset,shape,strides)


class IgnoredRNG:
    def __init__(self,*args):
        pass

    def __setstate__(self,state):
        pass


def encode(text,codec):
    assert codec=='latin1'
    return text.encode(codec)


class Index(pickle.Unpickler):
    def find_class(self,module,name):
        known={('torch._utils','_rebuild_tensor_v2'):tensor,('collections','OrderedDict'):OrderedDict,
               ('numpy.core.multiarray','_reconstruct'):IgnoredRNG,('numpy','dtype'):IgnoredRNG,
               ('numpy','ndarray'):IgnoredRNG,('_codecs','encode'):encode}
        if module=='torch' and name in ('FloatStorage','LongStorage','ByteStorage'):
            return name
        return known[module,name]

    def persistent_load(self,pid):
        kind,dtype,key,device,size=pid
        assert kind=='storage' and type(size) is int
        return dtype,key,device,size


def load(z):
    name,=[n for n in z.namelist() if n.endswith('/data.pkl')]
    root=name.removesuffix('data.pkl')
    assert z.read(root+'byteorder')==b'little' and sys.byteorder=='little'
    return root,Index(io.BytesIO(z.read(name))).load()


def read_tensor(z,prefix,t):
    dtype,key,_,n=t.storage
    assert dtype=='FloatStorage' and t.offset==0 and math.prod(t.shape)==n
    stride=1
    for dim,actual in reversed(list(zip(t.shape,t.strides,strict=True))):
        assert dim==1 or actual==stride
        stride*=dim
    a=array('f')
    a.frombytes(z.read(prefix+'data/'+key))
    assert len(a)==n and a.itemsize==4
    return a


def distance(a,b):
    assert len(a)==len(b)
    diffs=[y-x for x,y in zip(a,b,strict=True)]
    assert all(math.isfinite(x) for x in diffs)
    return dict(values=len(diffs),changed=sum(x!=0 for x in diffs),norm=math.sqrt(math.fsum(x*x for x in diffs)),
                max_abs=max(map(abs,diffs)))


def new_squared_gradient(before,after,beta2,updates):
    decay=beta2**updates
    resolved=0
    largest=0.0
    for x,y in zip(before,after,strict=True):
        assert math.isfinite(x) and math.isfinite(y) and min(x,y)>=0
        excess=y-decay*x
        allowance=32*2**-23*max(x,y,2**-126)
        if excess>allowance:
            resolved+=1
        largest=max(largest,excess/allowance)
    return dict(resolved_scalars=resolved, max_excess_in_roundoff_allowances=largest)


def moment_controls():
    fp32=lambda x: struct.unpack('<f',struct.pack('<f',x))[0]
    zero=injected=fp32(0.15)
    for step in range(7):
        zero=fp32(zero*fp32(.999))
        injected=fp32(injected*fp32(.999)+(.001 if step==4 else 0))
    assert new_squared_gradient([fp32(.15)],[zero],.999,7)['resolved_scalars']==0
    assert new_squared_gradient([fp32(.15)],[injected],.999,7)['resolved_scalars']==1


def main():
    moment_controls()
    kept=json.loads((HERE/'original.json').read_bytes())
    current=Path(kept['checkpoint'])
    assert sha(PARENT)==PARENT_SHA and sha(current)==kept['sha256']
    progress=current.parents[2]/'original/progress.json'
    assert sha(progress)==kept['source_progress_sha256']
    source=ART/'src/spatex/src/training/network_TACDeFTAN2.py'
    assert 'return optim.Adam(model.parameters(), **kwargs)' in source.read_text()
    with zipfile.ZipFile(PARENT) as a,zipfile.ZipFile(current) as b:
        pa,original=load(a)
        pb,latest=load(b)
        ma,oa=original['model_state_dict'],original['optim_state_dict']
        mb,ob=latest['model'],latest['optimizer']
        assert list(ma)==list(mb) and latest['arm']=='original' and latest['cursor']==kept['examples']==56
        log=json.loads(progress.read_bytes())
        assert log==latest['updates'] and [r['global_step'] for r in log]==list(range(751,758))
        assert all(r['conditioning_grad_l2']>0 for r in log)
        assert len(oa['param_groups'])==len(ob['param_groups'])==1
        group=oa['param_groups'][0]
        assert group['params']==ob['param_groups'][0]['params'] and group['lr']==ob['param_groups'][0]['lr']
        buffers=('num_batches_tracked','running_mean','running_var')
        params=[name for name in ma if name.rsplit('.',1)[-1] not in buffers]
        for checkpoint_group in (group,ob['param_groups'][0]):
            assert checkpoint_group['betas']==(.9,.999) and checkpoint_group['weight_decay']==0
            assert not checkpoint_group['amsgrad'] and not checkpoint_group['maximize']
        ids=group['params']
        assert len(params)==len(ids) and ids==list(range(len(ids))), (len(params),len(ids),[k for k in params if not k.endswith(('weight','bias'))][:50])
        assert set(oa['state'])==set(ob['state'])
        # The release optimizer consumes model.parameters() in registration order.
        # Excluding the three BatchNorm buffers, validate all populated moment shapes.
        for i,name in zip(ids,params,strict=True):
            assert ma[name].shape==mb[name].shape
            if i in oa['state']:
                for key in ('exp_avg','exp_avg_sq'):
                    assert oa['state'][i][key].shape==ob['state'][i][key].shape==ma[name].shape
        # The stored renderer binds every consumed sample to four active microphones on the x-axis.
        layouts=current.parents[2]/'population.json'
        roster=json.loads(layouts.read_bytes())
        assert roster['binding']==latest['binding'] and len(roster['rows'])>=latest['cursor']
        fp32=lambda v:struct.unpack('<f',struct.pack('<f',v))[0]
        xyz=[v for i in range(8) for v in ((fp32((i-1.5)*fp32(.04)),0.,0.) if i<4 else (0.,0.,0.))]
        mask=[1.]*4+[0.]*4
        expected={k:hashlib.sha256(struct.pack('<'+'f'*len(seq),*seq)).hexdigest()
                  for k,seq in [('mic_xyz',xyz),('mic_mask',mask)]}
        assert all(r['original'][k]==value for r in roster['rows'][:latest['cursor']] for k,value in expected.items())
        geometry_code=source.with_name('array_agnostic_blocks.py')
        assert 'torch.cat([rel, normalized, scale_feature], dim=-1) * mask' in geometry_code.read_text()
        geometry_columns={}
        rows={}
        for i,name in zip(ids,params,strict=True):
            if not name.startswith(('azim_embedding.','geom_embedding.')):
                continue
            left,right=read_tensor(a,pa,ma[name]),read_tensor(b,pb,mb[name])
            assert distance(left,left)['norm']==0
            sa,sb=oa['state'][i],ob['state'][i]
            steps=[read_tensor(a,pa,sa['step'])[0],read_tensor(b,pb,sb['step'])[0]]
            assert steps==[750,757]
            rows[name]=dict(optimizer_index=i,shape=list(ma[name].shape),model=distance(left,right),steps=steps)
            for key in ('exp_avg','exp_avg_sq'):
                earlier,later=read_tensor(a,pa,sa[key]),read_tensor(b,pb,sb[key])
                rows[name][key]=distance(earlier,later)
                if key=='exp_avg_sq':
                    rows[name]['new_gradient']=new_squared_gradient(earlier,later,group['betas'][1],7)
                    if name=='geom_embedding.net.0.weight':
                        assert ma[name].shape==(16,7)
                        for j,column in enumerate(('relative_x','relative_y','relative_z','normalized_x','normalized_y','normalized_z','scale')):
                            geometry_columns[column]=dict(values=16,changed=sum(x!=y for x,y in zip(left[j::7],right[j::7],strict=True)),
                                first_second_moment_all_zero=not any(earlier[j::7]),last_second_moment_all_zero=not any(later[j::7]))
                        for column in ('relative_y','relative_z','normalized_y','normalized_z'):
                            assert geometry_columns[column]==dict(values=16,changed=0,first_second_moment_all_zero=True,last_second_moment_all_zero=True)
        levels={}
        for name,row in rows.items():
            arm=name.split('.')[1] if name.startswith('azim_embedding.') else 'geometry'
            g=levels.setdefault(arm,dict(tensors=0,tensors_changed=0,values=0,values_changed=0,update_norm_sq=0.0,
                                        first_moment_tensors_changed=0,second_moment_tensors_changed=0,
                                        newly_driven_tensors=0,newly_driven_scalars=0))
            g['tensors']+=1
            g['tensors_changed']+=bool(row['model']['changed'])
            g['values']+=row['model']['values']
            g['values_changed']+=row['model']['changed']
            g['update_norm_sq']+=row['model']['norm']**2
            g['first_moment_tensors_changed']+=bool(row['exp_avg']['changed'])
            g['second_moment_tensors_changed']+=bool(row['exp_avg_sq']['changed'])
            g['newly_driven_tensors']+=bool(row['new_gradient']['resolved_scalars'])
            g['newly_driven_scalars']+=row['new_gradient']['resolved_scalars']
        assert set(levels)==set(map(str,range(6)))|{'geometry'}
        for g in levels.values():
            g['update_norm']=math.sqrt(g.pop('update_norm_sq'))
        result=dict(parent_sha256=PARENT_SHA,retained_sha256=kept['sha256'],training_source_sha256=sha(source),
                    observer_sha256=sha(Path(__file__)),update_steps=[750,757],sample_presentations=56,
                    grad_norms=[r['conditioning_grad_l2'] for r in log],learning_rate=group['lr'],
                    parameter_ids=len(params),Adam_populated=len(oa['state']),groups=levels,parameters=rows,
                    geometry_columns=geometry_columns,geometry_source_sha256=sha(geometry_code),
                    consumed_layout_count=latest['cursor'],geometry_inputs=expected,roster_sha256=sha(layouts))
    dest=HERE/'branch-updates.json'
    tmp=dest.with_suffix('.pending');tmp.write_text(json.dumps(result,indent=1)+'\n');tmp.replace(dest)
    print(json.dumps(levels))


if __name__=='__main__':
    main()
