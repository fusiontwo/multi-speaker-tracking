"""Trace the first complete native streaming step without writing to historical runs."""
import argparse
from contextlib import ExitStack
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]
OLD=BASE/'audit/nemo-phase-followup/clean-repeat'
study_spec=importlib.util.spec_from_file_location('study', OLD/'study.py')
study=importlib.util.module_from_spec(study_spec)
sys.modules['study']=study
study_spec.loader.exec_module(study)


def leaves(value, torch):
    if torch.is_tensor(value):
        host=value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        return {'shape':list(value.shape),'dtype':str(value.dtype),'device':str(value.device),'sha256':hashlib.sha256(memoryview(host)).hexdigest()}
    if type(value).__name__ == "StreamingSortformerState":
        # NeMo declares these as unannotated class attributes, so fields() is empty.
        fields = ("spkcache","spkcache_lengths","spkcache_preds","spkcache_compressed",
                  "fifo","fifo_lengths","fifo_preds","spk_perm","mean_sil_emb","n_sil_frames")
        return {name:leaves(getattr(value,name),torch) for name in fields}
    if dataclasses.is_dataclass(value) and not isinstance(value,type):
        return {v.name:leaves(getattr(value,v.name),torch) for v in dataclasses.fields(value)}
    if isinstance(value,dict):
        return {k:leaves(v,torch) for k,v in sorted(value.items())}
    if isinstance(value,(tuple,list)):
        return [leaves(v,torch) for v in value]
    if isinstance(value,(float,int,bool,str)) or value is None:
        return value
    return type(value).__name__


def tensor_at(value,path):
    for part in path:
        if dataclasses.is_dataclass(value) and not isinstance(value,type):
            value=getattr(value,part)
        else:
            value=value[part]
    return value


class CallOrder:
    """Retain entry-time descriptors while recording nested calls in their native return order."""
    def __init__(self):
        self.next_event=0
        self.open={}
        self.calls=[]

    def enter(self,name,inputs):
        event=self.next_event
        self.next_event+=1
        self.open.setdefault(name,[]).append((event,inputs))
        return event

    def finish(self,name,kind,output):
        entry,inputs=self.open[name].pop()
        event=self.next_event
        self.next_event+=1
        call=dict(name=name,type=kind,entry=entry,exit=event,inputs=inputs,output=output)
        self.calls.append(call)
        return call


def worker(side, step_number=1):
    import torch
    import numpy as np
    target=json.loads(os.environ.get('NEMO_NUMERIC_TARGET','null'))
    from nemo.collections.asr.models import SortformerEncLabelModel
    from nemo.collections.asr.parts.utils.transcribe_utils import read_and_maybe_sort_manifest
    folder=study.original(side)
    argv=study.load(folder/'command.json')
    reg=study.load(OLD/'registration.json')['inputs'][side]
    assert study.sha(Path(argv[1]))==reg['script_sha256']
    rows=read_and_maybe_sort_manifest(str(folder/'audio.jsonl'),try_sort=True)
    ids=[Path(r['audio_filepath']).stem for r in rows]
    archived=torch.load(folder/'predictions.pt',mmap=True,map_location='cpu',weights_only=True)
    assert ids==archived['metadata']['recording_ids'] and len(ids)==16
    order=CallOrder()
    class Observed(Exception):
        pass
    restore=SortformerEncLabelModel.restore_from
    def bind(*args,**kwargs):
        model=restore(*args,**kwargs)
        original=model.forward_streaming_step
        def trace(**kw):
            previous = kw['total_preds'].shape[1]
            if previous < (step_number-1)*24:
                return original(**kw)
            assert previous == (step_number-1)*24 and kw['processed_signal'].shape[0]==len(ids)
            chunk=leaves(kw['processed_signal'],torch)
            initial=leaves(kw,torch)
            captured={}
            def save_value(group,value):
                spec=target['leaves'][group]
                value=tensor_at(value,spec['path'])
                assert leaves(value,torch)==spec['bound']
                path=Path(group+'.npy')
                np.save(path,value.detach().double().cpu().contiguous().numpy(),allow_pickle=False)
                captured[group]=study.sha(path)
            def entering(name):
                def hook(module,inputs,keys):
                    if not torch.compiler.is_compiling():
                        entry=order.enter(name,leaves((inputs,keys),torch))
                        if target is not None and entry==target['entry']:
                            assert name==target['name']
                            if 'inputs' in target['leaves']:
                                save_value('inputs',(inputs,keys))
                return hook
            def observe(name):
                def hook(module,inputs,keys,output):
                    if not torch.compiler.is_compiling():
                        call=order.finish(name,type(module).__name__,leaves(output,torch))
                        if target is not None and call['entry']==target['entry']:
                            assert len(order.calls)-1==target['call'] and name==target['name']
                            if 'output' in target['leaves']:
                                save_value('output',output)
                            assert set(captured)==set(target['leaves'])
                            sys.path.insert(0,str(HERE))
                            from operator_check import measure
                            operation=measure(module,inputs,keys,output,torch,
                                              inputs_unchanged=leaves((inputs,keys),torch)==call['inputs'])
                            operation['observer_sha256']=study.sha(HERE/'operator_check.py')
                            study.dump(Path.cwd()/'trace.json',dict(target=target,files=captured,operation=operation))
                            raise Observed()
                return hook
            with ExitStack() as hooks:
                for name,module in model.named_modules():
                    hooks.callback(module.register_forward_pre_hook(entering(name),with_kwargs=True).remove)
                    hooks.callback(module.register_forward_hook(observe(name),with_kwargs=True).remove)
                _,posterior=original(**kw)
            assert list(posterior.shape)==[16,step_number*24,8]
            equality={}
            for i,uid in enumerate(ids):
                saved=archived['predictions'][i][0,:step_number*24]
                value=posterior[i].detach().cpu().to(saved.dtype)
                equality[uid]=dict(matches=torch.equal(value,saved),max_abs=float((value-saved).abs().max()))
            result=dict(side=side,torch=torch.__version__,ids=ids,native_command=argv,chunk=chunk,initial=initial,
                        runtime=dict(cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),device=torch.cuda.get_device_name(),
                        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
                        autocast=torch.is_autocast_enabled(),deterministic=torch.are_deterministic_algorithms_enabled(),
                        matmul_precision=torch.get_float32_matmul_precision()),
                        lengths=kw['processed_signal_length'].tolist(),calls=order.calls,archived=equality,
                        first_posterior=leaves(posterior,torch))
            if step_number != 1:
                result['streaming_update'] = step_number
            study.dump(Path.cwd()/'trace.json',result)
            raise Observed()
        model.forward_streaming_step=trace
        return model
    SortformerEncLabelModel.restore_from=staticmethod(bind)
    args=[arg if arg.split('=')[0] not in ('out_rttm_dir','out_preds_tensors') else
          arg.split('=')[0]+'='+str(Path.cwd()/('rttm' if arg.startswith('out_rttm_dir=') else 'predictions.pt'))
          for arg in argv[2:]]
    sys.path.insert(0,str(Path(argv[1]).parent))
    sys.argv=[argv[1],*args]
    try:
        runpy.run_path(argv[1],run_name='__main__')
    except Observed:
        return
    raise RuntimeError('The first native streaming forward was not observed')


def compare(a,b):
    assert a['ids']==b['ids'] and a['lengths']==b['lengths']
    first=None
    boundary=None
    events=set()
    for i,(x,y) in enumerate(zip(a['calls'],b['calls'],strict=True)):
        assert all(x[k]==y[k] for k in ('name','type','entry','exit'))
        assert x['entry']<x['exit'] and not events.intersection((x['entry'],x['exit']))
        events.update((x['entry'],x['exit']))
        meta=dict(call=i,name=x['name'],module=x['type'],inputs_equal=x['inputs']==y['inputs'])
        if first is None and x['output']!=y['output']:
            first=meta
        for group,mark in [('inputs','entry'),('output','exit')]:
            if x[group]!=y[group] and (boundary is None or x[mark]<boundary['event']):
                boundary=dict(**meta,group=group,event=x[mark],entry=x['entry'])
    assert events==set(range(len(events)))
    return dict(first_different_module_output=first,first_observed_module_boundary=boundary,chunk_equal=a['chunk']==b['chunk'],
                equal_emitted=a['first_posterior']==b['first_posterior'],
                archive_matched={r['side']:sum(v['matches'] for v in r['archived'].values()) for r in (a,b)})


def control():
    a=dict(ids=['x'],lengths=[32],chunk=1,calls=[dict(name='child',type='GELU',entry=0,exit=1,inputs=[1],output=[2])],
           first_posterior=1,side='A',archived={'x':{'matches':True}})
    import copy
    b=copy.deepcopy(a)
    assert compare(a,b)['first_different_module_output'] is None
    b['calls'][0]['output']=[3]
    assert compare(a,b)['first_different_module_output']==dict(call=0,name='child',module='GELU',inputs_equal=True)


def tensor_pairs(left,right,path=()):
    if isinstance(left,dict) and 'sha256' in left:
        yield path,left,right
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:
            yield from tensor_pairs(left[key],right[key],(*path,key))
    elif isinstance(left,list):
        for i,(x,y) in enumerate(zip(left,right,strict=True)):
            yield from tensor_pairs(x,y,(*path,i))


def gelu_triples(inputs,cu13,cu12,known):
    import numpy as np
    if inputs.shape!=cu13.shape or cu13.shape!=cu12.shape:
        raise ValueError('GELU shapes differ')
    def codes(values):
        view=values.astype(np.float32)
        if not np.isfinite(view).all() or not np.array_equal(values,view):
            raise ValueError('Nonfinite or non-BF16 operand')
        bits=view.view(np.uint32)
        if np.any(bits & 0xffff):
            raise ValueError('Operand was not exactly representable as BF16')
        return (bits>>16).astype(np.uint16)
    x,y_a,y_b=map(codes,(inputs,cu13,cu12))
    known_mask=np.zeros(x.shape,dtype=bool)
    rows=[]
    for triple in known:
        mask=x==triple['input']
        if np.any(known_mask & mask):
            raise ValueError('Duplicate registered input')
        known_mask |= mask
        a,b=y_a[mask],y_b[mask]
        predicted=(a==triple['cu13']) & (b==triple['cu12'])
        swapped=(a==triple['cu12']) & (b==triple['cu13'])
        rows.append(dict(input_code=triple['input'],count=int(mask.sum()),predicted=int(predicted.sum()),
                         swap_matches=int(swapped.sum()),contradicted=int(mask.sum()-predicted.sum())))
    changed=y_a!=y_b
    return dict(n=int(x.size),differences=int(changed.sum()),known=rows,
                unresolved_differences_on_other_inputs=int(np.count_nonzero(changed & ~known_mask)))

def gelu_control():
    import numpy as np
    triples=study.load(HERE/'archived-gelu.json')['changed']
    def decode(bits):
        return (np.array(bits,dtype=np.uint32)<<16).view(np.float32).astype(np.float64)
    t=triples[0]
    x=decode([t['input'],0])
    a,b=decode([t['cu13'],0]),decode([t['cu12'],1])
    r=gelu_triples(x,a,b,triples)
    assert r['differences']==2 and r['unresolved_differences_on_other_inputs']==1
    assert r['known'][0]['predicted']==1
    assert gelu_triples(x,b,a,triples)['known'][0]['swap_matches']==1
    assert gelu_triples(x,a,a,triples)['known'][0]['contradicted']==1

def run():
    spec=importlib.util.spec_from_file_location('original_queue',OLD/'queue.py')
    queue=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    reg=study.load(OLD/'registration.json')
    def capture(side,tag,target=None):
        pointer=HERE/(side+'-'+tag+'.json')
        if pointer.is_file():
            kept=study.load(pointer)
            path=Path(kept['path'])
            assert study.sha(path)==kept['sha256'] and kept['observer_sha256']==study.sha(Path(__file__))
            if target is not None:
                numeric=study.load(path)
                assert numeric['target']==target
                assert numeric['operation']['observer_sha256']==study.sha(HERE/'operator_check.py')
        else:
            while True:
                with ExitStack() as locks:
                    gate,stats=queue.lock_and_gate(locks)
                    if gate is None:
                        registered = reg['inputs'][side]
                        folder = study.original(side)
                        cmd = study.load(folder/'command.json')
                        assert dict(arg.split('=', 1) for arg in cmd[2:]) == registered['settings']
                        current = study.manifest(folder)
                        assert len(current) == len(registered['rows']) == 16
                        for actual, expected in zip(current, registered['rows'], strict=True):
                            assert Path(actual['audio_filepath']).samefile(expected['real_audio'])
                            assert Path(actual['rttm_filepath']).samefile(expected['ref'])
                        work=Path(tempfile.mkdtemp(prefix=side+'-',dir=HERE))
                        env=queue.env_for(work)
                        if target is not None:
                            env['NEMO_NUMERIC_TARGET']=json.dumps(target)
                        queue.run([cmd[0],'-IB',str(Path(__file__).resolve()),'worker',side],work,'native.log',env,300)
                        path=work/'trace.json'
                        study.dump(pointer,dict(path=str(path),sha256=study.sha(path),resource=stats,observer_sha256=study.sha(Path(__file__))))
                        break
                time.sleep(30)
        return path
    out={s:study.load(capture(s,'chunk')) for s in ('A','B')}
    result=compare(out['A'],out['B'])
    result['initial_equal']={k:out['A']['initial'][k]==v for k,v in out['B']['initial'].items()}
    result['runtime']={s:r['runtime'] for s,r in out.items()}
    first=result['first_observed_module_boundary']
    if first and result['archive_matched']=={'A':16,'B':16}:
        import numpy as np
        measured={}
        calls=[out[s]['calls'][first['call']] for s in ('A','B')]
        targets={side:dict(call=first['call'],entry=first['entry'],name=first['name'],leaves={}) for side in ('A','B')}
        for group in ('inputs','output'):
            all_pairs=list(tensor_pairs(calls[0][group],calls[1][group]))
            differences=[(p,x,y) for p,x,y in all_pairs if x!=y]
            if not differences:
                differences=all_pairs[:1]
            if differences:
                key,x,y=differences[0]
                for side,bound in [('A',x),('B',y)]:
                    targets[side]['leaves'][group]=dict(path=list(key),bound=bound)
        if not targets['A']['leaves']:
            result['numeric_status']='First observed differing boundary has no comparable tensor leaf'
            study.dump(HERE/'chunk-result.json',result)
            return
        probes={side:capture(side,'numeric',t) for side,t in targets.items() if t['leaves']}
        for group in targets['A']['leaves']:
            arrays=[]
            bindings=[]
            key=targets['A']['leaves'][group]['path']
            for side,probe in probes.items():
                receipt=study.load(probe)
                data=probe.parent/(group+'.npy')
                assert receipt['target']==targets[side] and study.sha(data)==receipt['files'][group]
                arrays.append(np.load(data,allow_pickle=False))
                bindings.append(targets[side]['leaves'][group]['bound'])
            a,b=arrays
            assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            d=np.abs(b-a)
            valid=a!=0
            measured[group]=dict(leaf=key,bindings=bindings,differing=int(np.count_nonzero(d)),total=int(d.size),
                max_abs=float(d.max()),mean_abs=float(d.mean()),relative_l2=float(np.linalg.norm(d)/max(np.linalg.norm(a),1e-30)),
                max_relative_nonzero=float((d[valid]/np.abs(a[valid])).max()) if valid.any() else None,
                zero_to_nonzero=int((~valid & (d!=0)).sum()))
        result['measured']=measured
        ops={side:study.load(probe)['operation'] for side,probe in probes.items()}
        consistency=dict(same_direct_parameters=ops['A']['directly_owned_tensors']==ops['B']['directly_owned_tensors'],
                         same_input_layouts=ops['A']['input_layouts']==ops['B']['input_layouts'])
        if all(o['eligible'] for o in ops.values()):
            for key in ('cpu64','cuda32_tf32_disabled'):
                consistency[key+'_equal']=ops['A'][key]['output_sha256']==ops['B'][key]['output_sha256']
        exact=all(o.get('module')=='torch.nn.modules.activation.GELU' and o.get('approximate')=='none' for o in ops.values())
        both_bf16=all(v['bound']['dtype']=='torch.bfloat16' for t in targets.values() for v in t['leaves'].values())
        if exact and first['inputs_equal'] and both_bf16 and set(measured)=={'inputs','output'}:
            assert study.STACKS=={'A':'cu13','B':'cu12'}
            prior=HERE/'archived-gelu.json'
            args=np.load(probes['A'].parent/'inputs.npy',allow_pickle=False)
            native=[np.load(probes[s].parent/'output.npy',allow_pickle=False) for s in ('A','B')]
            consistency['archived_erff_test']=dict(previous_sha256=study.sha(prior),
                **gelu_triples(args,*native,study.load(prior)['changed']))
        result['first_operation']={'sides':ops,'comparison':consistency}
    study.dump(HERE/'chunk-result.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['worker','run','control'])
    p.add_argument('side',choices=['A','B'],nargs='?')
    args=p.parse_args()
    if args.action=='worker':
        worker(args.side)
    else:
        if args.action=='control' or os.environ.get('BASELINE_WORKER_UNIT')!='baseline-dec05-g5':
            control()
            gelu_control()
        if args.action=='run':
            run()
