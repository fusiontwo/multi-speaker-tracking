"""One lease-admitted corrected Gate 3 stage."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from local import *
import importlib.util
import resource
import time

def original_worker():
    spec=importlib.util.spec_from_file_location('paired_stage_impl',PARENT/'worker.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    import torch
    import overlay
    from unittest.mock import patch
    start=time.monotonic()
    run,stage_id=sys.argv[1:]
    work=BASE/run/stage_id
    impl=original_worker()
    impl.leases()
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    torch.cuda.set_per_process_memory_fraction(float(os.environ['PAIR_MEMORY_FRACTION']),0)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.manual_seed(230)
    ds,net=modules()
    from src.training import train
    assert train.model_auxiliary_kwargs is ds.model_auxiliary_kwargs
    overlay.apply_block_checkpointing()
    meta=read(BASE/'preflight.json')
    assert meta['prereg']==sha(BASE/'PREREG.md')
    assert all(sha(LOCAL/k)==v for k,v in meta['patched_sha'].items())
    cfg=read(CFG)
    model=net.Net(**cfg['model_params']).cuda()
    parent_receipt=read(ORIG/'train-paired/done.json')
    native=read(PARENT/'preflight.json')
    kind,label,*ext=stage_id.split('-')
    split=ext[0] if ext else 'gate'
    sampler=dataset(ds,split)
    group=meta['groups'][split]
    scenes=[]
    for row in group['rows'][:4 if kind=='train' else 16]:
        sample=render(sampler,row['i'])
        assert dict(i=row['i'],**record(sample))==row
        scenes.append(sample)
    if kind=='train':
        data=get_pt(PARENT/'inputs/hold3.pt',HOLD)
        model.load_state_dict(data['model_state_dict'])
        optim=net.optimizer(model,**cfg['optim'])
        optim.load_state_dict(data['optim_state_dict'])
        scaler=torch.amp.GradScaler('cuda')
        scaler.load_state_dict(data['scaler_state_dict'])
        initial=dict(model=state_hash(model.state_dict()),adam=state_hash(optim.state_dict()),scaler=state_hash(scaler.state_dict()))
        assert initial==parent_receipt['initial']==native['common_initial']
        sys.path.insert(0,str(BASE.parent))
        from enrolled_activity import paired_batch
        activities=[]
        def observe(_model,args,kw):
            idx=(len(activities)//2)%4
            actual=tensor_hash(kw['enrolled_activity_target'])
            assert actual==group['rows'][idx]['source_hashes'][0]
            activities.append(actual)
        hook=model.register_forward_pre_hook(observe,with_kwargs=True)
        try:
            with patch.object(impl,'route',paired_batch):
                result=impl.train('paired',model,initial,optim,scaler,scenes,native,cfg,work)
        finally:
            hook.remove()
        assert len(activities)==24
        for u,v in zip(result['updates'],parent_receipt['updates'],strict=True):
            assert u['delivered']==v['delivered'] and u['adam_step']==v['adam_step'] and u['targets']==v['targets']
        result.update(activity_reference_hashes=activities,matched_parent_presentations=24)
    else:
        assert kind=='eval'
        if label=='release85':
            path,digest=TREE/'checkpoints/spatex_variable.pt',RELEASE
        elif label=='paired':
            path,digest=ORIG/'train-paired/endpoint.pt',parent_receipt['weights_sha256']
        else:
            assert label=='corrected'
            path=work.parent/'train-corrected/endpoint.pt'
            digest=read(path.parent/'done.json')['weights_sha256']
        model.load_state_dict(get_pt(path,digest)['model_state_dict'])
        rows=impl.evaluate(model,scenes,group['offset'],{'rows':group['rows']})
        for row,entry in zip(rows,group['rows'],strict=True):
            row['dataset_index']=entry['i']
        result=dict(rows=rows,weights_sha256=digest)
    torch.cuda.synchronize()
    result.update(stage=stage_id,elapsed_seconds=time.monotonic()-start,patched_sha=meta['patched_sha'],
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu=torch.cuda.get_device_name(0))
    dump(work/'done.json',result)
if __name__=='__main__':
    main()
