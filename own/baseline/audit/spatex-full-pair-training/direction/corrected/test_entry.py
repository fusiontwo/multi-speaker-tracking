from local import *
import math
from queue_job import dependencies,STAGES

def check_policy():
    full={f'{s}/{k}/{side}':'completed' for s in ('libri3-both','nsf') for k in ('oracle','segments','diar') for side in ('a','b')}
    assert dependencies('queued',False,'active',[])==['DiCoW P0','original paired test']
    assert dependencies('complete',True,'active',[full])==['DiCoW P0']
    assert dependencies('complete',True,'inactive',[{}])==['DiCoW P0']
    assert dependencies('queued',False,'inactive',[full])==['original paired test']
    assert dependencies('complete',True,'inactive',[full])==[]
    assert len(STAGES)==5
    # Render the actual queued branch without acquiring either a device or a file lock.
    import queue_job as queue
    from unittest.mock import patch
    class ObservedWait(Exception):
        pass
    with patch.object(queue,'verify_frozen'), patch.object(queue,'pending',return_value=['DiCoW P0']), \
         patch.object(queue.leases,'status') as status, patch.object(queue.leases,'charged',return_value=0), \
         patch.object(queue.fcntl,'flock',side_effect=AssertionError), patch.object(queue.leases,'probe',side_effect=AssertionError), \
         patch.object(queue.time,'sleep',side_effect=ObservedWait):
        try:
            queue.serve(BASE)
        except ObservedWait:
            pass
        status.assert_called_once_with(BASE,'queued',stage='train-corrected',waiting_for=['DiCoW P0'],charged_seconds=0)
    from outcome import score
    def scores(x):
        return dict(si_snr=x,si_snri=x,leakage=-3)
    m=[dict(i=i,power=([1,2,3] if i%2 else [2,1,3]),mix=str(i)) for i in range(16)]
    cu={k:scores(v) for k,v in [('0',[2,0,-1]),('1',[0,2,-1]),('zero',[1,1,-1]),
                                ('shuffle0',[0,2,-1]),('shuffle1',[2,0,-1])]}
    rr=[dict(dataset_index=i,mix=str(i),cues=cu) for i in range(16)]
    out=score(rr,m)
    assert out['requested']['quiet']==out['requested']['joint']==16
    assert out['shuffle']['quiet']==out['zero']['quiet']==0 and out['zero']['quiet_ties']==16

def main():
    import overlay
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))<=2
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    check_policy()
    ds,net=modules()
    from src.training import train
    assert train.model_auxiliary_kwargs is ds.model_auxiliary_kwargs
    overlay.apply_block_checkpointing()
    meta=read(BASE/'preflight.json')
    s=render(dataset(ds,'gate'),0)
    assert record(s)=={k:v for k,v in meta['groups']['gate']['rows'][0].items() if k!='i'}
    sys.path.insert(0,str(BASE.parent))
    from enrolled_activity import paired_batch
    initial=get_pt(PARENT/'inputs/hold3.pt',HOLD)
    cfg=read(CFG)
    m=net.Net(**cfg['model_params'])
    m.load_state_dict(initial['model_state_dict'])
    opt=net.optimizer(m,**cfg['optim'])
    opt.load_state_dict(initial['optim_state_dict'])
    s=dict(s,batch=dict(s['batch'],mixture=s['batch']['mixture'][...,:1024].contiguous(),target=s['batch']['target'][...,:1024].contiguous()),
           images=s['images'][...,:1024].contiguous())
    seen=[]
    def observe(_m,args,kw):
        _,gt,_,cue=args
        idx=len(seen)
        assert torch.equal(gt,s['images'][idx:idx+1]) and torch.equal(cue,s['cues'][idx:idx+1])
        assert torch.equal(kw['enrolled_activity_target'],s['images'][:1])
        seen.append(tensor_hash(kw['enrolled_activity_target']))
    m.register_forward_pre_hook(observe,with_kwargs=True)
    torch.manual_seed(8000)
    loss=train.train_epoch_accumulated(m,torch.device('cpu'),opt,[paired_batch(s,t) for t in (0,1)],None,None,
              scaler=torch.amp.GradScaler('cpu',enabled=False),accumulation_steps=2,use_amp=False,
              fail_on_nonfinite=True,is_main_process=False,grad_clip_norm=cfg['grad_clip_norm'])['loss']
    assert math.isfinite(loss) and {int(v['step']) for v in opt.state.values()}=={2841}
    assert len(seen)==2 and not torch.cuda.is_initialized()
    dump(BASE/'readiness.json',dict(cpu_step=[2840,2841],loss=loss,matched_enrollment_references=seen,
                private_dataset=str(ds.__file__),private_model=str(net.__file__),native_trainer=str(train.__file__),
                priority_tests=True,cuda_initialized=False))
if __name__=='__main__':
    main()
