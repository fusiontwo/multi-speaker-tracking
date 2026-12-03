"""Run the official fixed-4 trainer and independently compare its serialized checkpoints."""
import collections
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
# The parent CPU verifier configures its environment at import, before torch import.
# Restore scheduler-selected visibility and the CUDA allocator cap for this worker.
visible = os.environ.get('CUDA_VISIBLE_DEVICES','')
fraction = os.environ.get('SPATEX_MEM_FRACTION','')
import verify as prior
os.environ.update(CUDA_VISIBLE_DEVICES=visible, SPATEX_MEM_FRACTION=fraction, CUBLAS_WORKSPACE_CONFIG=':4096:8')
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def write(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
    tmp.replace(path)


def append(path,obj):
    with path.open('a') as f:
        print(json.dumps(obj,allow_nan=False),file=f,flush=True)


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def digest(obj):
    # Use the prior verifier's typed, recursive byte-level comparison and per-section digests.
    return {k:v['reference_digest'] for k,v in prior.compare(obj,obj).items()}


def cpu_state(obj):
    if isinstance(obj,torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj,dict):
        return type(obj)((k,cpu_state(v)) for k,v in obj.items())
    if isinstance(obj,(tuple,list)):
        return type(obj)(cpu_state(v) for v in obj)
    return obj


def train(folder,device,fault):
    sys.path[:0]=[str(prior.OVERLAY),str(prior.ROOT)]
    import mid_epoch as mid
    import train_overlay
    from src.training import dataset, network_TACDeFTAN2 as net
    config=json.loads((folder/'config.json').read_text())
    assert config['epochs']==1 and config['train_data']['num_samples']==9 and config['train_data']['segment_len']==.064
    gpu=device=='cuda'
    assert gpu==(visible!='')
    if gpu:
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
    local=torch.device('cuda:0' if gpu else 'cpu')
    count=collections.Counter()
    state={}
    def rng():
        return digest(mid.capture_rng(local))
    original_loader=torch.utils.data.DataLoader
    def loader(*args,**kw):
        if not gpu:
            kw['num_workers']=1  # Same explicit CPU prefetch control as the parent verifier.
        dl=original_loader(*args,**kw)
        assert dl.num_workers==1 and dl.prefetch_factor==2
        return dl
    torch.utils.data.DataLoader=loader
    unpack=dataset.unpack_batch
    def unpack_seen(batch,device=None):
        out=unpack(batch,device)
        state['seeds']=[m['sample_seed'] for m in out[-1]]
        return out
    dataset.unpack_batch=unpack_seen
    begin=mid.MidEpochRun.begin_epoch
    def begin_seen(self,epoch,dl,total,model,opt,sched,scaler):
        restored=self.partial.exists()
        result=begin(self,epoch,dl,total,model,opt,sched,scaler)
        assert isinstance(scaler,torch.amp.GradScaler) and scaler.is_enabled()==gpu
        assert self.args.device==local and total==5 and dl.num_workers==1
        state.update(model=model,scaler=scaler,epoch=epoch,obs=self,train_count=self.start)
        if not state.get('instrumented'):
            for method in ('scale','unscale_','step','update'):
                func=getattr(scaler,method)
                def counted(*a,_func=func,_name=method,**kw):
                    count[_name]+=1
                    value=_func(*a,**kw)
                    if _name=='scale':
                        state['scaled_id']=id(value)
                    return value
                setattr(scaler,method,counted)
            state['instrumented']=True
        seen=dict(epoch=epoch,start=self.start,scaler_class=f'{type(scaler).__module__}.{type(scaler).__name__}',
                  amp_base=isinstance(scaler,torch.amp.GradScaler),scaler_enabled=scaler.is_enabled(),
                  scaler_state=scaler.state_dict(),device=str(self.args.device),worker_count=dl.num_workers,
                  prefetch_factor=dl.prefetch_factor)
        if restored:
            disk=prior.read_ckpt(self.partial)
            snapshot=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                          scaler=scaler.state_dict(),rng=mid.capture_rng(local))
            live=prior.compare({k:disk[k] for k in snapshot},cpu_state(snapshot))
            seen.update(restored=live,pending=self.start%2,sidecar_sha256=prior.sha(self.partial.read_bytes()))
            assert all(v['different_leaves']==0 for v in live.values())
        append(folder/'starts.jsonl',seen)
        return result
    mid.MidEpochRun.begin_epoch=begin_seen

    forward=net.Net.forward
    def forward_seen(model,mixed,gt,enrol,azimuth,**kw):
        assert mixed.device==local
        is_amp=torch.is_autocast_enabled('cuda')
        assert is_amp==gpu
        if gpu:
            assert torch.get_autocast_dtype('cuda')==torch.float16
        input_hash=hashlib.sha256()
        for x in (mixed,gt,enrol,azimuth,kw['mic_mask'],kw['mic_xyz']):
            input_hash.update(x.detach().contiguous().cpu().numpy().tobytes())
        obs=state['obs']
        before=rng()
        out,loss=forward(model,mixed,gt,enrol,azimuth,**kw)
        record=dict(epoch=state['epoch'],train=model.training,seeds=state['seeds'],input_sha256=input_hash.hexdigest(),
                    rng=before,loader_generator=prior.sha(obs.loader.generator.get_state().numpy().tobytes()),
                    output_sha256=prior.sha(out.detach().contiguous().cpu().numpy().tobytes()),
                    loss=loss.detach().mean().item(),autocast=str(torch.get_autocast_dtype('cuda')) if is_amp else 'off')
        append(folder/'trace.jsonl',record)
        if model.training:
            state['train_count']+=1
        return out,loss
    net.Net.forward=forward_seen

    def kill(kind,grad_count):
        assert kind==fault and state['epoch']==0
        obs=state['obs']
        side=prior.read_ckpt(obs.partial)
        assert side['next_batch']==2 and side['global_step']==1 and side['pending_microbatches']==0
        write(folder/'kill.json',dict(fault=kind,pid=os.getpid(),forward_cursor=state['train_count'],
                                      nonzero_gradient_tensors=grad_count,durable=prior.summary(side),
                                      sidecar_sha256=prior.sha(obs.partial.read_bytes()),scaler_calls=dict(count)))
        os.kill(os.getpid(),signal.SIGKILL)

    backward=torch.Tensor.backward
    def backward_seen(tensor,*args,**kw):
        value=backward(tensor,*args,**kw)
        if fault=='mid' and id(tensor)==state.get('scaled_id') and state['train_count']==3 and state['epoch']==0:
            active=sum(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in state['model'].parameters())
            assert active and count['step']==1
            kill('mid',active)
        return value
    torch.Tensor.backward=backward_seen
    boundary=mid.MidEpochRun.boundary
    def boundary_seen(self,n,*args):
        boundary(self,n,*args)
        disk=prior.read_ckpt(self.partial)
        assert disk['next_batch']==n and disk['skipped']==0
        append(folder/'boundaries.jsonl',dict(epoch=self.epoch,cursor=n,sections=digest(disk),state=prior.summary(disk)))
        if fault=='boundary' and self.epoch==0 and n==2:
            assert all(p.grad is None for p in self.model.parameters())
            kill('boundary',0)
    mid.MidEpochRun.boundary=boundary_seen
    finish=mid.MidEpochRun.finish_epoch
    def finish_seen(self,path):
        finish(self,path)
        append(folder/'ends.jsonl',dict(epoch=self.epoch,rng=rng(),loader=prior.sha(self.loader.generator.get_state().numpy().tobytes())))
    mid.MidEpochRun.finish_epoch=finish_seen
    sys.argv=['train_overlay.py',str(folder),'--start_epoch','0']+(['--use_cuda','--gpu_ids','0'] if gpu else [])
    train_overlay.main()
    append(folder/'calls.jsonl',dict(pid=os.getpid(),calls=dict(count),
                                    peak_cuda_allocated=torch.cuda.max_memory_allocated() if gpu else 0))


def run(dest,device):
    start=time.monotonic()
    os.environ.update(SPATEX_CHECKPOINT_EVERY_STEPS='1',SPATEX_SEGMENT_EPOCHS='0',TMPDIR='/proc/self/cwd/tmp')
    fixture=json.loads((HERE.parent/'result.json').read_text())
    assert fixture['revision']==subprocess.check_output(['git','-C',prior.ROOT,'rev-parse','HEAD'],text=True).strip()
    for name,sha in fixture['sources'].items():
        path=prior.ROOT/name.removeprefix('spatex/') if name.startswith('spatex/') else prior.BASE/name
        assert prior.sha(path.read_bytes())==sha
    cfg=prior.config()
    cfg.update(epochs=1,n_workers=1,deterministic=True)
    assert cfg['use_amp'] and cfg['amp_dtype']=='float16' and cfg['amp_init_scale']==1024
    (dest/'tmp').mkdir()
    launches=[]
    arms={}
    for arm in ('reference','boundary','mid'):
        folder=dest/arm
        folder.mkdir()
        arms[arm]=folder
        write(folder/'config.json',cfg)
        for fault in (['none'] if arm=='reference' else [arm,'none']):
            log=dest/f'{arm}-{fault}.log'
            with log.open('w') as f:
                rc=subprocess.run([sys.executable,'-IB',str(Path(__file__).resolve()),'child',str(folder),device,fault],
                                  cwd=dest,stdout=f,stderr=subprocess.STDOUT,timeout=180).returncode
            launches.append(dict(arm=arm,fault=fault,returncode=rc,log=log.name))
            write(dest/'launches.json',launches)
            assert rc==(-signal.SIGKILL if fault!='none' else 0), f'{log}: exit {rc}'
    ref=arms['reference']
    expected=rows(ref/'trace.jsonl')
    assert len(expected)==14 and [(r['seeds'],r['input_sha256']) for r in expected]==[
        (r['seeds'],r['input_sha256']) for r in fixture['reference_trace'][:14]]
    bounds=rows(ref/'boundaries.jsonl')
    assert [(r['epoch'],r['cursor']) for r in bounds]==[(e,c) for e in range(2) for c in (2,4,5)]
    gpu=device=='cuda'
    for i,b in enumerate(bounds):
        assert b['state']['global_step']==i+1
        ss=b['state']['scaler']
        assert (ss['scale']==1024 and ss['_growth_tracker']==i+1) if gpu else ss=={}
    results={}
    good=True
    for arm,folder in arms.items():
        actual=rows(folder/'trace.jsonl')
        killed=read_kill(folder)
        if arm=='reference':
            indices=list(range(14))
        else:
            n=2 if arm=='boundary' else 3
            indices=list(range(n))+list(range(2,14))
            assert killed['forward_cursor']==n
        assert len(actual)==len(indices)
        mismatches=[dict(call=j,ref_call=i,fields=[k for k in expected[i] if expected[i][k]!=a[k]])
                    for j,(a,i) in enumerate(zip(actual,indices,strict=True)) if a!=expected[i]]
        compared=[]
        for e in (0,1):
            sections=prior.compare(prior.read_ckpt(ref/f'{e}.pt'),prior.read_ckpt(folder/f'{e}.pt'))
            compared.append(sections)
        starts=rows(folder/'starts.jsonl')
        restored=[r for r in starts if r['start']]
        assert len(restored)==int(arm!='reference')
        if restored:
            assert restored[0]['start']==2 and restored[0]['sidecar_sha256']==killed['sidecar_sha256']
        committed=rows(folder/'boundaries.jsonl')
        assert len(committed)==6
        diff=[dict(epoch=a['epoch'],cursor=a['cursor'],fields=[k for k,v in a['sections'].items() if b['sections'][k]!=v])
              for a,b in zip(bounds,committed,strict=True) if a!=b]
        ends=rows(folder/'ends.jsonl')
        totals=collections.Counter(rows(folder/'calls.jsonl')[0]['calls'])
        if killed:
            totals.update(killed['scaler_calls'])
        assert totals==dict(scale=10+int(arm=='mid'),unscale_=6,step=6,update=6)
        csv_equal=(folder/'results.csv').read_bytes()==(ref/'results.csv').read_bytes()
        ok=not mismatches and not diff and ends==rows(ref/'ends.jsonl') and csv_equal and all(
            not v['different_leaves'] for ep in compared for v in ep.values())
        results[arm]=dict(passed=ok,trace_ref_indices=indices,trace_differences=mismatches,epoch_sections=compared,
                          boundary_differences=diff,ends_equal=ends==rows(ref/'ends.jsonl'),csv_equal=csv_equal,
                          scaler_calls=dict(totals),restore=restored,kill=killed)
        good &= ok
    report=dict(passed=good,device=device,production_cuda_amp=gpu,elapsed_seconds=time.monotonic()-start,
                config=cfg,provenance=fixture['sources'],launches=launches,reference_boundaries=bounds,
                reference_ends=rows(ref/'ends.jsonl'),arms=results)
    write(dest/'result.json',report)
    if not good:
        raise AssertionError('Exact checks failed; see result.json')
    print(device,'passed, elapsed',round(report['elapsed_seconds'],2),flush=True)


def read_kill(folder):
    path=folder/'kill.json'
    return json.loads(path.read_text()) if path.exists() else None


if __name__=='__main__':
    if sys.argv[1]=='child':
        train(Path(sys.argv[2]),sys.argv[3],sys.argv[4])
    else:
        run(Path(sys.argv[2]).resolve(),sys.argv[1])
