"""Compute planning estimates from historical full-effective-batch runs and original checkpoint counters."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=(ROOT/'.artifacts').resolve()
sys.path.insert(0,str(HERE.parent/'spatex/single/continuation/retained'))
import branch_updates as tensors

def read(p):
    return json.loads(p.read_bytes())

def file_info(p):
    return dict(path=str(p),bytes=p.stat().st_size,sha256=tensors.sha(p))

def fixed():
    path=ART/'outputs/spatex-fixed4-retrain-20261202/run'
    log=path/'train.log'
    lines=log.read_text().splitlines()
    marker='Gradient accumulation: steps=8 micro_batch=1 effective_global_batch=8'
    assert sum(marker in line for line in lines)==2
    def times(pattern):
        return [datetime.strptime(line[:23],'%Y-%m-%d %H:%M:%S,%f') for line in lines if re.search(pattern,line)]
    starts=times(r':INFO: Epoch [01]:$')
    training=times(r':INFO: Train: loss=')
    validated=times(r':INFO: Test: signal_noise_ratio=')
    rows=[]
    last=0
    for ep,(start,end,ev) in enumerate(zip(starts,training,validated,strict=True)):
        cp=path/f'{ep}.pt'
        with zipfile.ZipFile(cp) as z:
            pre,state=tensors.load(z)
            steps={int(tensors.read_tensor(z,pre,v['step'])[0]) for v in state['optim_state_dict']['state'].values()}
            assert len(steps)==1 and len(state['optim_state_dict']['state'])>700
            cursor=steps.pop()
        elapsed=(end-start).total_seconds()
        work=cursor-last
        alloc,reserved=re.findall(r'SEGMENT peak_allocated_MiB=([0-9.]+) peak_reserved_MiB=([0-9.]+)',
                                  (path/f'segment-{ep}.log').read_text())[-1]
        rows.append(dict(epoch=ep,adam_cursor=cursor,updates=work,train_s=elapsed,val_s=(ev-end).total_seconds(),
                         peak_allocated_mib=float(alloc),peak_reserved_mib=float(reserved),
                         train_updates_per_min=60*work/elapsed,checkpoint=file_info(cp)))
        last=cursor
    assert [r['adam_cursor'] for r in rows]==[450,750]
    rate=60*last/sum(r['train_s'] for r in rows)
    return dict(effective_batch=8,microbatch=1,accumulation=8,epochs=rows,train_log=file_info(log),
                steps_per_min=rate,hypothetical_compute_h=125000/(rate*60),target=125000,credited=0,
                scope='Original single-target GPU, shortened epochs, not the admitted Gate 4 run; training time excludes validation and checkpoint writes.')

def phase():
    folder=ART/'outputs/phasecoder-1p5m-retrain-20261202/train'
    plan=read(folder/'plan.json')
    state=read(folder/'state.json')
    receipt=read(ROOT/'evidence/inputs/phasecoder-1p5m-retrain-20261202.json')['training']
    assert plan['micro_batch']*plan['accumulation']==512 and state['checkpoints'][-1]==receipt['final_checkpoint']
    cursor=0
    groups={}
    for row in state['segments']:
        assert cursor==row['start_data_step']
        end=row['end_data_step']
        g=groups.setdefault(str(row['start_stage']),dict(n=0,seconds=0))
        g['n']+=end-cursor
        g['seconds']+=row['seconds']
        cursor=end
    assert cursor==103433 and [groups[k]['n'] for k in ('1','2')]==[99000,4433]
    assert sum(x['seconds'] for x in groups.values())==receipt['gpu_segment_seconds']
    for group,target in zip(groups.values(),[670000,30000],strict=True):
        group['wall_updates_per_min']=group['n']*60/group['seconds']
        group['target_steps']=target
        group['projected_h']=target*group['seconds']/(3600*group['n'])
    end=state['checkpoints'][-1]
    return dict(effective_batch=512,microbatch=plan['micro_batch'],accumulation=plan['accumulation'],
                state=file_info(folder/'state.json'),plan=file_info(folder/'plan.json'),
                weights=file_info(folder/end['params']),optimizer=file_info(folder/end['opt']),
                gpu_peak_bytes=max(s['peak_gpu_bytes'] for s in state['segments']),
                max_recorded_segment_end_rss_mib=max(s['rss_mb'] for s in state['segments']),
                validation_seconds=sum(v['seconds'] for v in state['val']),validation_events=len(state['val']),
                projections=groups,hypothetical_elapsed_h=sum(x['projected_h'] for x in groups.values()),
                credited=0,target=700000,scope='Historical GPU lease time includes validation, shortened training schedule, streamed subset of RIRs. Generating the full paper corpus and GPU wait are excluded.')
def gemma():
    p=HERE.parent/'gemma/t2-learning/result.json'
    doc=read(p)
    rows=doc['updates']
    assert [r['global_step'] for r in rows]==list(range(6,14))
    assert all(len(r['presentations'])==8 for r in rows)
    path=Path(doc['checkpoint'])
    ckpt=file_info(path)
    assert ckpt['sha256']==doc['sha256']
    seconds=sum(r['optimizer_wall_s'] for r in rows)
    return dict(effective_batch=8,device='CPU BF16',steps=8,final_diagnostic_step=13,
                seconds=seconds,seconds_per_step=seconds/8,steps_per_min=60*8/seconds,
                checkpoint=ckpt,update_receipt=file_info(p),target=11000,credited=0,gpu_estimate=None)
if __name__=='__main__':
    data=dict(fixed4=fixed(),phase_1p5m=phase(),gemma=gemma(),asof=datetime.now().astimezone().isoformat())
    dest=HERE/'training-costs.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=1)+'\n')
    tmp.replace(dest)
    print(data['fixed4']['steps_per_min'],data['fixed4']['hypothetical_compute_h'],
          data['phase_1p5m']['projections'],data['phase_1p5m']['hypothetical_elapsed_h'],data['gemma']['seconds_per_step'])
