"""Pin and independently check the first real Adam update of a resumed T1-first worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent/'final-20261206/gemma'
EVENTS = HERE.parent/'completion-20261203/resources/bounded-events.jsonl'
BINDING = HERE/'gemma-resume-inputs.json'
RESULT = HERE/'gemma-resume-update.json'


def last_commit():
    with (TRAIN/'commits.jsonl').open('rb') as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size-4096))
        # Ignore a final line until the writer appends its newline.
        return json.loads(f.read().split(b'\n')[-2])


def write(path, record):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(record,indent=2)+'\n')
    pending.replace(path)


def capture():
    if BINDING.is_file():
        return
    with EVENTS.open() as events:
        events.seek(0,2)
        while True:
            line = events.readline()
            if not line:
                time.sleep(0.5)
                continue
            launch = json.loads(line)
            if (launch['name'],launch['event']) != ('gemma6','start'):
                continue
            old = last_commit()
            if old['at'] >= launch['at']:
                continue
            with TemporaryDirectory(dir=TRAIN) as tmp:
                before, after = (Path(tmp)/f'{name}.pt' for name in ('before','after'))
                os.link(TRAIN/'resume.pt', before)
                while True:
                    row = last_commit()
                    if row['step'] > old['step']:
                        break
                    # A second launch before any optimizer update belongs to a new handoff.
                    position = events.tell()
                    if any((e['name'],e['event']) == ('gemma6','start') for e in map(json.loads,events.readlines())):
                        events.seek(position)
                        break
                    time.sleep(0.5)
                if row['step'] != old['step']+1:
                    continue
                os.link(TRAIN/'resume.pt', after)
                names = []
                for pinned, item in ((before,old),(after,row)):
                    name = TRAIN/'checkpoints'/f"t1-first-{item['step']:05d}.pt"
                    try:
                        os.link(pinned,name)
                    except FileExistsError:
                        with pinned.open('rb') as a, name.open('rb') as b:
                            assert hashlib.file_digest(a,'sha256').digest() == hashlib.file_digest(b,'sha256').digest()
                    names.append(name.name)
                write(BINDING, dict(start=launch, prior_commit=old, first_commit=row, checkpoints=names))
                return


def verify():
    import torch
    from gemma_progress import gemma, read, sha
    torch.set_num_threads(1)
    meta = json.loads(BINDING.read_bytes())
    paths = [TRAIN/'checkpoints'/n for n in meta['checkpoints']]
    before, after = map(read,paths)
    step = after['global_step']
    assert before['global_step'] == meta['prior_commit']['step'] == step-1
    assert after['history'][:-1] == before['history'] and len(after['history']) == meta['first_commit']['step'] == step
    assert before['revision'] == after['revision'] and after['next_sample'] == before['next_sample']+8 == 8*step
    assert meta['prior_commit']['at'] < meta['start']['at'] < meta['first_commit']['at']
    inits = [v for v in map(json.loads,(TRAIN/'timing.jsonl').read_text().splitlines())
             if v['event']=='initialization' and meta['start']['at'] <= v['start'] <= v['end'] <= meta['first_commit']['at']]
    assert len(inits)==1
    store = gemma.M.Store('train')
    gemma.repair_training_questions(store)
    gemma.complete_training_pools(store)
    stages = gemma.sampler(store)
    data = after['history'][-1]
    stage = data['stage']-1
    index = step-1-sum(len(s)//8 for s in stages[:stage])
    draws = stages[stage][index*8:(index+1)*8]
    assert list(map(tuple,data['samples']))==draws and data['task_counts']==meta['first_commit']['task_counts']
    lr = 4e-5*(1-index/(len(stages[stage])//8))
    group, = after['opt']['param_groups']
    assert group['lr']==data['lr']==lr and group['weight_decay']==.01
    b1,b2 = group['betas']
    old_state, new_state = before['opt']['state'], after['opt']['state']
    assert set(old_state)==set(new_state)
    names = []
    for family in ('lora','proj'):
        assert list(before[family])==list(after[family])
        names.extend((family,n) for n in before[family])
    error2 = step2 = reset_error2 = 0.
    moment_error2 = reset_moment_error2 = moment_norm2 = 0.
    max_abs = max_local_spacing = 0.
    elements = changes = without_moments = cpu_equal = 0
    cpu_max_absolute_error = 0.
    for ident,(family,name) in zip(group['params'],names,strict=True):
        x, y = before[family][name], after[family][name]
        assert x.dtype==y.dtype==torch.float32
        if ident not in new_state:
            assert torch.equal(x,y)
            without_moments += 1
            continue
        old, new = old_state[ident], new_state[ident]
        assert int(old['step']) == step-1 and int(new['step'])==step
        m, v = new['exp_avg'].double(), new['exp_avg_sq'].double()
        x64, y64 = x.double(), y.double()
        def update(m1, m2, t):
            return x64*(1-lr*group['weight_decay']) - (lr/(1-b1**t))*m1/(m2.sqrt()/(1-b2**t)**0.5+group['eps'])
        predicted = update(m,v,step)
        denominator = new['exp_avg_sq'].sqrt().div_((1-b2**step)**0.5).add_(group['eps'])
        cpu_update = x.clone().mul_(1-lr*group['weight_decay']).addcdiv_(
            new['exp_avg'],denominator,value=-lr/(1-b1**step))
        cpu_equal += int(torch.count_nonzero(cpu_update.view(torch.int32)==y.view(torch.int32)))
        cpu_max_absolute_error = max(cpu_max_absolute_error,float((cpu_update-y).abs().max()))
        # Counterfactual: recover this update's gradient and start fresh Adam moments.
        grad = (m-b1*old['exp_avg'].double())/(1-b1)
        restarted = update((1-b1)*grad,(1-b2)*grad.square(),1)
        predicted_v = b2*old['exp_avg_sq'].double() + (1-b2)*grad.square()
        reset_v = (1-b2)*(m/(1-b1)).square()
        moment_error2 += float((v-predicted_v).square().sum())
        reset_moment_error2 += float((v-reset_v).square().sum())
        moment_norm2 += float(v.square().sum())
        error = (predicted-y64).abs()
        spacing = (torch.nextafter(y,torch.full_like(y, float('inf')))-y).double()
        assert torch.isfinite(error).all() and (spacing>0).all()
        max_abs = max(max_abs,float(error.max()))
        max_local_spacing = max(max_local_spacing,float((error/spacing).max()))
        error2 += float(error.square().sum())
        step2 += float((x64-y64).square().sum())
        reset_error2 += float((restarted-y64).square().sum())
        changes += int(torch.count_nonzero(x!=y))
        elements += y.numel()
    assert step2>0 and error2<reset_error2 and moment_error2<reset_moment_error2
    rng = {}
    for k in ('python','numpy','cpu','cuda'):
        left, right = before['rng'][k], after['rng'][k]
        assert left is not None and right is not None
        rng[k] = bool(torch.equal(left,right) if torch.is_tensor(left) else left==right)
    result = dict(steps=[step-1,step],sha256=[sha(p) for p in paths], worker_start=meta['start']['at'],
        pid=meta['start']['pid'], initialization=inits[0], next_batch=draws,task_counts=data['task_counts'],
        learning_rate=lr, adam_parameter_states=len(new_state), unchanged_parameters_without_moments=without_moments,
        elements=elements, changed_elements=changes, max_absolute_error=max_abs,max_error_in_local_float32_spacings=max_local_spacing,
        cpu_float32_bit_equal_elements=cpu_equal, cpu_float32_max_absolute_error=cpu_max_absolute_error,
        second_moment_relative_error=(moment_error2/moment_norm2)**0.5,
        zero_history_second_moment_relative_error=(reset_moment_error2/moment_norm2)**0.5,
        actual_update_l2=step2**0.5, independent_relative_error=(error2/step2)**0.5,
        reset_adam_relative_error=(reset_error2/step2)**0.5,rng_equal_across_update=rng)
    write(RESULT,result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    if args.capture:
        capture()
    else:
        sys.path.insert(0,str(HERE))
        verify()
