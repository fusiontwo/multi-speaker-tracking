"""Matched target/enrollment supervision arms using the existing fixed-array trainer."""
import argparse
import os
import random
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
ARMS=('single','paired','corrected')
STAGES=('one','four','levels','natural')
INTERVALS=(128,384,768,1280,1896)


def run(arm, stage, stop, check, holdout=False, save_until=None):
    if arm=='corrected':
        sys.path.insert(0,str(ROOT/'audit/spatex-full-pair-training/direction/corrected'))
        import local
        local.modules()
    sys.path.insert(0,str(HERE))
    import functional as f
    from functional import s, torch, np
    from src.training.dataset import model_auxiliary_kwargs
    cfg=s.read(s.CFG)
    meta=s.read(s.HERE/'preflight.json')
    scenes=f.scene_table('gate',meta)
    counts=dict(one=1,four=4,levels=16,natural=16)
    width=counts[stage]
    natural=stage=='natural'

    def draw(i,j):
        ix=(4*i+j//2)%width
        target=(i+j)%2
        level=(-9,0,9)[(i+j//2)%3] if stage=='levels' else 0
        scene=scenes[ix]
        b,images=f.batch(scene,target,level,natural,False)
        if arm!='single':b['enrollment']=scene['enrollments'][0]
        if arm=='corrected':b['enrolled_activity_target']=images[:1]
        return b, (ix,target,level)

    def evaluate(model, panel, indices, levels, natural_levels):
        rows = f.evaluate(model, panel, indices, levels, natural_levels)
        for row in rows:
            scene = panel[row['scene']]
            sample, images = f.batch(scene, 0, row['level'], natural_levels, False)
            mixture = sample['mixture'][0, 0].double().numpy()
            mix_scores = [float(f.si_snr(mixture, source)) for source in images[:, 0].double().numpy()]
            row['mixture_si_snr'] = mix_scores
            row['requested_si_snri'] = [row['si_snr'][target][target] - mix_scores[target] for target in (0, 1)]
            assert np.isfinite(row['requested_si_snri']).all()
        return rows

    if check:
        for i in (0,1):
            for j in range(0,8,2):
                left,a=draw(i,j)
                right,b=draw(i,j+1)
                assert a[0]==b[0] and a[1]!=b[1] and a[2]==b[2]
                assert torch.equal(left['mixture'],right['mixture']) and not torch.equal(left['target'],right['target'])
                assert not torch.equal(left['azim_vec'],right['azim_vec'])
                assert torch.equal(left['enrollment'],right['enrollment'])==(arm!='single')
                if arm=='corrected':
                    assert torch.equal(model_auxiliary_kwargs(left)['enrolled_activity_target'],model_auxiliary_kwargs(right)['enrolled_activity_target'])
        print(arm, stage, 'target and enrollment routing verified');return

    assert torch.cuda.device_count()==1 and cfg['gradient_accumulation_steps']==cfg['batch_size']==8
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.70)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    f.overlay.apply_block_checkpointing()
    model=f.net.Net(**cfg['model_params']).cuda()
    opt=f.net.optimizer(model,**cfg['optim'])
    scaler=torch.amp.GradScaler('cuda')
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**cfg['lr_sched'])
    base=f.OUT.parent/'matched-supervision'
    folder=base/arm/stage
    folder.mkdir(exist_ok=True,parents=True)
    prior=folder/'checkpoint.pt'
    design=dict(protocol=s.sha(HERE/'matched-registration.md'),script=s.sha(Path(__file__)),
        fixtures=s.sha(s.HERE/'preflight.json'),config=s.sha(s.CFG),parent=s.HOLD,
        native=s.sha(Path(f.net.__file__)),helper=s.sha(Path(f.__file__)),arm=arm,device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),cuda=torch.version.cuda,stage=stage)
    stage_ix=STAGES.index(stage)
    curve=[]
    if prior.exists() or stage_ix:
        previous=prior if prior.exists() else base/arm/STAGES[stage_ix-1]/'checkpoint.pt'
        cp=torch.load(previous,map_location='cpu',weights_only=False)
        assert all(cp['binding'][k]==v for k,v in design.items() if k!='stage')
        expected_stage=stage if prior.exists() else STAGES[stage_ix-1]
        assert cp['binding']['stage']==expected_stage
        if prior.exists():
            curve=cp.get('training_curve',[])
        model.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer'])
        sched.load_state_dict(cp['scheduler']);scaler.load_state_dict(cp['scaler'])
        torch.set_rng_state(cp['cpu_rng']);torch.cuda.set_rng_state(cp['gpu_rng'])
        random.setstate(cp['python_rng']);np.random.set_state(cp['numpy_rng'])
        tracked=cp['samples'];global_step=cp['global_step']
        i=cp['stage_step'] if prior.exists() else 0
        used=cp['active_seconds'] if prior.exists() else 0.
        del cp
    else:
        cp=s.get_pt(s.INPUT/'hold3.pt',s.HOLD)
        model.load_state_dict(cp['model_state_dict']);opt.load_state_dict(cp['optim_state_dict'])
        if 'lr_sched_state_dict' in cp:
            sched.load_state_dict(cp['lr_sched_state_dict'])
        scaler.load_state_dict(cp['scaler_state_dict'])
        global_step=2840;tracked=0;i=0;used=0.
        del cp
    assert tracked==(global_step-2840)*8 and i<=stop
    if holdout:
        assert natural and prior.is_file() and i == stop
        selection = s.read(base/'holdout-selection.json')
        assert selection['step'] == stop and selection['checkpoints'][arm] == s.sha(prior)
        dest = folder/'independent-holdout.json'
        identity = dict(step=stop, checkpoint_sha=selection['checkpoints'][arm],
                        selection_sha=s.sha(base/'holdout-selection.json'), inputs_sha=s.sha(HERE/'fresh-inputs.json'))
        if dest.exists():
            assert s.read(dest)['identity'] == identity
            return
        fresh = []
        for entry in s.read(HERE/'fresh-inputs.json')['rows']:
            item = s.get_pt(Path(entry['path']), entry['sha256'])
            item['enrollments'] = (item['batch']['enrollment'], None)
            fresh.append(item)
        rows = evaluate(model, fresh, range(16), (0,), True)
        s.dump(dest, dict(identity=identity, rows=rows, official_updates=0))
        return
    ledger=folder/'progress.json'
    start=time.monotonic()
    if save_until is not None and (holdout or not 0 < save_until < stop):
        raise ValueError('A checkpoint slice must precede its registered evaluation')
    while i < (stop if save_until is None else save_until):
        tick=time.monotonic()
        if used+tick-start>=12*3600:
            if not prior.is_file():
                raise RuntimeError('Missing committed checkpoint at the budget boundary')
            s.dump(folder/'budget.json',dict(binding=design,stage_step=i,requested_step=stop,
                global_step=global_step,samples=tracked,active_seconds=used+tick-start,
                checkpoint_sha=s.sha(prior),checkpoint=str(prior)))
            raise SystemExit(72)
        batch,ids=zip(*(draw(i,j) for j in range(8)))
        torch.manual_seed(81000+global_step)
        torch.cuda.manual_seed_all(81000+global_step)
        opt_before={int(v['step']) for v in opt.state.values()}
        assert opt_before=={global_step}
        torch.cuda.reset_peak_memory_stats()
        r=f.train.train_epoch_accumulated(model,torch.device('cuda'),opt,batch,None,None,
            scaler=scaler,accumulation_steps=8,use_amp=True,amp_dtype=torch.float16,is_main_process=False,
            grad_clip_norm=cfg['grad_clip_norm'],fail_on_nonfinite=True,skip_nonfinite_gradients=False)
        torch.cuda.synchronize()
        train_seconds=time.monotonic()-tick
        i+=1;global_step+=1;tracked+=8
        assert {int(v['step']) for v in opt.state.values()}=={global_step} and np.isfinite(r['loss'])
        actual=dict(stage_step=i,global_step=global_step,samples=tracked,active_seconds=used+time.monotonic()-start,
            loss=r['loss'],last_batch=ids,train_seconds=train_seconds,peak_cuda_bytes=torch.cuda.max_memory_allocated())
        curve.append(dict(step=i,loss=actual['loss'],seconds=train_seconds))
        s.save_pt(prior,dict(**actual,training_curve=curve,binding=design,model=model.state_dict(),optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),scaler=scaler.state_dict(),cpu_rng=torch.get_rng_state(),
            gpu_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state()))
        s.dump(ledger,dict(**actual,checkpoint_bytes=prior.stat().st_size,update_with_commit_seconds=time.monotonic()-tick))
    if save_until is not None:
        return
    resultfile=folder/f'eval-{stop}.json'
    if resultfile.exists():
        result=s.read(resultfile)
        assert result['binding']==design and result['checkpoint_sha']==s.sha(prior)
        return
    rows=evaluate(model,scenes,range(width),(-9,0,9) if stage=='levels' else (0,),natural)
    joint=sum(r['joint'] for r in rows)
    quiet=[r for r in rows if r['quiet_correct'] is not None]
    hits=sum(r['quiet_correct'] for r in quiet)
    passed=(joint==len(rows) if width<=4 else joint>=.75*len(rows) and hits>=.75*len(quiet))
    result=dict(binding=design,rows=rows,step=i,joint=joint,quiet=hits,quiet_n=len(quiet),passed=passed,
        checkpoint_sha=s.sha(prior),official_updates=0)
    if stage=='levels' and passed:
        held=evaluate(model,f.scene_table('validation',meta),range(16),(-9,0,9),False)
        quiet=[r for r in held if r['quiet_correct'] is not None]
        result['validation']=held
        result['passed']=sum(r['joint'] for r in held)>=.75*len(held) and sum(r['quiet_correct'] for r in quiet)>=.75*len(quiet)
    if stage=='natural' and arm=='single':
        dev=evaluate(model,f.scene_table('validation',meta),range(16),(0,),True)
        result['development']=dev
        result['development_passed']=sum(r['joint'] for r in dev)>=12 and sum(bool(r['quiet_correct']) for r in dev)>=12
    s.dump(resultfile,result)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=ARMS);parser.add_argument('stage',choices=STAGES)
    parser.add_argument('stop',type=int,choices=INTERVALS);parser.add_argument('--check',action='store_true')
    parser.add_argument('--holdout',action='store_true')
    parser.add_argument('--save-until',type=int)
    a=parser.parse_args()
    run(a.arm,a.stage,a.stop,a.check,a.holdout,a.save_until)
