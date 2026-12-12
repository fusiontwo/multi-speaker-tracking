"""Continue the two Adam 750 controls under the native CUDA AMP scaler and score their saved endpoints."""
import copy
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spatex_rank_continuation import (ARMS, EPOCH, ROOT, SOURCE, TREE, InterleavedRanks, ReplicaState,
                                      dataset, evaluate, f, network_TACDeFTAN2, s, torch, train)

RESULT = HERE/'spatex-amp-continuation.json'
SAVE = f.OUT.parent/'sprint-ddp-gradients-cuda'


def main():
    import pyroomacoustics as pra
    # Reproduce both numerical reductions used to render the archived 64 CPU mixtures.
    pra.constants.set('num_threads',1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.711)
    dev = torch.device('cuda')
    cpu = s.read(HERE/'spatex-rank-continuation.json')
    gradient = s.read(HERE/'spatex-backward-scale-cuda.json')
    cfg = s.read(s.CFG)
    assert s.sha(s.CFG)==cpu['binding']['config']
    for rel,digest in SOURCE['source_after'].items():
        assert s.sha(TREE/rel)==digest==cpu['binding']['source'][rel]
    assert Path(dataset.__file__).resolve().is_relative_to(TREE.resolve())
    weights = s.read(HERE.parent/'completion-20261203/resources/training-costs.json')['fixed4']['epochs'][1]['checkpoint']
    parent = s.get_pt(Path(weights['path']),weights['sha256'])
    assert weights['sha256']==gradient['checkpoint']==cpu['binding']['checkpoint']
    assert parent['scaler_state_dict']['scale']==gradient['amp_scale']
    data = dataset.LibriSpeechTSEDataset(**cfg['train_data'],random_seed=cfg['random_seed'])
    data.set_epoch(EPOCH)
    sam = InterleavedRanks(data,8,cfg['random_seed'])
    sam.set_epoch(EPOCH)
    order = list(sam)[:64]
    assert order==cpu['binding']['order']
    epoch_seed = train._epoch_seed(cfg['random_seed'],EPOCH)
    seeds = [train._process_seed(epoch_seed,i) for i in range(8)]
    f.overlay.apply_block_checkpointing()
    SAVE.mkdir(parents=True,exist_ok=True)
    binding = dict(checkpoint=weights['sha256'],cpu_reference_sha256=s.sha(HERE/'spatex-rank-continuation.json'),
                   scale_control_sha256=s.sha(HERE/'spatex-backward-scale-cuda.json'),code=s.sha(Path(__file__)),
                   evaluation=s.sha(HERE/'spatex_transfer.py'),cfg=s.sha(s.CFG),source=SOURCE['source_after'],
                   torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
                   ranks=s.sha(ROOT/'tools/spatex_fixed4_compat/replica_accumulation.py'),order=order,
                   render_threads=dict(room=pra.constants.get('num_threads'),torch=torch.get_num_threads()))
    scenes=f.scene_table('validation',s.read(s.HERE/'preflight.json'))
    train.set_random_seed(epoch_seed,True,rank=0,deterministic=cfg['deterministic'])
    original=network_TACDeFTAN2.Net(**cfg['model_params']).to(dev)
    original.load_state_dict(parent['model_state_dict'])
    parent_rows=evaluate(original,scenes)
    del original
    results = {}
    for arm in ARMS:
        train.set_random_seed(epoch_seed,True,rank=0,deterministic=cfg['deterministic'])
        model=network_TACDeFTAN2.Net(**cfg['model_params']).to(dev).train()
        opt=network_TACDeFTAN2.optimizer(model,**cfg['optim'])
        scaler=torch.amp.GradScaler('cuda')
        replica=ReplicaState(dev,seeds,model)
        state_path=SAVE/f'{arm}.pt'
        history=[]
        if state_path.exists():
            saved=torch.load(state_path,weights_only=True,map_location='cpu')
            assert saved['arm']==arm and saved['binding']==binding
            assert saved['scheduler']==parent['lr_sched_state_dict']
            model.load_state_dict(saved['model'])
            opt.load_state_dict(saved['optimizer'])
            scaler.load_state_dict(saved['scaler'])
            replica.generators=saved['streams']
            history=saved['history']
            del saved
        else:
            model.load_state_dict(parent['model_state_dict'])
            opt.load_state_dict(copy.deepcopy(parent['optim_state_dict']))
            scaler.load_state_dict(parent['scaler_state_dict'])
        for step in range(len(history),8):
            ids=order[8*step:8*step+8]
            batch=[dataset.array_agnostic_collate_fn([data[i]]) for i in ids]
            stamps=[s.tensor_hash(item['mixture']) for item in batch]
            baseline=cpu['results'][arm]['history'][step]
            assert (ids,stamps)==(baseline['ids'],baseline['mixture_sha256'])
            before={int(v['step']) for v in opt.state.values()}
            assert before=={750+sum(r['updated'] for r in history)}
            torch.cuda.synchronize()
            start=time.monotonic()
            losses=[]
            scale=scaler.get_scale()
            opt.zero_grad(set_to_none=True)
            for rank,item in enumerate(batch):
                replica.begin(rank)
                mix,target,en,az,mask,xyz,_=dataset.unpack_batch(item,dev)
                with torch.autocast('cuda',dtype=torch.float16):
                    wave,loss=model(mix,target,en,az,mic_mask=mask,mic_xyz=xyz,
                                    **dataset.model_auxiliary_kwargs(item,dev))
                    loss=loss.mean()
                val=float(loss.detach())
                if not torch.isfinite(loss).item():
                    raise FloatingPointError((arm,step,rank,val))
                losses.append(val)
                scaler.scale(loss/8 if arm=='loss_first' else loss).backward()
                replica.finish(rank)
                del wave,loss
            if arm=='gradient_mean':
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(8)
            scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip_norm'])
            finite=bool(torch.isfinite(norm))
            if finite:
                scaler.step(opt)
                scaler.update()
            else:
                assert cfg['skip_nonfinite_gradients']
                opt.zero_grad(set_to_none=True)
                train.backoff_grad_scaler_on_global_nonfinite(scaler,dev,distributed=False)
            torch.cuda.synchronize()
            seconds=time.monotonic()-start
            after={int(v['step']) for v in opt.state.values()}
            assert after=={min(before)+int(finite)}
            history.append(dict(adam=min(after),updated=finite,ids=ids,mixture_sha256=stamps,
                                loss=losses,preclip_l2=float(norm) if finite else None,
                                scale_before=scale,scale_after=scaler.get_scale(),seconds=seconds))
            assert sum(not r['updated'] for r in history)<=cfg['max_nonfinite_gradient_skips_per_epoch']
            opt.zero_grad(set_to_none=True)
            s.save_pt(state_path,dict(binding=binding,arm=arm,model=model.state_dict(),optimizer=opt.state_dict(),
                                     scheduler=parent['lr_sched_state_dict'],
                                     scaler=scaler.state_dict(),streams=replica.generators,history=history))
            print(arm,min(after),round(seconds,2),flush=True)
        restored=torch.load(state_path,weights_only=True,map_location='cpu')
        model.load_state_dict(restored['model'])
        assert restored['history']==history
        assert restored['scheduler']==parent['lr_sched_state_dict']
        assert {int(v['step']) for v in restored['optimizer']['state'].values()}=={history[-1]['adam']}
        del restored, opt, scaler, replica
        rows=evaluate(model,scenes)
        results[arm]=dict(checkpoint_sha256=s.sha(state_path),gpu_training_seconds=sum(r['seconds'] for r in history),
                          history=history,quiet=sum(r['quiet'] for r in rows if r['level'] is not None),
                          natural_joint=sum(r['joint'] for r in rows if r['level'] is None),rows=rows)
        print(arm,'quiet',results[arm]['quiet'],'joint',results[arm]['natural_joint'],flush=True)
        del model
        torch.cuda.empty_cache()
    s.dump(RESULT,dict(binding=binding,results=results,parent_rows=parent_rows,official_training_steps=0,
                       development_scene_manifest=s.sha(s.HERE/'preflight.json')))


if __name__=='__main__':
    main()
