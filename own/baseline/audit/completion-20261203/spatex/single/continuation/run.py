"""Continue the two matched single-target CPU arms and score the sealed rosters."""
import hashlib
import importlib.util
import os
import random
from unittest.mock import patch
import sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import check
import training_route
sys.path.insert(0,str(HERE.parents[1]))
from paired_cpu import c, evaluate
from gates import collate
import overlay

EPOCH=2
PARENT_SHA='35e6745b525d733f2cb791e4a48bdc78d66f94641e1d1fbc0cbfe5e6283ddbb6'
PARENT=c.CFG.parent/'1.pt'
FRESH_SEED=202612031942
OUT=training_route.OUT/'bounded-epoch-2'
N=64
ACC=8


def dataset(module, cfg, split, seed, epoch):
    ds=module.LibriSpeechTSEDataset(**cfg[split],random_seed=seed,return_source_components=True)
    ds.set_epoch(epoch)
    return ds


def order(ds,cfg):
    generator_seed=check.train._process_seed(check.train._epoch_seed(cfg['random_seed'],EPOCH),0)
    generator=torch.Generator().manual_seed(generator_seed)
    loader=torch.utils.data.DataLoader(range(len(ds)),batch_size=1,shuffle=True,generator=generator)
    import itertools
    actual=[b.item() for b in itertools.islice(loader,N)]
    generator.manual_seed(generator_seed)
    torch.empty((),dtype=torch.int64).random_(generator=generator)
    assert actual==torch.randperm(len(ds),generator=generator)[:N].tolist()
    return actual


def population(fixed,cfg):
    samplers=[dataset(module,cfg,'train_data',cfg['random_seed'],EPOCH) for module in [check.dataset,fixed]]
    ids=order(samplers[0],cfg)
    rows=[]
    for uid in ids:
        rec=[]
        images=[]
        for module,ds in zip((check.dataset,fixed),samplers,strict=True):
            positions=[]
            add_source=check.pra.ShoeBox.add_source
            def capture(room,position,*args,**kwargs):
                positions.append(np.asarray(position).tolist())
                return add_source(room,position,*args,**kwargs)
            with patch.object(check.pra.ShoeBox,'add_source',capture):
                item,paths,errors,bearings=check.visit(module,ds,EPOCH,uid)
            assert len(positions)==3
            rec.append(dict(paths=paths,positions=positions,errors=errors,bearings=bearings,
                **{key:c.tensor_hash(item[key]) for key in ['mixture','azim_vec','target','enrollment','mic_xyz','mic_mask']}))
            images.append(item['source_components'])
        a,b=rec
        assert max(b['errors'])<1e-8 and all(a[k]==b[k] for k in ['paths','azim_vec','enrollment','mic_xyz','mic_mask'])
        same_images=[torch.equal(x,y) for x,y in zip(*images,strict=True)]
        # Interferer gain depends on target power. A moved target can rescale
        # an interferer even when that interferer's own position stays fixed.
        assert (a['positions']==b['positions'])==all(same_images),(uid,a['positions'],b['positions'],same_images)
        if a['positions'][0]==b['positions'][0]:
            assert same_images[0],uid
        assert all(same_images)==(a['mixture']==b['mixture']) and same_images[0]==(a['target']==b['target'])
        rows.append(dict(uid=uid,original=a,radial=b,same_images=same_images))
    return rows


def run_training(arm,module,cfg,rows,binding):
    folder=OUT/arm
    folder.mkdir(exist_ok=True)
    state_file=folder/'resume.pt'
    model=check.network_TACDeFTAN2.Net(**cfg['model_params'])
    opt=check.network_TACDeFTAN2.optimizer(model,**cfg['optim'])
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    sched=ReduceLROnPlateau(opt,**cfg['lr_sched'])
    if state_file.exists():
        state=torch.load(state_file,weights_only=False,map_location='cpu')
        assert state['binding']==binding and state['arm']==arm
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['py_rng'])
        updates=state['updates']
        assert state['cursor']==len(updates)*ACC
    else:
        state=c.get_pt(PARENT,PARENT_SHA)
        model.load_state_dict(state['model_state_dict'])
        opt.load_state_dict(state['optim_state_dict'])
        sched.load_state_dict(state['lr_sched_state_dict'])
        seed=check.train._epoch_seed(cfg['random_seed'],EPOCH)
        check.train.set_random_seed(seed,use_cuda=False,rank=0,deterministic=False)
        updates=[]
    del state
    assert {int(v['step']) for v in opt.state.values()}=={750+len(updates)}
    ds=dataset(module,cfg,'train_data',cfg['random_seed'],EPOCH)
    for i in range(len(updates),N//ACC):
        batches=[]
        for r in rows[i*ACC:(i+1)*ACC]:
            item=ds[r['uid']]
            assert all(c.tensor_hash(item[k])==r[arm][k] for k in ['mixture','azim_vec','target','enrollment','mic_xyz','mic_mask'])
            batches.append(collate([item]))
        norms=[]
        hooks=[p.register_hook(lambda g:norms.append(float(g.detach().norm())**2)) for name,p in model.named_parameters() if name.startswith('azim_embedding.')]
        try:
            metrics=check.train.train_epoch_accumulated(model,torch.device('cpu'),opt,batches,None,None,epoch=EPOCH,
                scaler=torch.amp.GradScaler('cpu',enabled=False),accumulation_steps=ACC,use_amp=False,is_main_process=False,
                grad_clip_norm=cfg['grad_clip_norm'],fail_on_nonfinite=True,skip_nonfinite_gradients=False)
        finally:
            for hook in hooks:hook.remove()
        assert {int(v['step']) for v in opt.state.values()}=={751+i}
        assert np.isfinite(metrics['loss']) and norms and np.isfinite(norms).all()
        updates.append(dict(global_step=751+i,loss=metrics['loss'],conditioning_grad_l2=float(np.sqrt(sum(norms))),
                            rng_sha256=c.tensor_hash(torch.get_rng_state())))
        c.save_pt(state_file,dict(arm=arm,binding=binding,model=model.state_dict(),optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),scaler_enabled=False,rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),
            py_rng=random.getstate(),cursor=(i+1)*ACC,updates=updates))
        c.dump(folder/'progress.json',updates)
    return model


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and c.sha(PARENT)==PARENT_SHA
    cfg=c.read(c.CFG)
    assert cfg['random_seed']==230 and cfg['gradient_accumulation_steps']==ACC
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    tree=training_route.prepare()
    spec=importlib.util.spec_from_file_location('bounded_radial_dataset',tree/training_route.DATA)
    fixed=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixed)
    assert Path(check.network_TACDeFTAN2.__file__).resolve()==(check.TREE/'src/training/network_TACDeFTAN2.py').resolve()
    overlay.apply_block_checkpointing()
    files=[HERE/'registration.md',Path(__file__),c.CFG,tree/training_route.DATA,Path(check.dataset.__file__),Path(check.network_TACDeFTAN2.__file__)]
    binding=hashlib.sha256(repr([PARENT_SHA,c.RELEASE,*map(c.sha,files)]).encode()).hexdigest()
    record=OUT/'population.json'
    if record.exists():
        saved=c.read(record)
        assert saved['binding']==binding
        rows=saved['rows']
    else:
        rows=population(fixed,cfg)
        c.dump(record,dict(binding=binding,rows=rows))
    assert len(rows)==len({r['uid'] for r in rows})==N
    changed=sum(not all(r['same_images']) for r in rows)
    if not changed:
        c.dump(HERE/'result.json',dict(binding=binding,changed=0,stage='null manipulation'))
        return
    results={}
    for arm in ('release85','original','radial'):
        if arm=='release85':
            model=check.network_TACDeFTAN2.Net(**cfg['model_params'])
            model.load_state_dict(c.get_pt(c.TREE/'checkpoints/spatex_variable.pt',c.RELEASE)['model_state_dict'])
            weights=c.RELEASE
        else:
            model=run_training(arm,{'original':check.dataset,'radial':fixed}[arm],cfg,rows,binding)
            weights=c.sha(OUT/arm/'resume.pt')
        results[arm]={}
        for split,module,key,seed in [('historical',check.dataset,'train_data',230),('fresh',fixed,'val_data',FRESH_SEED)]:
            sampler=dataset(module,cfg,key,seed,0)
            scenes=[c.render(sampler,i) for i in range(16)]
            group=dict(offset=1,rows=[dict(i=i,**c.record(s)) for i,s in enumerate(scenes)])
            folder=OUT/arm/split
            folder.mkdir(parents=True,exist_ok=True)
            group_file=OUT/(split+'-inputs.json')
            if group_file.exists():assert group==c.read(group_file)
            else:c.dump(group_file,group)
            results[arm][split]=evaluate(model,scenes,group,folder,binding+weights)
            del scenes
        c.dump(OUT/(arm+'-scores.json'),results[arm])
    s={a:{k:v['requested'] for k,v in splits.items()} for a,splits in results.items()}
    control=s['release85']['fresh']
    proof=dict(control=control['quiet']>=12 and control['joint']>=12,
        historic=s['radial']['historical']['normal']>=12 and s['radial']['historical']['switched']>=12,
        fresh=s['radial']['fresh']['quiet']>=12 and s['radial']['fresh']['joint']>=12,
        two_more_quiet=s['radial']['fresh']['quiet']-s['original']['fresh']['quiet']>=2)
    c.dump(HERE/'result.json',dict(binding=binding,changed=changed,matched_presentations=N,updates_per_arm=N//ACC,
        scored=s,criteria=proof,evidence_dir=str(OUT),parent_sha256=PARENT_SHA))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':
    main()
