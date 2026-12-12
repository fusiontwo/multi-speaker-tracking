"""Continue the successful spacing branch, introducing one geometric change per stage."""
from pathlib import Path
import json
import os
import signal
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import phase as P
from lease import lease_end,room_for_checkpoint

out=P.OUT/'geometry-curriculum'
read=P.read
out.mkdir(exist_ok=True)
stages=('radii','bearings','heights','channel_order')
limit=4000
stop=False
def signal_stop(*_):
    global stop
    stop=True

def microphones(geo,extra,stage,w,n):
    raw=P.G._gate3d_microphones(geo,n,4)
    ordered=P.ordered_array(raw)
    if stage=='channel_order':
        choose=extra.random(n)<w
        return np.where(choose[:,None,None],raw,ordered)
    flat=ordered.copy();flat[:,:,2]=0
    if stage=='heights':
        return flat*(1-w)+ordered*w
    theta=np.arctan2(ordered[:,0,1],ordered[:,0,0])[:,None]+np.arange(4)[None,:]*np.pi/2
    circles=np.stack([np.cos(theta),np.sin(theta),np.zeros_like(theta)],axis=-1)
    radii=np.linalg.norm(flat,axis=2,keepdims=True)
    radial=circles*radii
    radial-=radial.mean(axis=1,keepdims=True)
    if stage=='bearings':return (1-w)*radial+w*flat
    scaled=circles*.045*extra.uniform(.75,1.25,(n,1,1))
    return (1-w)*scaled+w*radial

def run():
    if (out/'done.json').exists():return
    deadline=lease_end()
    t=time.time()
    saved=read(P.OUT/'spacing/cursor.json')
    source=P.OUT/'spacing'/saved['file']
    evidence=read(P.OUT/'spacing/endpoint.json')
    params_scope,template=P.native.setup()
    P.R.MIC_LAYOUT='repeat'
    jax.config.update('jax_compilation_cache_dir',str(P.R.OUT/'jax-cache'))
    pool=P.R.load_pool(P.R.train_pool_files(9,900))
    panel,order=P.base.panel(params_scope,4,pool[600:])
    folder_cursor=out/'cursor.json'
    c=read(folder_cursor) if folder_cursor.exists() else None
    state=P.R.tree_load(out/c['file'] if c else source,template)
    streams=c or saved
    src,geo,aux=[P.generator(streams[k]) for k in ('source','geometry','variant')]
    total=c['updates'] if c else 0
    slot=c['slot'] if c else 1
    train_seconds=c['train_seconds'] if c else 0.
    @jax.jit
    def predict(params,wav,mic):
        model=params_scope['nnx'].merge(params_scope['gd'],params,params_scope['rest'])
        return P.R.forward_logits(model,params_scope['ut'].get_mag_phase_features(wav,hparams=params_scope['hp']),mic)[0]
    dev_seed=np.random.default_rng(83583)
    def cohort(stage,w):
        d=P.generator(np.random.default_rng(88738).bit_generator.state)
        e=np.random.default_rng(77862)
        labels=np.random.default_rng(91090)
        if stage=='raw':m=P.G._gate3d_microphones(d,512,4)
        else:m=microphones(d,e,stage,w,512)
        dry,dist,coords,truth,az=P.G._gate3d_source_scene(labels,m,pool[:600],P.R.grids())
        return np.asarray(params_scope['render'](dry,dist)),coords,truth[:,0],az
    raw_dev=cohort('raw',1)
    probe=cohort('radii',1)
    initial=read(out/'initial.json') if (out/'initial.json').exists() else None
    if initial is None:
        P.R.write_json(out/'initial.json',dict(parent=str(source),parent_adam=saved['adam_step'],
            spacing_dev_before=evidence['shape_development_parent']['acc10'],spacing_dev_after=evidence['shape_development_endpoint']['acc10'],
            native_dev=P.base.metrics(predict,state[0],raw_dev,order,True),radii_dev=P.base.metrics(predict,state[0],probe,order,True),
            schedule=list(stages),steps_each=limit,full_native_order_at_final=True))
    def timer(kind,start,**kw):
        with (out/'timing.jsonl').open('a') as f:print(json.dumps(dict(kind=kind,start=start,end=time.time(),**kw)),file=f)
    timer('initialization',t)
    step=params_scope['step']
    for ix,stage in enumerate(stages):
        if total<(ix*limit):raise RuntimeError('missing preceding stage')
        if (out/(stage+'.json')).exists():continue
        local=total-ix*limit
        losses=[];curves=[]
        while local<limit:
            if not losses and (stop or deadline-time.monotonic()<12):return
            if not losses and not room_for_checkpoint(out,source.stat().st_size+524288):raise SystemExit(75)
            tick=time.monotonic()
            m=microphones(geo,aux,stage,min(1.,(local+1)/2000),128)
            batch=P.G._gate3d_source_scene(src,m,pool[:600],P.R.grids())[:4]
            p,adam,loss=step(*state,*map(jnp.asarray,batch))
            cost=float(loss)
            train_seconds+=time.monotonic()-tick
            state=p,adam;total+=1;local+=1;losses.append(cost)
            if not (total%250==0 or total==1 or stop or deadline-time.monotonic()<12):continue
            raw=np.asarray(predict(p,params_scope['render'](*batch[:2]),batch[2]))
            hist=np.bincount(raw.argmax(1),minlength=raw.shape[1]).tolist()
            curves.append(dict(total=total,stage=stage,stage_step=local,mean_loss=float(np.mean(losses)),class_counts=hist))
            losses=[]
            t=time.time();slot=1-slot
            name=f'state-{slot}.npz'
            P.R.tree_save(out/name,state)
            P.R.write_json(out/f'curve-{total:05}.json',curves)
            curves=[]
            adam_step=next(int(v.count) for v in adam if hasattr(v,'mu'))
            assert adam_step==saved['adam_step']+total
            P.R.write_json(folder_cursor,dict(updates=total,stage=stage,stage_step=local,adam_step=adam_step,
                cumulative_new_samples=128*total,source=src.bit_generator.state,geometry=geo.bit_generator.state,
                variant=aux.bit_generator.state,slot=slot,file=name,train_seconds=train_seconds))
            timer('checkpoint',t,updates=total)
            if stop or deadline-time.monotonic()<12:return
        t=time.time()
        report=dict(stage=stage,updates=total,domain_dev=P.base.metrics(predict,state[0],cohort(stage,1),order,True),
                    raw_dev=P.base.metrics(predict,state[0],raw_dev,order,True))
        if ix+1==len(stages):
            report['unseen']=P.base.metrics(predict,state[0],panel['unseen'],order,True)
        end_ck=out/(stage+'-endpoint.npz')
        if not end_ck.exists():os.link(out/read(folder_cursor)['file'],end_ck)
        report['checkpoint']=str(end_ck)
        P.R.write_json(out/(stage+'.json'),report)
        timer('development',t)
        tail=[read(out/f'curve-{u:05}.json')[-1]['class_counts'] for u in range(total-750,total+1,250)]
        if np.count_nonzero(report['domain_dev']['class_counts'])==1 and all(np.count_nonzero(h)==1 for h in tail):
            P.R.write_json(out/'done.json',dict(stage=stage,updates=total,status='persistent collapse on development and four training batches',official_updates=0))
            return
    P.R.write_json(out/'done.json',dict(stage=stages[-1],updates=total,status='planned geometry curriculum complete',official_updates=0))

if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal_stop)
    run()
