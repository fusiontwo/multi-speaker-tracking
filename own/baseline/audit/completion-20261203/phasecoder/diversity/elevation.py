"""A matched two-by-two learnability experiment on true auxiliary labels and talker diversity."""
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import minimal as m
from minimal import R,src,np,jax,jnp,nnx,optax
OUT=HERE/'elevation'
VIEWS=((0,-90),(0,90),(45,-90),(45,90))


def corpus(dry,yaw,render,hp,utils):
    C=len(dry)
    elevation,bearings=np.array(VIEWS).T
    az,el=np.deg2rad([bearings,elevation])
    points=2*np.stack([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)],1)
    np.testing.assert_allclose(np.rad2deg(np.arcsin(points[:,2]/np.linalg.norm(points,axis=1))),elevation,atol=1e-12)
    ids=np.repeat(np.arange(4),C)
    xyz=np.repeat(m.rings([yaw]),len(ids),axis=0)
    dist=np.linalg.norm(points[ids,None]-xyz,axis=-1).astype('f4')
    allwaves=[];allf=[]
    for i in range(0,len(ids),8):
        wave=render(dry[np.arange(i,min(i+8,len(ids)))%C],dist[i:i+8])
        allwaves.append(np.asarray(wave))
        allf.append(np.asarray(utils.get_mag_phase_features(wave,hparams=hp)))
    azg,elg,dg=R.grids()
    label=np.stack([np.abs(azg[None]-bearings[ids,None]).argmin(1),np.abs(elg[None]-elevation[ids,None]).argmin(1),
        np.full(len(ids),np.abs(dg-2).argmin())],1).astype('i4')
    return dict(f=np.concatenate(allf),w=np.concatenate(allwaves),m=R.mpe_batch(xyz).astype('f4'),
        xyz=xyz,lab=label,truth=bearings[ids],cell=ids)


def physical(data):
    i,j=np.triu_indices(4,1)
    a=np.deg2rad(np.arange(-180,180))
    points=np.stack([2*np.stack([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.full_like(a,np.sin(e))],1)
                     for e in (0,np.pi/4)])
    hits=0
    for wav,xyz,truth in zip(data['w'],data['xyz'],data['truth'],strict=True):
        lags=src.gcc(wav,xyz,i,j)
        if lags is not None:
            bank=src.pair_delays(points,xyz,i,j)
            direction=np.square(bank-lags).mean(-1).min(0).argmin()-180
            hits+=int(src.angle_error(direction,truth)<=10)
    return dict(n=len(data['w']),hits=hits)


def main():
    assert jax.default_backend()=='cpu' and R.MIC_LAYOUT=='repeat'
    OUT.mkdir(exist_ok=True)
    hp,gd,initial,rest,utils=R.build(R.SMALL,seed=0)
    render=src.renderer()
    dry,tr=m.speech(R.train_pool_files(9,900),128)
    dev,dr=m.speech(R.val_pool_files(600),12)
    prior=src.read(HERE.parent/'minimal/contexts.json')
    assert tr[:16]==prior['train'] and dr==prior['dev']
    assert len({r[0].split('/')[1] for r in tr})==128 and {r[0].split('/')[1] for r in tr}.isdisjoint(r[0].split('/')[1] for r in dr)
    cfg=R.tb.sha256(HERE/'elevation-registration.md')
    rng=np.random.default_rng(202612040228)
    cells=np.stack([rng.permutation([0,0,1,1,2,2,3,3]) for _ in range(600)])
    draws=rng.random((600,8))
    enroll_hash=hashlib.sha256(cells.tobytes()+draws.tobytes()).hexdigest()
    roster=dict(train=tr,dev=dr,protocol=cfg,schedule=enroll_hash)
    path=OUT/'roster.json'
    if path.exists():assert src.read(path)==roster
    else:m.save(path,roster)
    data=corpus(dry,0,render,hp,utils)
    val=corpus(dev,0,render,hp,utils)
    old=m.corpus(dev,m.rings([0]),m.TWO,render,hp,utils)
    np.testing.assert_array_equal(old['w'],val['w'][:24])
    np.testing.assert_array_equal(old['lab'],val['lab'][:24])
    positive=physical(val)
    loader,config,_,_=R.import_official()
    large=loader.load_model(checkpoint_path=R.tb.CKPT,hparams=config.HParams())
    def evaluate(fn,d,geometry=None):
        out=np.concatenate([np.asarray(fn(d['f'][i:i+8],(d['m'] if geometry is None else geometry)[i:i+8])) for i in range(0,len(d['f']),8)])
        pred=out.argmax(1)
        forced=out[:,:37].argmax(1)
        correct=(src.angle_error(10*forced-180,d['truth'])<=10)
        hit=correct&(pred!=37)
        per=[float(hit[d['cell']==c].mean()) for c in range(4)]
        return dict(n=len(pred),hits=int(hit.sum()),forced=int(correct.sum()),worst=min(per),cells=per,
                    hist=np.bincount(pred,minlength=38).tolist(),classes=pred.tolist())
    rel=evaluate(jax.jit(lambda f,g:R.forward_logits(large,f,g)[0]),val)
    m.save(OUT/'controls.json',dict(time_delay=positive,release=rel,old_wave_equal=24))
    del large
    lr=optax.join_schedules([optax.linear_schedule(0.,1e-4,2000),optax.constant_schedule(1e-4)],[2000])
    tx=optax.adamw(lr,**R.CFG['adamw'])
    @jax.jit
    def advance(p,state,f,g,lab):
        def loss(q):
            az,di,el,_=R.forward_logits(nnx.merge(gd,q,rest),f,g)
            ce=jnp.stack([optax.softmax_cross_entropy_with_integer_labels(x,lab[:,k]).mean() for k,x in enumerate((az,el,di))])
            return ce[0]+ce[1]+.5*ce[2],ce
        (_,heads),grad=jax.value_and_grad(loss,has_aux=True)(p)
        delta,state=tx.update(grad,state,p)
        return optax.apply_updates(p,delta),state,heads
    infer=jax.jit(lambda p,f,g:R.forward_logits(nnx.merge(gd,p,rest),f,g)[0])
    outcomes={}
    for count in (16,128):
        ids=cells*128+(draws*count).astype('i4')
        sample=np.arange(512)%128<count
        pool={k:v[sample] for k,v in data.items()}
        for mode in ('physical','constant'):
            name=f'{mode}-{count}'
            folder=OUT/name
            folder.mkdir(exist_ok=True)
            binding=dict(design=cfg,code=R.tb.sha256(Path(__file__)),roster=R.tb.sha256(path),
                         sample_indices=hashlib.sha256(ids.tobytes()).hexdigest(),mode=mode,backend='cpu-fp32',batch=8)
            if (folder/'binding.json').exists():assert src.read(folder/'binding.json')==binding
            else:m.save(folder/'binding.json',binding)
            if (folder/'result.json').exists():
                record=src.read(folder/'result.json')
                assert record['sha256']==R.tb.sha256(folder/'resume.npz')
                outcomes[name]=record
                continue
            saved=folder/'resume.npz'
            template=(initial,tx.init(initial),jnp.asarray(0,'i4'))
            p,state,cursor=R.tree_load(saved,template) if saved.exists() else template
            n0=int(cursor)
            start=time.monotonic()
            for k in range(n0,600):
                ix=ids[k]
                lab=data['lab'][ix].copy()
                assert set(np.unique(lab[:,1],return_counts=True)[1])=={4}
                if mode=='constant':lab[:,1]=8
                p,state,heads=advance(p,state,data['f'][ix],data['m'][ix],lab)
                assert np.isfinite(np.asarray(heads)).all()
                R.tree_save(saved,(p,state,jnp.asarray(k+1,'i4')))
                if (k+1)%50==0:
                    m.save(folder/'progress.json',dict(update=k+1,next_sample=8*(k+1),head_losses=np.asarray(heads).tolist(),
                            steps_min=(k+1-n0)*60/(time.monotonic()-start)))
            test=lambda d,geom=None:evaluate(lambda f,g:infer(p,f,g),d,geom)
            train,val_score=test(pool),test(val)
            passed=lambda a:a['hits']>=.9*a['n'] and a['worst']>=.75
            admitted=mode=='physical' and passed(train) and passed(val_score) and positive['hits']>=positive['n']*.95 and rel['forced']>=rel['n']*.90
            record=dict(train=train,val=val_score,passed=admitted,step=600,sha256=R.tb.sha256(saved),binding=binding)
            if admitted:
                roster6=src.read(HERE.parent/'polarity/roster.json')['held']
                fresh,fr=m.speech([R.LIBRI/r[0] for r in roster6],6)
                assert fr==roster6
                for yaw in (0,180):
                    d=corpus(fresh,yaw,render,hp,utils)
                    record[f'fresh_yaw{yaw}']=dict(correct_geometry=test(d),shuffled=test(d,np.roll(d['m'],1,axis=1)),physics=physical(d))
            m.save(folder/'result.json',record)
            outcomes[name]=record
    m.save(OUT/'result.json',dict(outcomes={k:{t:r[t] for t in ('train','val','passed','step','sha256')} for k,r in outcomes.items()},
                                 two_directions=True,official_paper_steps=0))

if __name__=='__main__':main()
