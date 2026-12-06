"""Intervene independently on the two slot-dependent additions of the released transformer."""
import inspect
from pathlib import Path
import sys
import time
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
import phase as P
from phase_room_audio import RoomAudio

def position_forward(R,coordinate_order,sequence_order):
    src=inspect.getsource(R.forward_logits)
    original='mic_positional_embedding = jnp.repeat(mic_positional_embedding, num_frames, axis=1)'
    grouped="""parts=jnp.split(mic_positional_embedding,2,axis=1)
        blocks=[jnp.repeat(g,num_frames,axis=1).reshape(batch_size,num_frames,4,-1) for g in parts]
        mic_positional_embedding=jnp.concatenate(blocks,axis=2).reshape(batch_size,num_frames*8,-1)"""
    if coordinate_order:
        assert src.count(original)==1
        src=src.replace(original,grouped)
    absolute='x = model.sin_embeddings(x)'
    remap="""offset=model.num_cls_tokens
    positions=offset+jnp.arange(num_frames)[:,None]*4+jnp.arange(num_mics)[None,:]%4
    ids=jnp.concatenate((jnp.arange(offset),positions.reshape(-1)))
    x=x+jnp.asarray(model.sin_embeddings.pe.value)[:,ids,:]"""
    if sequence_order:
        assert src.count(absolute)==1
        src=src.replace(absolute,remap)
    scope={'MIC_LAYOUT':'repeat'}
    exec(compile(src,str(Path(R.__file__)), 'exec'),scope)
    return scope['forward_logits']

def main(name):
    R=P.R
    folder=P.OUT/'channel-positions'
    folder.mkdir(exist_ok=True)
    out=folder/(name+'.json')
    if out.exists():return
    start=time.monotonic()
    scope,template=P.native.setup()
    fn=R.make_fns(scope['gd'],scope['rest'],scope['hp'],scope['ut'])
    room=RoomAudio(P,fn)
    win=R.Window();win.shards={0:R.load_shard(R.VALBANK)}
    win.keys=[0];win.counts=[len(win.shards[0]['length'])]
    voices=R.load_pool(R.val_pool_files())
    source=P.OUT/'transition-controls/azimuth-trunk/state.npz'
    if name=='public6m':
        cu,mh,_,ut=R.import_official()
        hp=mh.HParams();source=R.tb.CKPT
        gd,params,rest=nnx.split(cu.load_model(checkpoint_path=source,hparams=hp),nnx.Param,...)
    else:
        hp,gd,rest,ut=[scope[k] for k in ('hp','gd','rest','ut')]
        params,_=R.tree_load(source,template)
    def evaluator(forward):
        @jax.jit
        def call(param,wav,mpe):
            feat=ut.get_mag_phase_features(wav,hparams=hp)
            return forward(nnx.merge(gd,param,rest),feat,mpe)[0]
        return call
    names=('native','geometry_positions','absolute_positions','both')
    fns={k:evaluator(position_forward(R,i in (1,3),i in (2,3))) for i,k in enumerate(names)}
    rng=np.random.default_rng([R.SEED_VAL,8,0])
    grid=R.grids()[0]
    rows={}
    init=time.monotonic()-start
    tick=time.monotonic()
    for _ in range(4):
        b=R.assemble(rng,8,128,win,voices,None)
        active=b['keep_s'].astype(bool)
        truth=b['truth'][active,0];labs=b['lab'][active,0]
        # For the four-channel official coordinate re-centering check, quantify
        # the resulting rotation of the true source direction independently.
        az,el=np.deg2rad(b['truth'][active,:2]).T;r=b['truth'][active,2]
        src=r[:,None]*np.stack((np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)),axis=1)
        local=src-b['mics'][active,:4].mean(1)
        localaz=np.rad2deg(np.arctan2(local[:,1],local[:,0]))
        for acoustic,w in [('direct',room.direct(b)),('room',fn['wave'](R.to_device(b)))]:
            wm=w[:,:,:4];m=b['mpe'][:,:4]
            ref=np.asarray(fns['native'](params,wm,m))[active]
            refids=ref[:,:R.NO_AZ].argmax(1)
            def record(key,v):
                ids=v[:,:R.NO_AZ].argmax(1)
                err=R.circ(grid[ids],truth)
                bad=v.copy();bad[np.arange(len(v)),labs]=-np.inf
                row=rows.setdefault(acoustic+'/'+key,dict(n=0,hits=0,local_hits=0,abs_error=0.,changed=0,raw_diff=0.,margin=0.,origin_shift=0.))
                row['n']+=len(err);row['hits']+=int(sum(err<=10));row['abs_error']+=float(err.sum())
                row['changed']+=int(sum(ids!=refids));row['raw_diff']+=float(np.abs(ref-v).mean(1).sum())
                row['margin']+=float((v[np.arange(len(v)),labs]-bad.max(1)).sum())
                row['local_hits']+=int(sum(R.circ(grid[ids],localaz)<=10))
                row['origin_shift']+=float(R.circ(truth,localaz).sum())
            centered=R.mpe_batch(b['mics'][:,:4]).astype('f4')
            record('four_centered',np.asarray(fns['native'](params,wm,centered))[active])
            for case,wav,mpe in [('four_twice',jnp.tile(wm,(1,1,2)),np.tile(m,(1,2,1))),('eight',w,b['mpe'])]:
                for key,f in fns.items():
                    record(case+'/'+key,np.asarray(f(params,wav,mpe))[active])
    native=P.read(P.OUT/'channel-count'/(name+'.json'))['results']
    for key,row in rows.items():
        n=row['n']
        row.update(acc10=100*row['hits']/n,mae=row.pop('abs_error')/n,raw_logit_mae_vs_four=row.pop('raw_diff')/n)
        row['margin']/=n;row['mean_origin_shift_degrees']=row.pop('origin_shift')/n
        hits=row.pop('local_hits')
        if key.endswith('four_centered'):row['acc10_in_subset_frame']=100*hits/n
        if key.endswith('/native'):
            assert row['hits']==native[key.rsplit('/',1)[0]]['hits']
    R.write_json(out,dict(model=name,checkpoint=str(source),same_477_speech_frames=True,results=rows,
                          initialization_seconds=init,inference_evaluation_seconds=time.monotonic()-tick,
                          diagnostic_only=True,updates=0))
if __name__=='__main__':main(sys.argv[1])
