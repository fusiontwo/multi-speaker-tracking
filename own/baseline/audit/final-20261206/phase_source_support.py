"""Match the source ranges seen by the working four-channel training stream on fixed room geometries."""
from pathlib import Path
import sys,time
import jax.numpy as jnp
import numpy as np
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
import phase as P
from phase_room_audio import RoomAudio
R=P.R

def source_variant(b,prior,radius_fraction,elevation_fraction):
    if radius_fraction==elevation_fraction==1:return b
    truth=b['truth'].copy();active=b['keep_s'].astype(bool)
    truth[active,1]*=elevation_fraction
    truth[active,2]=prior[active]+radius_fraction*(truth[active,2]-prior[active])
    grids=R.grids();lab=b['lab'].copy()
    for k in (1,2):
        lab[active,k]=np.abs(truth[active,k,None]-grids[k][None,:]).argmin(axis=1)
    return dict(b,truth=truth,lab=lab)

def main():
    out=P.OUT/'source-support.json'
    if out.exists():return
    started=time.monotonic()
    s,template=P.native.setup()
    fn=R.make_fns(s['gd'],s['rest'],s['hp'],s['ut'])
    room=RoomAudio(P,fn)
    parent=P.OUT/'geometry-curriculum/channel_order-endpoint.npz'
    params,_=R.tree_load(parent,template)
    win=R.Window();win.shards={0:R.load_shard(R.VALBANK)}
    win.keys=[0];win.counts=[len(win.shards[0]['length'])]
    pool=R.load_pool(R.val_pool_files())
    rng=np.random.default_rng([R.SEED_VAL,4,0])
    aux=np.random.default_rng(120708)
    init=time.monotonic()-started;t=time.monotonic()
    results={};grids=R.grids()
    for _ in range(R.CFG['val_per_mics']//128):
        b=R.assemble(rng,4,128,win,pool,None)
        prior=aux.uniform(1,3,128)
        for kind,ef in [('prior_range_and_elevation',0.),('prior_range_native_elevation',1.)]:
            v=source_variant(b,prior,0.,ef);active=v['keep_s'].astype(bool)
            az,el,dist,_,pred,*_=fn['eval_wave'](params,room.direct(v),jnp.asarray(v['mpe']),jnp.asarray(v['lab']))
            errors=R.circ(grids[0][np.asarray(pred)[active]],v['truth'][active,0])
            r=results.setdefault(kind,dict(n=0,mae=0.,hits=0,ce=np.zeros(3)))
            r['n']+=len(errors);r['mae']+=float(errors.sum());r['hits']+=int(sum(errors<=10))
            r['ce']+=np.stack([np.asarray(a)[active] for a in (az,el,dist)]).sum(1)
    original=P.read(P.OUT/'registered-gate4/repeat-acoustic/paired-acoustics.json')['anechoic']
    for r in results.values():
        r['acc10']=100*r['hits']/r['n'];r['mae']/=r['n'];r['ce']=(r['ce']/r['n']).tolist()
    for new,old in [('native_range_native_elevation','direct'),('native_range_zero_elevation','flat_elevation_direct')]:
        row=next(x for x in original[old]['per_C'] if x['channels']==4)
        results[new]=dict(row,reused_existing=True)
        assert row['n']==results['prior_range_and_elevation']['n']
    R.write_json(out,dict(parent=str(parent),development='same four-channel speech/room order',results=results,
                 optimizer_updates=0,initialization_seconds=init,inference_evaluation_seconds=time.monotonic()-t))
if __name__=='__main__':main()
