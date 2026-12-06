"""Match the utterance, eight-microphone room and source across channel-count interventions."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
import phase as P
from phase_room_audio import RoomAudio

def main(name):
    folder=P.OUT/'channel-count'
    folder.mkdir(exist_ok=True)
    out=folder/(name+'.json')
    if out.is_file():return
    start=time.monotonic()
    R=P.R
    scope,template=P.native.setup()
    fn=R.make_fns(scope['gd'],scope['rest'],scope['hp'],scope['ut'])
    room=RoomAudio(P,fn)
    win=R.Window()
    win.shards={0:R.load_shard(R.VALBANK)}
    win.keys=[0];win.counts=[len(win.shards[0]['length'])]
    voices=R.load_pool(R.val_pool_files())
    source=P.OUT/'transition-controls/azimuth-trunk/state.npz'
    if name=='public6m':
        cu,mh,_,ut=R.import_official()
        hp=mh.HParams()
        source=R.tb.CKPT
        model=cu.load_model(checkpoint_path=source,hparams=hp)
        gd,params,rest=nnx.split(model,nnx.Param,...)
    else:
        hp,gd,rest,ut=[scope[k] for k in ('hp','gd','rest','ut')]
        params,_=R.tree_load(source,template)
    @jax.jit
    def logits(params,waves,coords):
        model=nnx.merge(gd,params,rest)
        feat=ut.get_mag_phase_features(waves,hparams=hp)
        az=R.forward_logits(model,feat,coords)[0]
        return az
    rng=np.random.default_rng([R.SEED_VAL,8,0])
    g=R.grids()[0]
    rows={}
    init=time.monotonic()-start
    tick=time.monotonic()
    # The common reference frame remains at the full array centre. Equal
    # duplications preserve the same four sounds and coordinates exactly.
    for _ in range(4):
        b=R.assemble(rng,8,128,win,voices,None)
        active=b['keep_s'].astype(bool)
        inds=np.arange(8)
        layouts={'four':inds[:4],'four_other':inds[4:],'four_twice':np.tile(inds[:4],2),
                 'four_adjacent_copies':np.repeat(inds[:4],2),'eight':inds,'eight_permuted':inds[[6,3,0,5,2,7,4,1]]}
        for acoustic,wave in [('direct',room.direct(b)),('room',fn['wave'](R.to_device(b)))]:
            pred={}
            for key,ix in layouts.items():
                pred[key]=np.asarray(logits(params,wave[:,:,ix],b['mpe'][:,ix]))[active]
            # Separate eight genuine mics from an eight-slot input with four duplicated ones.
            # Mean posterior over disjoint views is an inference diagnostic only.
            p=[np.asarray(jax.nn.softmax(pred[k],axis=1)) for k in ('four','four_other')]
            pred['two_four_views']=np.log(np.maximum((p[0]+p[1])*.5,1e-30))
            ref=pred['four'][:,:R.NO_AZ].argmax(1)
            for k,v in pred.items():
                ids=v[:,:R.NO_AZ].argmax(1)
                truth=b['truth'][active,0]
                correct=b['lab'][active,0]
                err=R.circ(g[ids],truth)
                wrong=v.copy();wrong[np.arange(len(v)),correct]=-np.inf
                margin=v[np.arange(len(v)),correct]-wrong.max(1)
                row=rows.setdefault(acoustic+'/'+k,dict(n=0,hits=0,abs_error=0.,emitted=0,changed_from_four=0,margin_sum=0.,logit_mae_sum=0.))
                row['n']+=len(err);row['hits']+=int(sum(err<=10));row['abs_error']+=float(err.sum())
                row['emitted']+=int(sum(v.argmax(1)!=R.NO_AZ));row['changed_from_four']+=int(sum(ids!=ref))
                row['margin_sum']+=float(margin.sum())
                if k!='two_four_views':row['logit_mae_sum']+=float(np.abs(v-pred['four']).mean(axis=1).sum())
    for key,row in rows.items():
        n=row['n'];row.update(acc10=100*row['hits']/n,mae=row.pop('abs_error')/n,margin=row.pop('margin_sum')/n)
        diff=row.pop('logit_mae_sum');row['logit_mae_vs_four']=None if 'views' in key else diff/n
    R.write_json(out,dict(model=name,checkpoint=str(source),room_validation_seed=[R.SEED_VAL,8,0],
                same_reference_origin=True,updates=0,registered_gate=False,results=rows,initialization_seconds=init,
                inference_evaluation_seconds=time.monotonic()-tick))
if __name__=='__main__':main(sys.argv[1])
