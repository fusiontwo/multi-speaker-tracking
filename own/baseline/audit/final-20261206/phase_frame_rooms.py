"""Cross world/local-trained weights and coordinate convention on matched room development audio."""
from pathlib import Path
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
import phase as P
from phase_frame import local
from phase_room_audio import RoomAudio

def run():
    dest=P.OUT/'array-frame/rooms.json'
    if dest.exists():return
    start=time.time()
    s,template=P.native.setup()
    R=P.R
    grid=R.grids()[0]
    f=R.make_fns(s['gd'],s['rest'],s['hp'],s['ut'])
    room=RoomAudio(P,f)
    win=R.Window()
    win.shards={0:R.load_shard(R.VALBANK)}
    win.keys=[0];win.counts=[len(win.shards[0]['length'])]
    voices=R.load_pool(R.val_pool_files())
    models={}
    for name,folder in [('world','matched-transfer-24k'),('local','array-frame')]:
        path=P.OUT/folder
        models[name]=R.tree_load(path/P.read(path/'cursor.json')['file'],template)[0]
    init=time.time()-start
    started=time.time()
    rows={}
    for channels in range(3,9):
        rng=np.random.default_rng([R.SEED_VAL,channels,0])
        for _ in range(R.CFG['val_per_mics']//128):
            b=R.assemble(rng,channels,128,win,voices,None)
            valid=b['keep_s'].astype(bool)
            truth=b['truth'][:,0]
            z,bearing,label,yaw=local(b['mics'],np.nan_to_num(truth),grid)
            local_labels=b['lab'].copy()
            local_labels[valid,0]=label[valid]
            waves=dict(room=f['wave'](R.to_device(b)),direct=room.direct(b))
            for model,params in models.items():
                for frame,coords,labs,y0 in [('world',b['mpe'],b['lab'],np.zeros(128)),('local',z,local_labels,yaw)]:
                    for kind,w in waves.items():
                        result=f['eval_wave'](params,w,coords,labs)
                        pred=np.asarray(result[4])[valid]
                        detected=np.asarray(result[3])[valid]!=R.NO_AZ
                        error=R.circ(grid[pred]+y0[valid],truth[valid])
                        key=f'{model}/{frame}/{kind}/{channels}'
                        row=rows.setdefault(key,dict(n=0,total_error=0.,hits=0,emitted=0,
                            raw_frame_pred_hist=np.zeros(len(grid),dtype='i8')))
                        row['n']+=len(error);row['total_error']+=float(error.sum())
                        row['hits']+=int((error<=10).sum());row['emitted']+=int(detected.sum())
                        row['raw_frame_pred_hist']+=np.bincount(pred,minlength=len(grid))
    totals={}
    for k,v in rows.items():
        v['raw_frame_pred_hist']=v['raw_frame_pred_hist'].tolist()
        key=k.rsplit('/',1)[0]
        t=totals.setdefault(key,dict(n=0,hits=0,emitted=0,total_error=0))
        for name in t:t[name]+=v[name]
    for v in [*rows.values(),*totals.values()]:
        v['acc10']=100*v['hits']/v['n'];v['mae']=v['total_error']/v['n']
    R.write_json(dest,dict(initialization_seconds=init,inference_evaluation_seconds=time.time()-started,
        by_mic_count=rows,pooled=totals,coordinate_for_report='world',diagnostic=True,updates=0))
if __name__=='__main__':run()
