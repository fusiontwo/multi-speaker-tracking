"""Recover a native historical array/speech draw and independently check its physical bearing."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import hashlib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from trace import R,src,np,jax


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def skip(rng,geometry,pool):
    # Same distributions and sampling API as the native function, without rendering/loading discarded contexts.
    geometry.uniform(0,2*np.pi,128)
    rng.uniform(-180,180,128)
    rng.uniform(1.,3.,128)
    for _ in range(128):
        uid=int(rng.integers(len(pool)))
        rng.integers(0,len(pool[uid])-R.FRAME+1)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--event',choices=('first_constant','first_plus50'))
    args=parser.parse_args()
    native=src.PARENT
    historical=src.read(native/'cpu-equivalence.json')
    assert R.tb.sha256(Path(src.gate.__file__))==historical['recipe_sha256'] and jax.default_backend()=='cpu'
    capture=None; step=None; event_hash=None
    if args.event:
        entry=HERE.parent/src.read(HERE.parent/'first-events.json')[args.event]
        meta=src.read(entry/'event.json')
        assert meta['exact_native_model_and_adam_replay']
        step=meta['step']
        event_hash=digest(entry/'event.json')
        capture=entry/'last-minibatch.npz'
        assert digest(capture)==meta['files'][capture.name] and step>0
    selected = {step} if args.event else {1,2,3,4}
    files=R.train_pool_files(9,900)[:600]
    pool=R.load_pool(files,threads=1)
    assert len(pool)==len(files)==600
    grids=R.grids()
    rng=np.random.default_rng(1000);geometry=np.random.default_rng(571)
    render=src.renderer()
    impulse=src.physics_regression(render)
    for k in range(1,max(selected)+1):
        if k not in selected:
            skip(rng,geometry,pool)
            continue
        backup=copy.deepcopy(rng);geo_backup=copy.deepcopy(geometry)
        skip(backup,geo_backup,pool)
        m=src.gate._gate3d_microphones(rng,128,4,geometry_rng=geometry,continuous=True)
        draws=src.SourceDraws(rng)
        spc,dist,mpe,lab,az=src.gate._gate3d_source_scene(draws,m,pool,grids)
        assert rng.bit_generator.state==backup.bit_generator.state and geometry.bit_generator.state==geo_backup.bit_generator.state
        fields=[src.sha(v) for v in (spc,dist,mpe,lab,az)]
        if k<=4:
            expected=historical['train_batches'][k-1]
            assert fields==expected['continuous'] and src.sha(m)==expected['microphone_xyz'] and src.sha(draws.ranges)==expected['ranges']
        if capture:
            with np.load(capture,allow_pickle=False) as saved:
                for key,val in [('spc',spc),('dist',dist),('mpe',mpe),('lab',lab)]:
                    np.testing.assert_array_equal(val,saved[key])
        theta=np.radians(az);d=draws.ranges
        xyz=np.column_stack((d*np.cos(theta),d*np.sin(theta),np.zeros(len(d))))
        np.testing.assert_allclose(np.linalg.norm(xyz[:,None,:]-m,axis=2),dist,rtol=1.e-7,atol=1.e-7)
        # Physical bearings from Cartesian coordinates; use the trainer's declared endpoint grid convention.
        angle=np.degrees(np.arctan2(xyz[:,1],xyz[:,0]))
        np.testing.assert_allclose(angle,az,atol=1e-11)
        direct=np.column_stack([abs(values[:,None]-grid).argmin(1) for values,grid in
                                zip((angle,np.zeros(len(d)),np.linalg.norm(xyz,axis=1)),grids,strict=True)])
        np.testing.assert_array_equal(direct,lab)
        waves=np.concatenate([np.asarray(render(spc[i:i+8],dist[i:i+8])) for i in range(0,128,8)])
        assert np.isnan(src.observe(np.zeros_like(waves[0]),m[0],xyz[0],az[0])[0])
        rows=[]
        for i,(uid,offset) in enumerate(zip(draws.utterance,draws.offset,strict=True)):
            bearing,lag,_=src.observe(waves[i],m[i],xyz[i],az[i])
            clip=spc[i]; ref=pool[uid][max(0,offset-R.LH+1):offset+R.FRAME].astype('f4')/32768.
            np.testing.assert_array_equal(clip[-len(ref):],ref)
            assert not clip[:len(clip)-len(ref)].any()
            rows.append(dict(index=i,utterance=files[uid].name,source_sha256=digest(files[uid]),offset=offset,
                             mics=m[i].tolist(),source=xyz[i].tolist(),target_indices=lab[i].tolist(),azimuth=float(az[i]),
                             rms=float(np.sqrt(np.mean(waves[i].astype('f8')**2))),wave_sha256=src.sha(waves[i]),
                             observer_deg=float(bearing) if math.isfinite(bearing) else None,
                             hits10=bool(src.angle_error(bearing,az[i])<=10),silent=bool(not waves[i].any())))
        result=dict(update=k,optimizer_event=event_hash,code_sha256=digest(Path(__file__)),protocol_sha256=digest(HERE/'registration.md'),
                    native_fields_sha256=fields,impulse=impulse,n=len(rows),hits=sum(r['hits10'] for r in rows),
                    unresolved=sum(r['observer_deg'] is None for r in rows),silent=sum(r['silent'] for r in rows),
                    low_rms=sum(r['rms']<1.e-4 for r in rows),plus50=int((lab[:,0]==23).sum()),rows=rows)
        dest=HERE/(('event-'+str(k)) if capture else ('control-'+str(k)))
        path=dest.with_suffix('.json');encoded=json.dumps(result,indent=1,allow_nan=False)+'\n'
        if path.exists():
            assert path.read_text()==encoded
        else:
            tmp=path.with_suffix('.pending')
            tmp.write_text(encoded);tmp.replace(path)
        print(k,result['hits'],result['unresolved'],result['low_rms'],result['plus50'],flush=True)


if __name__=='__main__':
    main()
