"""Original-weight PhaseCoder on all physical channel subsets of the 80 RSL test recordings."""
import argparse
import hashlib
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from evaluation.io import digest
from experiments.rsl_test_localization import GEOM, ROOT, inventory
from scripts.rsl_lossless_cache import reconstruct
from scripts.serial_experiments import save


CFG=Path('configs/rsl_native_channel_subsets.json')
OUT=ROOT/'channel_subsets'
HEADS=('azimuth','distance','elevation','embedding')


def read(path):
    return json.loads(path.read_text())


def samples(row,columns):
    path=Path('data_external/rsl2019')/row['path']
    blob=path.read_bytes() if path.is_file() else reconstruct(read(path.with_suffix('.riff.json')),path.with_suffix('.flac'))
    if hashlib.sha256(blob).hexdigest()!=row['sha256']:raise ValueError('Changed input RIFF')
    x,rate=sf.read(BytesIO(blob),dtype='float32',always_2d=True)
    if rate!=48000 or columns!=([1,2,3,4] if x.shape[1]==6 else [0,1,2,3]) or x.shape[1] not in (4,6):
        raise ValueError('Unexpected original microphone order')
    return resample_poly(x[:,columns],1,3,axis=0)


def predict(model,coordinates,active,subset,batch):
    from phasecoder_jax import checkpoint_utils, utils
    streams=[[] for _ in HEADS]
    started=time.perf_counter()
    for offset in range(0,len(active),batch):
        x=active[offset:offset+batch][:,:,list(subset)]
        valid=len(x)
        x=np.pad(x,((0,batch-valid),(0,0),(0,0)))
        features=utils.get_mag_phase_features(x)
        for dest,head in zip(streams,checkpoint_utils.eval_step(model,features,coordinates),strict=True):
            dest.append(np.asarray(head)[:valid])
    result={name:np.concatenate(parts) for name,parts in zip(HEADS,streams,strict=True)}
    if any(not np.isfinite(v).all() for v in result.values()):raise ValueError('Nonfinite original-model output')
    return result,time.perf_counter()-started


def main():
    sys.path.insert(0,str(Path('vendor/phasecoder').resolve()))
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    from phasecoder_jax import phasecoder_model
    parser=argparse.ArgumentParser()
    parser.add_argument('--first',action='store_true')
    first=parser.parse_args().first
    cfg=read(CFG);native=read(Path(cfg['source']))
    if not native['source_archive_complete']:raise ValueError('Full original archive required')
    members=sorted(inventory(),key=lambda v:v['path'])
    if len(members)!=native['recordings']:raise ValueError('Incorrect file count')
    geometry=read(GEOM/'summary.json')
    if not geometry['ordering_accepted'] or geometry['labels_by_wav']!=cfg['physical_channels']:raise ValueError('Unverified array ordering')
    subsets=[indices for n in cfg['subset_sizes'] for indices in combinations(range(4),n)]
    layout=np.asarray(read(GEOM/'protocol.json')['physical_xyz_m'],dtype='float32')
    coords={idx:phasecoder_model.arbitrary_mic_geometry_embeddings(layout[list(idx)]) for idx in subsets}
    model,leaves=load_published_ocdbt('vendor/phasecoder/checkpoints/v1')
    if leaves!=95:raise ValueError('Incomplete official checkpoint')
    OUT.mkdir(exist_ok=True)
    signature=dict(config_sha256=digest(CFG),full_sha256=digest(cfg['source']),geometry_sha256=digest(GEOM/'summary.json'),
                   official_protocol_sha256=native['protocol_sha256'],driver_sha256=digest(__file__))
    protocol=OUT/'protocol_v2.json'
    prior=OUT/'protocol.json'
    if prior.is_file():signature['initial_attempt_sha256']=digest(prior)
    if protocol.exists() and read(protocol)!=signature:raise ValueError('Different channel-subset study')
    save(protocol,signature)
    unavailable={indices for indices,values in coords.items() if not np.isfinite(values).all()}
    if any(len(indices)!=1 for indices in unavailable):
        raise ValueError('Nonfinite coordinates for a multi-microphone subset')
    exclusion=OUT/'unavailable_singletons.json'
    if unavailable and not exclusion.exists():
        from phasecoder_jax import checkpoint_utils,utils
        first_member=members[0];folder=ROOT/Path(first_member['path']).stem
        full=read(folder/'complete.json')
        pcm=samples(first_member,full['microphone_columns'])
        with np.load(folder/'raw.npz') as h:
            chosen=np.flatnonzero(h['vad_fraction']>=cfg['vad_fraction'])[:cfg['batch']]
        batch=pcm[:full['frames']*4000].reshape(-1,4000,4)[chosen]
        checks={}
        for idx in sorted(unavailable):
            prediction=checkpoint_utils.eval_step(model,utils.get_mag_phase_features(batch[:,:,list(idx)]),coords[idx])
            checks[str(idx[0]+1)]={h:int((~np.isfinite(np.asarray(t))).sum()) for h,t in zip(HEADS,prediction,strict=True)}
            if not all(checks[str(idx[0]+1)].values()):raise ValueError('Unexpected finite singleton head')
        save(exclusion,dict(real_input=first_member['path'],sha256=first_member['sha256'],frame_indices=chosen.tolist(),
             nonfinite_elements=checks,geometry_code_sha256=digest(phasecoder_model.__file__),
             reason='The released geometry routine centers coordinates on the retained microphones. For one microphone its radius is zero and z/r is undefined. '
                    'All four singleton choices produced nonfinite native heads on these same real frames. No replacement geometry was supplied.'))
    subsets=[idx for idx in subsets if idx not in unavailable]
    receipts={}
    for member in members[:1] if first else members:
        key=Path(member['path']).stem;base=ROOT/key;dest=OUT/key;dest.mkdir(exist_ok=True)
        full=read(base/'complete.json')
        if full['input_sha256']!=member['sha256'] or full['protocol_sha256']!=native['protocol_sha256']:
            raise ValueError('Original control does not match the current source')
        meta=next(q for q in full['outputs'] if q['mode']==cfg['gain'])
        if digest(base/'raw.npz')!=meta['sha256']:raise ValueError('Changed full-channel control')
        marker=dest/'complete.json'
        if marker.is_file():
            rec=read(marker)
            if rec['raw_sha256']!=meta['sha256'] or rec['protocol_sha256']!=digest(protocol) or any(digest(dest/f)!=v for f,v in rec['outputs'].items()):
                raise ValueError('Changed completed subset')
            receipts[key]=digest(marker);continue
        x=samples(member,full['microphone_columns']);n=len(x)//cfg['frame_samples']
        with np.load(base/'raw.npz') as z:
            active=np.flatnonzero(z['vad_fraction']>=cfg['vad_fraction'])
            controls={h:z[h][active] for h in HEADS}
        frames=x[:n*cfg['frame_samples']].reshape(n,cfg['frame_samples'],4)[active]
        if not len(active) or n!=full['frames']:raise ValueError('Empty activity or inconsistent frame clock')
        hashes={};times={}
        for idx in reversed(subsets):
            label=''.join(str(i+1) for i in idx)
            out,seconds=predict(model,coords[idx],frames,idx,cfg['batch'])
            if len(idx)==4:
                diffs={h:float(abs(out[h]-controls[h]).max()) for h in HEADS}
                for h in HEADS:
                    if not np.allclose(out[h],controls[h],rtol=1e-5,atol=2e-5):
                        raise ValueError(f'Full-channel control differs on {key}/{h}: {diffs[h]}')
                    if h!='embedding' and not np.array_equal(out[h].argmax(1),controls[h].argmax(1)):
                        raise ValueError('Full-channel class decision changed')
            file=dest/(label+'.npz')
            np.savez_compressed(file,**out,frames=active)
            hashes[file.name]=digest(file);times[label]=seconds
        save(marker,dict(protocol_sha256=digest(protocol),raw_sha256=meta['sha256'],source_sha256=member['sha256'],
             active_frames=len(active),outputs=hashes,model_seconds=times,four_channel_max_abs=diffs,
             distance_m=full['distance_m'],target_deg=full['azimuth_deg'],condition=full['tag']))
        receipts[key]=digest(marker);print(key,len(receipts),len(members),flush=True)
    save(OUT/('first.json' if first else 'inference_complete.json'),dict(receipts=receipts,subsets=len(subsets),recordings=len(receipts),protocol_sha256=digest(protocol),
         unavailable_sha256=digest(exclusion) if unavailable else None))


if __name__=='__main__':
    main()
