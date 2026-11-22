"""Official pretrained PhaseCoder inference on named physical RSL microphone positions."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import webrtcvad

from evaluation.io import digest

BASE = Path('results/metrics/phasecoder_rsl')
RELEASE = Path('results/metrics/rsl_release_inventory')
GEOMETRY = Path('results/metrics/respeaker_geometry')
WEIGHTS = Path('vendor/phasecoder/checkpoints/v1')


def active_frames(x):
    raw = np.rint(np.clip(x,-1,32767/32768)*32768).astype('<i2')
    vad = webrtcvad.Vad(2)
    labels = [vad.is_speech(raw[i:i+160].tobytes(),16000) for i in range(0,len(x)-159,160)]
    n = len(labels)//25
    return np.array(labels[:n*25]).reshape(n,25).mean(1)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--first-four',action='store_true',help='Original archive-order integration check on four complete recordings')
    a.add_argument('--require-full',action='store_true',help='Require the original archive completion and all 144 named speech files')
    args=a.parse_args()
    if args.first_four and args.require_full: a.error('Choose one evaluation scope')
    import jax
    sys.path.insert(0,str(Path('vendor/phasecoder').resolve()))
    from phasecoder_jax import checkpoint_utils, phasecoder_model, utils
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    BASE.mkdir(exist_ok=True)
    check=json.loads((GEOMETRY/'summary.json').read_text())
    if not check['ordering_accepted']:raise ValueError('RSL PCM correspondence failed')
    board=json.loads((GEOMETRY/'protocol.json').read_text())
    xyz=np.asarray(board['physical_xyz_m'])[check['selected']['order']].astype('float32')
    named=RELEASE/'members.jsonl'
    if args.require_full and not (RELEASE/'complete.json').is_file():raise ValueError('Full RSL inventory required')
    if not named.exists():named=RELEASE/'members.jsonl.partial'
    roster=[]
    with named.open() as f:
        for ln in f:
            if not ln.endswith('\n'):continue
            row=json.loads(ln)
            if row['retained'] and re.fullmatch(r'RSL_(100|150)_\d+_F001_16\.wav',Path(row['path']).name):
                roster.append(row)
    if args.first_four:
        if len(roster)<4:raise ValueError('Need four verified source files')
        roster=roster[:4]
    if args.require_full and len(roster)!=144:raise ValueError('Expected one named source in all 72 directions at two distances')
    model,leaves=load_published_ocdbt(WEIGHTS)
    if leaves!=95:raise ValueError('Unexpected PhaseCoder checkpoint')
    mic=phasecoder_model.arbitrary_mic_geometry_embeddings(xyz)
    spec=dict(named_cohort='F001 utterance 16 at both published distances and every available angle; first-four report uses only the first four retained archive members.',
        geometry_sha256=digest(GEOMETRY/'summary.json'),source_protocol_sha256=digest(RELEASE/'protocol.json'),
        xyz_m=xyz.tolist(),weight_leaves=leaves,checkpoint_revision='7db2e47c4653041d5a526236f6f61e44debf3efa',
        window='All full nonoverlapping 250 ms windows, resample_poly all four columns jointly from 48 to 16 kHz.',
        scoring='WebRTC VAD mode 2 on cleanly scaled unmodified channel 1. 10 ms frames and >= 50% occupancy for activity. This is a VAD estimate. Distant source known by construction; actual word activity is unavailable. Raw and common-peak .9 are separate profiles.',
        labels='Primary signed azimuth -180+10*k consistent with atan2; also report 0+10*k. Distance .1+5.9*k/11 (m). Elevation -90+180*k/16 as a declared candidate consistent with signed example bins; true level is zero. Last output of each head is abstention.',
        driver_sha256=digest(__file__),jax=jax.__version__,webrtcvad=importlib.metadata.version('webrtcvad-wheels'),
        scope='Independent published-release single-source transfer; exact 80-file PhaseCoder split unresolved.')
    lock=BASE/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=spec:raise ValueError('Frozen RSL model protocol changed')
    lock.write_text(json.dumps(spec,indent=2)+'\n')
    results=[]
    for row in roster:
        path=Path('data_external/rsl2019')/row['path']
        if digest(path)!=row['sha256']:raise ValueError('Changed original source')
        folder=BASE/path.stem
        folder.mkdir(exist_ok=True)
        receipt=folder/'run.json'
        if not receipt.exists():
            x,fs=sf.read(path,dtype='float32',always_2d=True)
            if fs!=48000 or x.shape[1]!=4:raise ValueError('Unexpected native RSL channels')
            wave=resample_poly(x,1,3,axis=0)
            windows=wave[:len(wave)//4000*4000].reshape(-1,4000,4)
            activity=active_frames(wave[:,0])
            if len(windows)!=len(activity):raise ValueError('VAD clock mismatch')
            common=.9/max(float(abs(windows).max()),1e-12)
            _,distance,azimuth,_,_=path.stem.split('_')
            ds=[]
            for profile,gain in [('raw',1.),('common_peak',common)]:
                start=time.perf_counter()
                heads=[[] for _ in range(4)]
                for i in range(0,len(windows),8):
                    batch=windows[i:i+8]*gain
                    n=len(batch)
                    batch=np.pad(batch,((0,8-n),(0,0),(0,0)))
                    feature=utils.get_mag_phase_features(batch)
                    for j,v in enumerate(checkpoint_utils.eval_step(model,feature,mic)):
                        heads[j].append(np.asarray(v)[:n])
                arrays=dict(zip(['azimuth','distance','elevation','embedding'],[np.concatenate(h) for h in heads]))
                if any(not np.isfinite(v).all() for v in arrays.values()):raise ValueError('Nonfinite original model output')
                f=folder/(profile+'.npz')
                np.savez_compressed(f,**arrays,vad_fraction=activity)
                ds.append(dict(profile=profile,seconds=time.perf_counter()-start,gain=gain,sha256=digest(f)))
            obj=dict(input_member=row['path'],input_sha256=row['sha256'],azimuth_deg=int(azimuth),distance_m=int(distance)/100,
                original_frames=len(x),frames=len(activity),outputs=ds,protocol_sha256=digest(lock))
            temp=receipt.with_suffix('.partial')
            temp.write_text(json.dumps(obj,indent=2)+'\n')
            temp.replace(receipt)
        data=json.loads(receipt.read_text())
        if data['protocol_sha256']!=digest(lock) or data['input_sha256']!=digest(path):raise ValueError('Result provenance mismatch')
        for o in data['outputs']:
            f=folder/(o['profile']+'.npz')
            if digest(f)!=o['sha256']:raise ValueError('Changed PhaseCoder heads')
            with np.load(f) as z:
                for i,activity in enumerate(z['vad_fraction']):
                    az,dist,el=[int(z[k][i].argmax()) for k in ['azimuth','distance','elevation']]
                    err=lambda v:abs((v-data['azimuth_deg']+180)%360-180)
                    results.append(dict(member=row['path'],profile=o['profile'],frame=i,active=float(activity)>=.5,
                        source_deg=data['azimuth_deg'],source_m=data['distance_m'],az_bin=az,dist_bin=dist,el_bin=el,
                        signed_error=err(-180+10*az) if az!=37 else None,unsigned_error=err(10*az) if az!=37 else None,
                        distance_error=abs(.1+5.9*dist/11-data['distance_m']) if dist!=12 else None,
                        candidate_elevation_error=abs(-90+180*el/16) if el!=17 else None))
    if not(args.first_four or args.require_full):
        print(len(roster),'currently available RSL recordings processed');return
    import pandas as pd
    tag='first_four' if args.first_four else 'all_positions'
    table=pd.DataFrame(results)
    table.to_csv(BASE/(tag+'_frames.csv'),index=False)
    conditions=[]
    for profile,group in table[table.active].groupby('profile'):
        conditions.append(dict(profile=profile,active_frames=len(group),abstentions=int(group.signed_error.isna().sum()),
            signed_acc10=float(group.signed_error.le(10).mean()),unsigned_acc10=float(group.unsigned_error.le(10).mean()),
            signed_conditional_mae=float(group.signed_error.mean()),distance_mae_m=float(group.distance_error.mean()),
            candidate_elevation_mae_deg=float(group.candidate_elevation_error.mean()),distance_coverage=int(group.distance_error.notna().sum()),
            elevation_coverage=int(group.candidate_elevation_error.notna().sum())))
    out=dict(recordings=len(roster),independent_speech_utterances=1,protocol_sha256=digest(lock),conditions=conditions,
             frame_csv_sha256=digest(BASE/(tag+'_frames.csv')),scope=spec['scope'],paper_reproduction=False)
    (BASE/(tag+'.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2),flush=True)


if __name__=='__main__':
    main()
