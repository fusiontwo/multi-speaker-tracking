"""Score the explicitly labelled RSL2019 test_data recordings as they arrive."""
import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from evaluation.io import digest
from experiments.phasecoder_rsl import active_frames

ROOT = Path('results/metrics/phasecoder_rsl_test')
GEOM = Path('results/metrics/respeaker_geometry')
RELEASE = Path('results/metrics/rsl_release_inventory')


def inventory():
    p = RELEASE/'members.jsonl'
    if not p.exists():
        p = RELEASE/'members.jsonl.partial'
    with p.open() as f:
        rows = [json.loads(s) for s in f if s.endswith('\n')]
    return [r for r in rows if 'test_data' in Path(r['path']).parts and r['path'].lower().endswith('.wav')]


def evaluate(member, model, coordinates):
    from phasecoder_jax import checkpoint_utils, utils
    path = Path('data_external/rsl2019')/member['path']
    key = re.fullmatch(r'test_(100|150)_(\d+)_([a-z0-9]+)',path.stem,re.I)
    if not key:
        raise ValueError(f'Unrecognized official test filename {path}')
    folder = ROOT/path.stem
    folder.mkdir(exist_ok=True)
    receipt = folder/'complete.json'
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old['input_sha256'] != member['sha256'] or old['protocol_sha256'] != digest(ROOT/'protocol.json'):
            raise ValueError('Test recording provenance mismatch')
        return
    if digest(path) != member['sha256']:
        raise ValueError('Original RSL test audio changed')
    x, sr = sf.read(path,dtype='float32',always_2d=True)
    if sr != 48000 or x.shape[1] not in (4,6):
        raise ValueError('Unexpected RSL audio channel layout or native sampling rate')
    indices = [1,2,3,4] if x.shape[1]==6 else [0,1,2,3]
    raw = resample_poly(x[:,indices],1,3,axis=0)
    n = len(raw)//4000
    samples = raw[:n*4000].reshape(n,4000,4)
    frac = active_frames(raw[:,0])
    if len(frac) != n:
        raise ValueError('Frame clock mismatch')
    reports = []
    for mode,scale in [('raw',1.),('common_peak',.9/max(abs(samples).max(),1e-12))]:
        heads = [[] for i in range(4)]
        tick = time.perf_counter()
        for a in range(0,n,16):
            batch = samples[a:a+16]*scale
            valid = len(batch)
            batch = np.pad(batch,((0,16-valid),(0,0),(0,0)))
            features = utils.get_mag_phase_features(batch)
            for j,head in enumerate(checkpoint_utils.eval_step(model,features,coordinates)):
                heads[j].append(np.asarray(head)[:valid])
        arrays = dict(zip(['azimuth','distance','elevation','embedding'],[np.concatenate(h) for h in heads]))
        if not all(np.isfinite(h).all() for h in arrays.values()):
            raise ValueError('Nonfinite head')
        file = folder/(mode+'.npz')
        np.savez_compressed(file,**arrays,vad_fraction=frac)
        reports.append(dict(mode=mode,seconds=time.perf_counter()-tick,gain=float(scale),sha256=digest(file)))
    d = dict(input=member['path'],input_sha256=member['sha256'],protocol_sha256=digest(ROOT/'protocol.json'),
             native_channels=x.shape[1],microphone_columns=indices,frames=n,native_samples=len(x),
             distance_m=int(key[1])/100,azimuth_deg=int(key[2]),tag=key[3],outputs=reports)
    tmp = receipt.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2)+'\n')
    tmp.replace(receipt)
    print(path.name,n,'frames',flush=True)


def summarize(roster, full):
    frames = []
    for member in roster:
        folder=ROOT/Path(member['path']).stem
        r=json.loads((folder/'complete.json').read_text())
        for o in r['outputs']:
            file=folder/(o['mode']+'.npz')
            if digest(file)!=o['sha256']:raise ValueError('Altered native test output')
            with np.load(file) as data:
                az,dist,el=(data[k].argmax(1) for k in ['azimuth','distance','elevation'])
                for i in range(len(az)):
                    e=lambda y:abs((y-r['azimuth_deg']+180)%360-180)
                    frames.append(dict(recording=folder.name,profile=o['mode'],frame=i,active=data['vad_fraction'][i]>=.5,
                        azimuth_deg=r['azimuth_deg'],distance_m=r['distance_m'],condition_tag=r['tag'],
                        error_deg=e(-180+10*az[i]) if az[i]!=37 else np.nan,unsigned_error_deg=e(10*az[i]) if az[i]!=37 else np.nan,
                        distance_error_m=abs(.1+5.9*dist[i]/11-r['distance_m']) if dist[i]!=12 else np.nan,
                        candidate_elevation_error_deg=abs(-90+180*el[i]/16) if el[i]!=17 else np.nan))
    table=pd.DataFrame(frames)
    table['correct_at_10']=table.error_deg.le(10)
    tag='whole_test_directory' if full else 'first_two'
    table.to_csv(ROOT/(tag+'_frames.csv.gz'),index=False,compression='gzip')
    stats=[]
    for mode,t in table[table.active].groupby('profile'):
        cluster=t.groupby('recording').correct_at_10.agg(['sum','size']).to_numpy()
        rs=np.random.default_rng(2026).integers(0,len(cluster),(2000,len(cluster)))
        bounds=np.quantile(cluster[rs,0].sum(1)/cluster[rs,1].sum(1),[.025,.975])
        stats.append(dict(profile=mode,active_frames=len(t),abstentions=int(t.error_deg.isna().sum()),
            signed_accuracy10=t.correct_at_10.mean(),unsigned_accuracy10=t.unsigned_error_deg.le(10).mean(),
            signed_conditional_MAE_deg=t.error_deg.mean(),distance_MAE_m=t.distance_error_m.mean(),
            candidate_elevation_MAE_deg=t.candidate_elevation_error_deg.mean(),
            distance_coverage=int(t.distance_error_m.notna().sum()),elevation_coverage=int(t.candidate_elevation_error_deg.notna().sum()),
            recording_bootstrap_accuracy95=bounds.tolist()))
    obj=dict(recordings=len(roster),profiles=stats,protocol_sha256=digest(ROOT/'protocol.json'),
             source_archive_complete=full,paper_table_reproduction=False,records_sha256=digest(ROOT/(tag+'_frames.csv.gz')))
    (ROOT/(tag+'.json')).write_text(json.dumps(obj,indent=2)+'\n')
    print(json.dumps(obj,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--first-two',action='store_true')
    p.add_argument('--watch',action='store_true')
    args=p.parse_args()
    ROOT.mkdir(exist_ok=True)
    layout=json.loads((GEOM/'protocol.json').read_text());verified=json.loads((GEOM/'summary.json').read_text())
    if not verified['ordering_accepted'] or verified['labels_by_wav']!=[1,2,3,4]:raise ValueError('Unverified physical channel order')
    import jax
    sys.path.insert(0,str(Path('vendor/phasecoder').resolve()))
    from phasecoder_jax import phasecoder_model
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    model,leaves=load_published_ocdbt('vendor/phasecoder/checkpoints/v1')
    if leaves!=95:raise ValueError('PhaseCoder checkpoint incomplete')
    coordinates=phasecoder_model.arbitrary_mic_geometry_embeddings(np.asarray(layout['physical_xyz_m'],dtype='float32'))
    spec=dict(input='All WAV members in the original RSL2019/test_data directory. Six-channel ReSpeaker UAC factory mapping: columns 1–4 physical MIC1–4; 0 processed, 5 playback. A true four-channel WAV retains all columns. Original samples co-resampled at 16 kHz.',
        layout_sha256=digest(GEOM/'summary.json'),manufacturer='https://wiki.seeedstudio.com/ReSpeaker_Mic_Array_v2.0/',
        scope='Single-source static sound localization against distance and degree encoded by the original filename. No assumption about the meaning of t1/t2 tags. The author release and the PhaseCoder 80-file subset are compared after full inventory. VAD, gain and degree-bin decoding are qualified local choices.',
        profiles=['raw','common_peak'],vad='Mode 2 WebRTC 10-ms decisions on unmodified raw microphone 1, >=50% of a 250ms window.',
        angular='Primary signed and sensitivity unsigned evenly spaced bins; abstentions count as errors in Acc@10 and are excluded from conditional MAE. Flat sources, signed [-90,90] candidate elevation grid. Descriptive file-resampled CI.',
        seed=2026,checkpoint_leaves=leaves,original_revision='7db2e47c4653041d5a526236f6f61e44debf3efa',
        runner_sha256=digest(__file__),helper_sha256=digest('experiments/phasecoder_rsl.py'))
    lock=ROOT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=spec:raise ValueError('Changing original RSL evaluation requires a new output root')
    lock.write_text(json.dumps(spec,indent=2)+'\n')
    while True:
        roster=inventory()
        if args.first_two:roster=roster[:2]
        for row in roster:evaluate(row,model,coordinates)
        complete=(RELEASE/'complete.json').exists()
        if args.first_two and len(roster)==2:
            summarize(roster,False);break
        if complete:
            summarize(inventory(),True);break
        if not args.watch:break
        time.sleep(30)


if __name__=='__main__':main()
