"""Test the original Figure 4 recording against all plotted and unplotted 160 ms ticks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from phasecoder_jax import checkpoint_utils, phasecoder_model
from phasecoder_frames import LOCATA_NAO_EIGHT, azimuth_probabilities
from phasecoder_locata_geometry import tracked_geometry


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main(args):
    base=Path(__file__).resolve().parents[1]
    root=(base/'.artifacts').resolve()
    evidence=base/'evidence/inputs'
    release=json.loads((evidence/'phase-figure4-clock.json').read_bytes())
    markers_file=evidence/'phase-figure4-raster-markers.json'
    markers={r['tick']:r['angle'] for r in json.loads(markers_file.read_bytes())['points']}
    wav=args.raw_directory/release['audio']['file']
    vad_file=args.raw_directory/release['vad']['file']
    assert sha(wav)==release['audio']['sha256'] and sha(vad_file)==release['vad']['sha256']
    model_hash=sha(Path(phasecoder_model.__file__))
    published_model=root/'src/phasecoder/phasecoder_jax/phasecoder_model.py'
    if args.paper_mic_order:
        assert model_hash==sha(published_model) and model_hash!=release['model_source_sha256']
    else:assert model_hash==release['model_source_sha256']
    sr,pcm=wavfile.read(wav,mmap=True)
    assert sr==48000 and pcm.shape[1]==12
    data=pcm[:,:8].astype('float32')
    if pcm.dtype.kind=='i':data/=float(-int(np.iinfo(pcm.dtype).min))
    wave=resample_poly(data,1,3,axis=0)
    vad=np.loadtxt(vad_file,skiprows=1,dtype='uint8')
    assert len(vad)==len(pcm) and np.isin(vad,[0,1]).all()
    grid=list(range(1+(len(wave)-4000)//2560))
    assert markers.keys()<=set(grid)
    if args.pilot:grid=[0,29]
    geometry_receipt=None
    if args.tracked_microphones:
        assets=json.loads((args.raw_directory/'eval-recording4.json').read_bytes())
        pose,=(r for r in assets if r['file'].endswith('/position_array_benchmark2.txt'))
        assert Path(pose['file']).parent==Path(release['audio']['file']).parent
        geom,geometry_receipt=tracked_geometry(args.raw_directory/pose['file'],pose['sha256'])
    else:
        geom=phasecoder_model.arbitrary_mic_geometry_embeddings(LOCATA_NAO_EIGHT)
    record_path=args.output/'recordings.json'
    path=args.output/'probabilities.npz'
    if record_path.is_file():
        prior=json.loads(record_path.read_bytes())
        assert prior.get('tracked_geometry')==geometry_receipt
        assert prior['source_sha256']==release['audio']['sha256'] and prior['vad_sha256']==release['vad']['sha256']
        assert prior['model_sha256']==model_hash and prior['python']==sys.executable
        assert prior['markers_sha256']==sha(markers_file) and prior['ticks']==grid
        assert prior['plotted_ticks']==[tick for tick in grid if tick in markers]
        assert sha(path)==prior['probabilities_sha256']
        if args.independent:
            assert prior['fresh_inference_ticks']==grid and all(s=='fresh' for s in prior['sources'])
        print(f'Verified {len(grid)} saved ticks in {args.output}',flush=True)
        return
    probabilities={}
    sources={}
    if not args.independent and not args.pilot and not args.paper_mic_order and not args.tracked_microphones:
        old=root/'outputs/phase-task3-clock'
        assert json.loads((old/'recordings.json').read_bytes())==release
        assert sha(old/'probabilities.npz')==release['posterior_sha256']
        with np.load(old/'probabilities.npz',allow_pickle=False) as stored:
            for row,scores in zip(release['scores']['beginning']['paired_points'],stored['beginning'],strict=True):
                tick=round(row['grid_time_s']/.16)
                assert tick in markers and abs(markers[tick]-row['published_deg'])<.2
                probabilities[tick]=scores
                sources[tick]=old.name
        assert len(probabilities)==51
        pilot=root/'outputs/phase-figure4-markers-pilot'
        if (pilot/'recordings.json').is_file():
            prior=json.loads((pilot/'recordings.json').read_bytes())
            assert prior['python']==sys.executable and prior['source_sha256']==sha(wav)
            assert prior['markers_sha256']==sha(markers_file) and prior['ticks']==[0,29]
            assert prior['probabilities_sha256']==sha(pilot/'probabilities.npz')
            with np.load(pilot/'probabilities.npz',allow_pickle=False) as stored:
                for tick,scores in zip(prior['ticks'],stored['azimuth'],strict=True):
                    if tick in probabilities:
                        assert np.array_equal(probabilities[tick],scores)
                    else:
                        probabilities[tick]=scores
                        sources[tick]=pilot.name
    if (args.paper_mic_order or args.tracked_microphones) and not args.pilot and not args.independent:
        pilot=root/'outputs'/('phase-figure4-tracked-pilot' if args.tracked_microphones else 'phase-figure4-order-pilot')
        r=json.loads((pilot/'recordings.json').read_bytes())
        assert r['python']==sys.executable and r['model_sha256']==model_hash and r['source_sha256']==sha(wav)
        assert r.get('tracked_geometry')==geometry_receipt
        assert r['ticks']==[0,29] and sha(pilot/'probabilities.npz')==r['probabilities_sha256']
        with np.load(pilot/'probabilities.npz',allow_pickle=False) as stored:
            for tick,scores in zip(r['ticks'],stored['azimuth'],strict=True):
                probabilities[tick]=scores
                sources[tick]=pilot.name
    needed=[tick for tick in grid if tick not in probabilities]
    model=checkpoint_utils.load_model()
    windows=np.stack([wave[tick*2560:tick*2560+4000] for tick in needed])
    out=azimuth_probabilities(model,geom,windows.reshape(-1,8),16000)
    for tick,scores in zip(needed,out,strict=True):
        probabilities[tick]=scores
        sources[tick]='fresh'
    post=np.stack([probabilities[k] for k in grid])
    assert post.shape==(len(grid),38) and np.isfinite(post).all()
    np.savez_compressed(path,azimuth=post)
    included=np.array([k in markers for k in grid])
    direction=10*post[:,:37].argmax(axis=1)-180
    detected=post.argmax(axis=1)!=37
    angles=np.array([markers.get(k,0) for k in grid])
    errors=abs((direction[included]-angles[included]+180)%360-180)
    active=np.stack([vad[t*7680:t*7680+12000] for t in grid])
    masks={'LOCATA_any_speech':active.any(axis=1),'LOCATA_center_speech':active[:,6000].astype(bool),
           'LOCATA_all_speech':active.all(axis=1),'model_source_detected':detected}
    report=dict(source_sha256=sha(wav),vad_sha256=sha(vad_file),markers_sha256=sha(markers_file),
                model_sha256=model_hash,python=sys.executable,ticks=grid,plotted_ticks=[t for t in grid if t in markers],
                sample_rate=sr,frames_per_window_16k=4000,hop_at_16k=2560,time_reference='window beginning',
                scope='Figure 4, one optically matched recording. Table 1 uses non-overlapping frames.',
                fresh_inference_ticks=needed,sources=[sources[k] for k in grid],probabilities_sha256=sha(path),
                plotted_mean_absolute_difference_deg=float(errors.mean()),plotted_exact_angles=int(np.count_nonzero(errors==0)),
                plotted_within_10_deg=int(np.count_nonzero(errors<=10)),
                masks={k:dict(plotted_active=int((v&included).sum()),plotted_inactive=int((~v&included).sum()),
                              unplotted_active=int((v&~included).sum()),unplotted_inactive=int((~v&~included).sum())) for k,v in masks.items()})
    if geometry_receipt is not None:
        report['tracked_geometry']=geometry_receipt
    record_path.write_text(json.dumps(report,indent=2)+'\n')
    print(len(grid),len(needed),report['plotted_exact_angles'],report['masks'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--raw-directory',type=Path,required=True)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--independent',action='store_true')
    p.add_argument('--paper-mic-order',action='store_true')
    p.add_argument('--tracked-microphones',action='store_true')
    args=p.parse_args()
    if args.tracked_microphones and args.paper_mic_order:
        p.error('Change one geometry factor at a time for the Figure 4 control.')
    main(args)
