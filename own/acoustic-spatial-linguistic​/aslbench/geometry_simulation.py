"""Distance/room/angle/motion sensitivity without moving the user's equipment.

Every position and room here is simulated. This is an explicit substitute
under the user's fixed-layout constraint, never a physical UMA-16 measurement.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
from .common import ROOT,SR,dump,progress
from .models import AcousticModels
from .multisource_tracking import render_source,spatial_spectrum,detect_peaks
from .localization import circular_error,track_angles


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);prior=Path(args.prior)
    bank=prior/'clean_identity/bank';speakers=sorted(bank.glob('*.npz'))[:5]
    nominal=json.loads((ROOT/'data/physical_setup/uma16_nominal_geometry.json').read_text())
    positions=np.array([m['nominal_xyz_m'] for m in nominal['mic_label_positions']])
    plan=[dict(id=f'r{rep}_room{room}_d{distance}_a{angle}_{motion}',repeat=rep,room=room,distance=distance,angle=angle,motion=motion,source=str(speakers[rep]))
          for rep,room,distance,angle,motion in itertools.product(range(5),range(2),[.3,1.,2.],range(0,360,36),['static','moving'])]
    if args.limit:plan=plan[:args.limit]
    dump(out/'protocol.json',dict(expected_cases=len(plan),cases=plan,geometry=positions.tolist(),
        source='Five independent clean speaker query files, paired across all declared geometry factors',
        distances_m=[.3,1.,2.],angles_degrees=list(range(0,360,36)),rooms=[[6.,5.,2.7],[8.,6.,3.3]],
        motion='Static or 90-degree arc over 20 seconds; exact generated trajectory',
        models=['Plane-wave SRP-PHAT','Spherical-wave SRP-PHAT, joint angle/range search'],
        estimated_range_grid_m=[.25,.3,.5,1.,1.5,2.,3.],
        measurement_status='Analytical first-order image-source simulation. Physical layout, speakers and room are unchanged.',
        interpretation='Near/far-field model sensitivity; cannot replace an independent physical source survey or measured DoA error.'))
    models=AcousticModels(asr=False,embedding=False);sources={}
    for p in speakers:
        dry=np.load(p)['query'][:20*SR].astype(np.float32);dry/=max(float(np.sqrt(np.mean(dry**2))),1e-8)
        spans=models.vad(dry);sources[str(p)]=(dry,spans)
    del models
    rows=[]
    for case in plan:
        dest=out/case['id'];dest.mkdir(parents=True,exist_ok=True)
        if (dest/'result.json').exists():rows.append(json.loads((dest/'result.json').read_text()));continue
        dry,spans=sources[case['source']];times=(np.arange(220)+.5)*.1
        truth=np.full(220,float(case['angle']))
        if case['motion']=='moving':truth+=90*np.clip((times-2)/20,0,1)
        truth%=360;room,reflection=(([6.,5.,2.7],.35),([8.,6.,3.3],.65))[case['room']]
        mixture=render_source(np.pad(dry,(2*SR,0)),truth,case['distance'],positions,room,reflection)
        rng=np.random.default_rng(20261116+case['repeat']);noise=rng.normal(size=mixture.shape).astype(np.float32)
        noise*=np.sqrt(np.mean(mixture[2*SR:,0]**2)/(100*np.mean(noise[:,0]**2)));mixture+=noise
        mixture*=.2/max(float(np.max(abs(mixture))),1e-12)
        sf.write(dest/'mixture.wav',mixture,SR,subtype='FLOAT')
        active=np.zeros(220,bool);propagation=case['distance']/343.
        for span in spans:active|=(times>=2+span['start']+propagation)&(times<2+span['end']+propagation)
        conditions={};arrays=dict(time=times,truth_azimuth=truth,active=active)
        for name,ranges in [('plane_wave',None),('spherical_wave',[.25,.3,.5,1.,1.5,2.,3.])]:
            started=time.perf_counter();estimated=spatial_spectrum(mixture,positions,distances=ranges)
            indices=np.argmax(estimated['scores'],axis=1);az=estimated['azimuth'][indices];seconds=time.perf_counter()-started
            if ranges is None:peaks=detect_peaks(estimated);false_count=sum(bool(p) for p in peaks[:15])
            else:false_count=None
            for mode,prediction in [('framewise',az),('causal',track_angles(az))]:
                error=circular_error(prediction[active],truth[active])
                conditions[name+'_'+mode]=dict(mae=float(error.mean()),recall10=float(np.mean(error<=10)),recall20=float(np.mean(error<=20)),
                    frames=int(active.sum()),seconds=seconds,rtf=seconds/22.,false_localization_noise_frames=false_count,
                    estimated_range_mae=float(np.mean(abs(estimated['distance'][indices][active]-case['distance']))) if ranges else None)
                arrays[name+'_'+mode]=prediction
        np.savez_compressed(dest/'trajectories.npz',**arrays)
        result=dict(case=case,conditions=conditions,reference='Generated geometry, automatic isolated-source VAD')
        dump(dest/'result.json',result);rows.append(result);progress('geometry_simulation',case=case['id'])
    flat=[dict(r['case'],method=k,**m) for r in rows for k,m in r['conditions'].items()]
    with (out/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,distance in zip(axes,[.3,1.,2.]):
        matrix=np.zeros((10,10),int)
        for r in rows:
            c=r['case']
            if c['motion']!='static' or c['distance']!=distance:continue
            trajectory=np.load(out/c['id']/'trajectories.npz');bins=np.rint(trajectory['plane_wave_framewise'][trajectory['active']]/36).astype(int)%10
            matrix[c['angle']//36]+=np.bincount(bins,minlength=10)
        proportions=matrix/np.maximum(matrix.sum(1,keepdims=True),1)
        im=ax.imshow(proportions,origin='lower',vmin=0,vmax=1);ax.set(title=f'{distance} m, plane wave',xlabel='Estimated 36-degree bin',ylabel='Generated 36-degree bin')
    fig.colorbar(im,ax=axes,shrink=.8);fig.suptitle('SIMULATED nominal UMA-16 geometry; not the measured physical DoA confusion matrix')
    for ext in ['png','pdf']:fig.savefig(out/('simulation_direction_confusion.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)
    dump(out/'completion.json',dict(status='completed',expected=len(plan),completed=len(rows),physical_measurements=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int);run(p.parse_args())
