"""Measured channel relations in the unchanged layout, without invented angles."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from .common import SR,dump,sha
from .spatial import extract,gcc_phat


def run(args):
    gate=Path(args.gate);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    captures=json.loads((gate/'sequential_captures.json').read_text())
    decisions=json.loads((gate/'result.json').read_text())
    rows=[]
    for capture,decision in zip(captures,decisions['rows']):
        x,rate=sf.read(capture['raw'],dtype='float32',always_2d=True)
        if rate!=SR or x.shape[1]!=16:raise ValueError('Expected original synchronized 16-channel PCM')
        starts=[1.,*decision['sequential']['arrival_seconds']]
        portions=[x[round(t*SR):round(t*SR)+round(1.8*SR)] for t in starts]
        features=[extract(y) for y in portions]
        cross=[f['stft'][...,:1]*f['stft'][...,1:].conj() for f in features]
        phase=[np.angle(c.sum(0)) for c in cross]
        weighted=np.minimum(abs(cross[0].sum(0)),abs(cross[2].sum(0)))
        band=(features[0]['freq']>=600)&(features[0]['freq']<=5500)
        agreement=np.sum(weighted[band]*np.cos(phase[0][band]-phase[2][band]),0)/np.maximum(weighted[band].sum(0),1e-20)
        lag=np.array([[gcc_phat(y[:,0],y[:,ch],max_lag=32)[0] for ch in range(1,16)] for y in portions])
        dest=out/f'device_{capture["device_index"]:02d}';dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/'spatial_features.npz',frequency=features[0]['freq'],
            mean_cross_phase=np.stack(phase),gcc_lags_samples=lag,
            channel_rms=np.stack([np.sqrt(np.mean(y*y,0)) for y in portions]),
            covariance=np.stack([f['scm'] for f in features]))
        row=dict(device_index=capture['device_index'],raw=capture['raw'],raw_sha256=sha(capture['raw']),
            probe_detection_passed=decision['accepted'],
            sequential_source_detected=bool(decision['sequential']['detected'] and decision['sequential']['stable_timing']),
            channel_rms=np.sqrt(np.mean(portions[0]**2,0)).tolist(),
            gcc_lags_samples=lag.tolist(),gcc_repeat_std_samples=lag.std(0).tolist(),
            heldout_weighted_ipd_cosine=agreement.tolist(),
            calibrated_SPL_dB=None,source_azimuth_error=None,
            interpretation='Measured PCM channel relations and repeated-probe consistency. No absolute SPL calibration, source coordinate truth, or verified physical channel labels are inferred.')
        dump(dest/'result.json',row);rows.append(row)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    levels=20*np.log10(np.maximum([r['channel_rms'] for r in rows],1e-12))
    values=[levels,np.array([r['gcc_lags_samples'][2] for r in rows]),np.array([r['heldout_weighted_ipd_cosine'] for r in rows])]
    labels=['Measured level (dBFS, not SPL)','Held-out GCC lag vs PCM 0 (samples)','Repeat IPD cosine agreement']
    for ax,value,label in zip(axes,values,labels):
        im=ax.imshow(value,aspect='auto',origin='lower');fig.colorbar(im,ax=ax,shrink=.8)
        ax.set(title=label,xlabel='PCM channel index' if value.shape[1]==16 else 'PCM channels 1..15 vs 0',ylabel='USB enumeration index')
        ax.set_xticks(np.arange(value.shape[1]),np.arange(16) if value.shape[1]==16 else np.arange(1,16))
        ax.tick_params(axis='x',labelsize=8)
        ax.set_yticks(np.arange(len(rows)),[str(r['device_index'])+('' if r['sequential_source_detected'] else ' ?') for r in rows])
    fig.suptitle('Unchanged layout: measured channel relations; ? = sequential source not verified; no surveyed azimuths')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/('measured_channel_relations.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)
    dump(out/'completion.json',dict(status='completed',devices=len(rows),individually_and_concurrently_verified=sum(r['probe_detection_passed'] for r in rows),
        geometry_verified=False,physical_positions_changed=False,source='Previously recorded sequential probes from the unchanged layout; file-only analysis'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gate',required=True);p.add_argument('--output',required=True);run(p.parse_args())
