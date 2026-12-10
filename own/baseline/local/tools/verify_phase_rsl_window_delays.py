"""Compare six measured microphone-pair lags with the target and PhaseCoder directions in RSL test audio."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from scipy.io import wavfile

from verify_phase_rsl_test_conditions import base,root,read,sha,masks
sys.path.insert(0,str(base/'recipes'))
from phasecoder_rsl_calibration import compare_delays


def geometric_lags(angles,range_cm,coords,rate):
    theta=np.deg2rad(angles)
    positions=range_cm/100*np.stack([np.cos(theta),np.sin(theta),np.zeros_like(theta)],axis=-1)
    travel=np.linalg.norm(positions[:,None,:]-coords[None],axis=2)
    return np.stack([(travel[:,i]-travel[:,j])*rate/343 for i,j in combinations(range(4),2)],axis=-1)


def measure(raw,rate,coords):
    fft=2048
    width=rate//4
    length=(len(raw)//width)*width
    raw=raw[:length].reshape(-1,width,4)
    freqs=np.fft.rfftfreq(fft,1/rate)
    band=(freqs>=300)&(freqs<=4000)
    measured=[]
    for start in range(0,len(raw),16):
        block=raw[start:start+16,:width//fft*fft].reshape(-1,width//fft,fft,4)
        spectra=np.fft.rfft(block*np.hanning(fft)[None,None,:,None],axis=2)
        pairs=[]
        for i,j in combinations(range(4),2):
            cross=(spectra[:,:,:,i]*spectra[:,:,:,j].conj()).mean(axis=1)
            phat=np.where(band[None],cross/np.maximum(abs(cross),1e-12),0)
            gcc=np.fft.irfft(phat,n=fft,axis=1)
            bound=int(np.ceil(rate*np.linalg.norm(coords[i]-coords[j])/343.))
            lags=np.arange(-bound,bound+1)
            pairs.append(lags[gcc[:,lags%fft].argmax(axis=1)])
        measured.append(np.stack(pairs,axis=1))
    return np.concatenate(measured).astype('int8')


def verify(full):
    evidence=base/'evidence/inputs'
    pair=read(evidence/'phase-rsl-independent.json')
    source=read(evidence/'phase-rsl-test-recording-conditions.json')
    corpus={row['recording']:row for row in pair['rows']}
    catalog={row['recording']:row for row in source['per_recording'] if row['mode']==0}
    hashes={(r['recording'],r['mode']):r['mask_sha256'] for r in source['per_recording']}
    geometry=root/'outputs/phase-rsl-fractional/array-geometry.json'
    xyz=np.asarray(read(geometry)['meters'])
    assert len(catalog)==len(corpus)==80 and xyz.shape==(4,3)
    selected=sorted(catalog) if full else sorted(n for n,r in catalog.items() if r['distance_cm']==100 and r['azimuth_deg']==0)
    assert len(selected)==(80 if full else 4)
    dest=root/'outputs/phase-rsl-target-delay-test'
    dest.mkdir(exist_ok=True)
    bins=np.arange(-180,181,10)
    rows=[]
    for n in selected:
        spec=catalog[n]
        record=corpus[n]
        wav=root/'data/rsl2019-origin'/n
        assert sha(wav)==record['audio_sha256']
        rate,pcm=wavfile.read(wav,mmap=True)
        assert rate==48000 and pcm.dtype==np.int16 and pcm.shape[1]==6
        prediction=root/'outputs/phase-rsl-fractional'/wav.with_suffix('.npz').name
        assert sha(prediction)==record['primary_sha256'] and record['changed_probabilities']==0
        with np.load(prediction,allow_pickle=False) as f: probs=f['azimuth']
        angles=bins[probs[:,:37].argmax(axis=1)]
        target=spec['azimuth_deg']
        distance=spec['distance_cm']
        path=dest/wav.with_suffix('.npz').name
        receipt=path.with_suffix('.json')
        code=sha(Path(__file__))
        if receipt.exists():
            saved=read(receipt)
            assert saved==dict(code=code,wave=sha(wav),pred=sha(prediction),out=sha(path))
        else:
            lags=measure(pcm[:,1:5],rate,xyz)
            temp=path.with_suffix('.partial')
            with temp.open('wb') as f: np.savez_compressed(f,lags=lags)
            temp.replace(path)
            receipt.write_text(json.dumps(dict(code=code,wave=sha(wav),pred=sha(prediction),out=sha(path)))+'\n')
        with np.load(path,allow_pickle=False) as f: lags=f['lags']
        assert lags.shape==(len(probs),6)
        calibration=compare_delays(pcm[:rate//4],rate,xyz,distance,target)
        assert np.array_equal(lags[0],[p['measured_delay_samples'] for p in calibration['pairs']])
        label_lags=geometric_lags([target],distance,xyz,rate)
        assert np.allclose(label_lags[0],[p['geometry_delay_samples'] for p in calibration['pairs']])
        model_lags=geometric_lags(angles,distance,xyz,rate)
        label_mae=np.abs(lags-label_lags).mean(axis=1)
        model_mae=np.abs(lags-model_lags).mean(axis=1)
        err=np.abs((angles-target+180)%360-180)
        row=dict(recording=n,condition=spec['condition'],azimuth_deg=target,distance_cm=distance,
                 pair_lags_sha256=sha(path),frames=len(lags),diagnostics={})
        windows=list(masks(pcm[:,1:5],rate,len(probs)))
        for mode,mask in enumerate(windows):
            assert hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()==hashes[n,mode]
            wrong=mask&(err>10)
            row['diagnostics'][str(mode)]=dict(active=int(mask.sum()),wrong=int(wrong.sum()),
                target_lag_absolute_sum=float(label_mae[mask].sum()),model_lag_absolute_sum=float(model_mae[mask].sum()),
                target_closer_on_errors=int((wrong&(label_mae<model_mae-1e-10)).sum()),
                prediction_closer_on_errors=int((wrong&(model_mae<label_mae-1e-10)).sum()))
        rows.append(row)
    result=dict(geometry_sha256=sha(geometry),paired_raw_sha256=sha(evidence/'phase-rsl-independent.json'),
                masks_sha256=sha(evidence/'phase-rsl-test-recording-conditions.json'),frames=sum(r['frames'] for r in rows),rows=rows,
                scope='GCC-PHAT using the independently checked array geometry and native 48 kHz PCM. Pair-delay fit is an acoustic diagnostic. Neither a benchmark mask nor a replacement localization prediction.')
    tag='full' if full else 'pilot'
    output=evidence/f'phase-rsl-target-delay-{tag}.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(tag,len(rows),result['frames'],[(m,sum(r['diagnostics'][m]['wrong'] for r in rows),sum(r['diagnostics'][m]['target_closer_on_errors'] for r in rows),sum(r['diagnostics'][m]['prediction_closer_on_errors'] for r in rows)) for m in rows[0]['diagnostics']],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true')
    verify(p.parse_args().full)
