"""Test target activity in matched RSL playback intervals using the paired undisturbed microphone signal."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from verify_phase_rsl_test_conditions import base, read, root, sha
from phasecoder_rsl_vad import webrtcvad


def load_signal(path, expected):
    assert sha(path)==expected
    sr,pcm=wavfile.read(path,mmap=True)
    assert sr==48000 and pcm.dtype==np.int16 and pcm.shape[1]==6
    mic=np.ascontiguousarray(pcm[:,1])
    chunks=mic[:len(mic)//480*480].reshape(-1,480)
    masks=[]
    for mode in range(4):
        vad=webrtcvad.Vad(mode)
        masks.append([vad.is_speech(chunk.tobytes(),sr) for chunk in chunks])
    return signal.resample_poly(mic.astype('float64'),1,6),np.array(masks,dtype=bool)


def waveform_lag(clean, disturbed, start, initial):
    width=28000
    radius=480
    x=clean[start:start+width]
    left=max(0,start+initial-radius)
    right=min(len(disturbed), start+initial+radius+width)
    y=disturbed[left:right]
    assert len(x)==width and len(y)>=width
    x=x-x.mean()
    corr=signal.correlate(y,x,'valid',method='fft')
    kernel=np.ones(width)
    energy=signal.fftconvolve(y*y,kernel,'valid')-signal.fftconvolve(y,kernel,'valid')**2/width
    rho=corr/np.sqrt((x@x)*np.maximum(energy,1.e-6))
    k=int(np.argmax(rho))
    return left+k-start,float(rho[k])


def metrics(mask,errors):
    chosen=errors[mask]
    return dict(frames=len(chosen),absolute_degrees=int(chosen.sum()),within_ten=int((chosen<=10).sum()))


def compare(row, pairs, native_masks, dest):
    shifts=[]
    clean_name=row['files'][0]
    clean,activity=load_signal(root/'data/rsl2019-origin'/clean_name,row['raw_sha256'][0])
    names=row['files']
    for k,fit in enumerate(row['comparisons'],1):
        name=names[k]
        record=pairs[name]
        mix,mix_activity=load_signal(root/'data/rsl2019-origin'/name,record['audio_sha256'])
        assert record['audio_sha256']==row['raw_sha256'][k] and record['changed_probabilities']==0
        predictions=[]
        for role,run in [('primary','phase-rsl-fractional'),('independent','phase-rsl-fractional-independent')]:
            path=root/'outputs'/run/Path(name).with_suffix('.npz')
            assert sha(path)==record[role+'_sha256']
            with np.load(path,allow_pickle=False) as data:
                predictions.append(data['azimuth'][:,:37].argmax(axis=1)*10-180)
        assert np.array_equal(*predictions)
        n=record['frames']
        centers=np.arange(n)*2000+1000 # central time of each 250 ms window at 8 kHz
        mix_mask=mix_activity[:,centers//80]
        for mode in range(4):
            assert hashlib.sha256(np.packbits(mix_mask[mode]).tobytes()).hexdigest()==native_masks[name,mode]
        keep=np.zeros(n,dtype=bool)
        source_tick=np.full(n,-1,dtype='int32')
        lags=[]
        for rec in fit['heldout']:
            if rec['peak']<.60 or abs(rec['peak_lag']*.020-fit['lag_seconds'])>.1000000001:
                continue
            at=rec['reference_start']*160
            lag,rho=waveform_lag(clean,mix,at,rec['peak_lag']*160)
            selected=(centers>=at+lag)&(centers<at+28000+lag)
            assert not np.any(keep & selected)
            keep|=selected
            source_tick[selected]=(centers[selected]-lag)//80
            lags.append(dict(clean_sample_8k=at,lag_samples_8k=lag,normalized_pcm_correlation=rho))
        assert len(lags)==fit['heldout_support'] and np.all(source_tick[keep]<activity.shape[1])
        errors=np.abs((predictions[0]-row['azimuth_deg']+180)%360-180)
        target_mask=activity[:,source_tick[keep]]
        observed=mix_mask[:,keep]
        e=errors[keep]
        modes=[]
        for m in range(4):
            masks=dict(observed=observed[m],undisturbed=target_mask[m],
                       observed_only=observed[m]&~target_mask[m],undisturbed_only=~observed[m]&target_mask[m])
            modes.append({label:metrics(mask,e) for label,mask in masks.items()})
        dest.mkdir(exist_ok=True)
        path=dest/(Path(name).stem+'.npz')
        arrays=dict(centers_frame=np.flatnonzero(keep),clean_vad_10ms_index=source_tick[keep],
                    observed=observed,undisturbed=target_mask,absolute_angle_error=e)
        if path.exists():
            with np.load(path,allow_pickle=False) as old:
                assert old.files==list(arrays) and all(np.array_equal(old[key],v) for key,v in arrays.items())
        else:
            pending=path.with_suffix('.pending.npz')
            np.savez_compressed(pending,**arrays)
            pending.replace(path)
        shifts.append(dict(recording=name,undisturbed_file=clean_name,condition=k+1,frames=n,supported=int(keep.sum()),
                           output_sha256=sha(path),modes=modes,windows=lags))
    return shifts


def main(full):
    inputs=base/'evidence/inputs'
    label='phase-rsl-cross-condition-playback'+('' if full else '-pilot')+'.json'
    evidence=read(inputs/label)
    paired=inputs/'phase-rsl-independent.json'
    native=inputs/'phase-rsl-test-recording-conditions.json'
    all_pairs={r['recording']:r for r in read(paired)['rows']}
    masks={(r['recording'],r['mode']):r['mask_sha256'] for r in read(native)['per_recording']}
    dest=root/'outputs/phase-rsl-transferred-activity'
    groups=[]
    pilot=inputs/'phase-rsl-transferred-activity-pilot.json'
    for i,row in enumerate(evidence['groups']):
        if full and i==0:
            prior=read(pilot)
            assert prior['code']==sha(Path(__file__)) and prior['raw_runs']==sha(paired)
            subset=prior['comparisons']
            assert [r['recording'] for r in subset]==row['files'][1:]
            assert all(sha(dest/(Path(r['recording']).stem+'.npz'))==r['output_sha256'] for r in subset)
        else:
            subset=compare(row,all_pairs,masks,dest)
        groups.extend(subset)
    summary={}
    for condition in [2,3,4]:
        rows=[r for r in groups if r['condition']==condition]
        summary[condition]=[]
        for m in range(4):
            entry={}
            for key in rows[0]['modes'][m]:
                counts={k:sum(r['modes'][m][key][k] for r in rows) for k in ('frames','absolute_degrees','within_ten')}
                frames=counts['frames']
                entry[key]=dict(**counts,MAE=counts['absolute_degrees']/frames if frames else None,
                                Acc10=100*counts['within_ten']/frames if frames else None)
            summary[condition].append(entry)
    results=dict(code=sha(Path(__file__)),alignment=sha(inputs/label),raw_runs=sha(paired),observed_masks=sha(native),
                 comparisons=groups,summary=summary,
                 scope='Only spectrally supported held-out windows. Refine the clock with raw PCM independently of speech or model scores. '
                       'Evaluate the original four WebRTC modes on undisturbed sound transferred to the same centers. '
                       'This does not establish the unpublished PhaseCoder activity mask.')
    output=inputs/'phase-rsl-transferred-activity.json' if full else pilot
    output.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(len(groups),sum(r['supported'] for r in groups),
          {k:(v[0]['observed']['frames'],v[0]['undisturbed']['frames']) for k,v in summary.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    main(parser.parse_args().full)
