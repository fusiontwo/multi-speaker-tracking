"""Isolate how much 250 ms speech-mask aggregation changes the paired RSL test metrics."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import wavfile

from verify_phase_rsl_test_conditions import base, root, read, sha
from phasecoder_rsl_vad import webrtcvad


def verify_threshold():
    repo = root/'src/gi-doaenet'
    rev = subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()
    assert rev == 'af865978c783f309fc929f0f2499769a1c5499d5'
    src = repo/'model/main.py'
    fft = repo/'model/FFT.py'
    for path in (src,fft):
        assert path.read_bytes() == subprocess.check_output(['git','-C',repo,'show',rev+':'+str(path.relative_to(repo))])
    calls = [n for n in ast.walk(ast.parse(src.read_bytes())) if isinstance(n,ast.Call)
             and isinstance(n.func,ast.Name) and n.func.id=='ConvSTFT']
    assert len(calls)==1
    threshold = next(ast.literal_eval(k.value) for k in calls[0].keywords if k.arg=='vad_threshold')
    assert threshold == .6666 and sha(fft)=='e2cf7b380f8229d877c1d5adba35c365f02b4a1028bc0aec27e70872f68f7c20'
    return dict(commit=rev,model_sha256=sha(src),framing_sha256=sha(fft),threshold=threshold,
                native_fft_samples=512,native_hop_samples=128)


def metrics(rows):
    active = sum(r['active'] for r in rows)
    return dict(active=active, MAE_deg=sum(r['error_degrees'] for r in rows)/active,
                Acc10_percent=100*sum(r['within10'] for r in rows)/active)


def main(pilot):
    inputs = base/'evidence/inputs'
    gi = verify_threshold()
    raw = read(inputs/'rsl-test-restored-wavs.json')
    waves = {Path(r['member']).name:r for r in raw['files']}
    paired_path = inputs/'phase-rsl-independent.json'
    paired = read(paired_path)
    previous_path = inputs/'phase-rsl-test-recording-conditions.json'
    previous = {(r['recording'],r['mode']):r for r in read(previous_path)['per_recording']}
    assert len(waves)==paired['recordings']==80 and len(previous)==320
    runs = [root/'outputs'/('phase-rsl-fractional'+s) for s in ('','-independent')]
    rows = []
    for item in paired['rows']:
        name = item['recording']
        if pilot and name != 'test_100_00_t1.wav':
            continue
        path = root/'data/rsl2019-origin'/name
        assert sha(path)==waves[name]['wav_sha256']==item['audio_sha256']
        frames = item['frames']
        rate, pcm = wavfile.read(path,mmap=True)
        assert rate==48000 and pcm.shape[1]==6 and pcm.dtype==np.int16
        predictions = []
        for env,d in zip(('primary','independent'),runs,strict=True):
            post=d/path.with_suffix('.npz').name
            assert sha(post)==item[env+'_sha256']
            with np.load(post,allow_pickle=False) as archive:
                predictions.append(archive['azimuth'])
        assert np.array_equal(*predictions) and predictions[0].shape==(frames,38)
        target=int(path.stem.split('_')[2])
        direction=predictions[0][:,:37].argmax(axis=1)*10-180
        errors=abs((direction-target+180)%360-180)
        audio=np.ascontiguousarray(pcm[:frames*12000,1]).reshape(frames*25,480)
        for mode in range(4):
            vad=webrtcvad.Vad(mode)
            activity=np.fromiter((vad.is_speech(f.tobytes(),rate) for f in audio),bool,len(audio)).reshape(frames,25)
            center=activity[:,12]
            threshold=activity.mean(axis=1)>=gi['threshold']
            row=dict(recording=name,mode=mode,frames=frames,
                     raw_vad_sha256=hashlib.sha256(np.packbits(activity).tobytes()).hexdigest(),
                     newly_active=int((threshold & ~center).sum()),newly_inactive=int((center & ~threshold).sum()))
            for label,mask in [('center',center),('coverage',threshold)]:
                values=errors[mask]
                row[label]=dict(active=len(values),error_degrees=int(values.sum()),within10=int((values<=10).sum()),
                                mask_sha256=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest())
            before=previous[(name,mode)]
            assert row['center']==dict(active=before['active'],error_degrees=before['error_sum'],
                                       within10=before['within10'],mask_sha256=before['mask_sha256'])
            rows.append(row)
    assert len(rows)==(4 if pilot else 320)
    summary=[]
    for mode in range(4):
        selected=[r for r in rows if r['mode']==mode]
        summary.append(dict(mode=mode,center=metrics([r['center'] for r in selected]),
                            coverage=metrics([r['coverage'] for r in selected]),
                            newly_active=sum(r['newly_active'] for r in selected),
                            newly_inactive=sum(r['newly_inactive'] for r in selected)))
    out=inputs/('phase-rsl-activity-windows'+('-pilot' if pilot else '')+'.json')
    result=dict(recordings=len(rows)//4,all_windows=sum(r['frames'] for r in rows if r['mode']==0),
                paired_raw_execution_sha256=sha(paired_path),original_center_diagnostic_sha256=sha(previous_path),
                gi_comparator=gi,rule='Apply the GI-DOAEnet activity fraction to the measured 250 ms PhaseCoder window, using 25 WebRTC 10 ms decisions.',
                scope='Controlled change to a diagnostic scoring mask. The PhaseCoder paper does not publish the frame mask. GI-DOAEnet has a different native window length.',
                summary=summary,recording_modes=rows)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(out,summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
