"""Measure how the four recording conditions and utterance weighting affect RSL test diagnostics."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
sys.path.insert(0,str(base/'recipes'))
from phasecoder_rsl_vad import masks


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def summarize(rows):
    assert rows and all(r['active']>0 for r in rows)
    frames=sum(r['active'] for r in rows)
    return dict(recordings=len(rows),active=frames,
                frame_MAE_deg=sum(r['error_sum'] for r in rows)/frames,
                frame_Acc10_percent=100*sum(r['within10'] for r in rows)/frames,
                per_recording_MAE_deg=float(np.mean([r['error_sum']/r['active'] for r in rows])),
                per_recording_Acc10_percent=100*float(np.mean([r['within10']/r['active'] for r in rows])),
                within10_of_90_when_target_over20_away=sum(r['near90'] for r in rows),
                frames_with_target_over20_from_90=sum(r['eligible90'] for r in rows))


def main():
    inputs=base/'evidence/inputs'
    restored=read(inputs/'rsl-test-restored-wavs.json')
    expected={Path(r['member']).name:r['wav_sha256'] for r in restored['files']}
    evidence=read(inputs/'phase-rsl-independent.json')
    recordings={r['recording']:r for r in evidence['rows']}
    assert len(recordings)==80 and recordings.keys()==expected.keys()
    runs=[root/'outputs'/('phase-rsl-fractional'+s) for s in ('','-independent')]
    reports=[read(d/'webrtc-diagnostic.json') for d in runs]
    known=[{(r['file'],r['mode']):r['mask_sha256'] for r in d['records']} for d in reports]
    assert known[0]==known[1]
    previous=read(inputs/'phase-rsl-appendix-directions.json')
    baseline={(r['recording'],r['mode']):r for r in previous['records']}
    directions=np.asarray(previous['angle_bins_degrees'])
    assert np.array_equal(directions,np.arange(-180,181,10))
    angles_by_type={kind:set() for kind in range(1,5)}
    samples=[]
    # Process the matched quartet at 100 cm and 0 degrees before extending the calculation.
    def key(name):
        _,distance,azimuth,condition=Path(name).stem.split('_')
        return int(distance),int(azimuth),int(condition[1:])

    for name in sorted(expected,key=key):
        distance,azimuth,kind=key(name)
        angles_by_type[kind].add((distance,azimuth))
        wav=root/'data/rsl2019-origin'/name
        raw_sha=sha(wav)
        rec=recordings[name]
        assert raw_sha==expected[name]==rec['audio_sha256']
        outputs=[]
        for role,folder in zip(('primary','independent'),runs,strict=True):
            prediction=folder/wav.with_suffix('.npz').name
            assert sha(prediction)==rec[role+'_sha256']
            with np.load(prediction,allow_pickle=False) as arrays:
                outputs.append(arrays['azimuth'])
        assert np.array_equal(*outputs) and outputs[0].shape==(rec['frames'],38)
        rate,pcm=wavfile.read(wav,mmap=True)
        # The existing diagnostic uses the first raw microphone, and the center of each 250 ms window.
        assert rate==48000 and pcm.dtype==np.int16 and pcm.shape[1]==6
        for mode,mask in enumerate(masks(pcm[:,1:5],rate,rec['frames'])):
            mask_sha=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
            assert mask_sha==known[0][name,mode]
            estimates=directions[outputs[0][mask,:37].argmax(axis=1)]
            errors=np.abs((estimates-azimuth+180)%360-180)
            keep90=abs((azimuth-90+180)%360-180)>20
            r=dict(recording=name,distance_cm=distance,azimuth_deg=azimuth,condition=kind,mode=mode,
                   mask_sha256=mask_sha,active=len(estimates),error_sum=float(errors.sum()),within10=int((errors<=10).sum()),
                   near90=int((np.abs((estimates-90+180)%360-180)<=10).sum()) if keep90 else 0,
                   eligible90=len(estimates) if keep90 else 0)
            assert all(r[k]==baseline[name,mode][k] for k in ('active','within10','error_sum'))
            samples.append(r)
        if len(samples)==16:
            assert [(r['condition'],r['azimuth_deg']) for r in samples[::4]]==[(i,0) for i in range(1,5)]
            print('Four original recordings and 16 published-mask comparisons verified.',flush=True)
    assert len(samples)==320 and len(angles_by_type[1])==20 and all(v==angles_by_type[1] for v in angles_by_type.values())
    result=[]
    for mode in range(4):
        rows=[r for r in samples if r['mode']==mode]
        combined=summarize(rows)
        assert np.isclose(combined['frame_MAE_deg'],previous['modes'][mode]['MAE_deg'],rtol=0,atol=1e-12)
        result.append(dict(mode=mode,all_recordings=combined,
                           recording_types={k:summarize([r for r in rows if r['condition']==k]) for k in range(1,5)}))
    receipt=dict(rsl_archive_sha256=restored['archive_sha256'],input_verification=sha(inputs/'rsl-test-restored-wavs.json'),
                 paired_raw_executions=sha(inputs/'phase-rsl-independent.json'),prior_frame_score=sha(inputs/'phase-rsl-appendix-directions.json'),
                 evaluated_recordings=80,matched_target_positions=20,group_definitions="RSL2019/test_data/Readme.txt",
                 speech_masks="All four WebRTC modes at 10 ms, first raw microphone, center of each 250 ms window.",
                 interpretation="Diagnostic decomposition of two previously independent raw runs. No time-aligned babble or target-speaker activity reference is available.",
                 results=result,per_recording=samples)
    out=inputs/'phase-rsl-test-recording-conditions.json'
    tmp=out.with_suffix('.pending')
    tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    tmp.replace(out)
    for r in result:
        print(r['mode'],[(k,round(v['frame_MAE_deg'],3),round(v['frame_Acc10_percent'],3)) for k,v in r['recording_types'].items()],flush=True)


if __name__=='__main__':
    main()
