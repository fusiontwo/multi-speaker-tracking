"""Compare organizer source/array activity boundaries and the underlying playback audio in static LOCATA."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import signal
from scipy.io import wavfile

from verify_phase_rsl_test_conditions import base, read, root, sha


def activity(path):
    text=path.read_bytes()
    header, data=text.split(b'\n',1)
    assert header.strip()==b'VAD'
    labels=np.fromstring(data,dtype=np.int8,sep=' ')
    assert labels.min()==0 and labels.max()==1
    return labels


def compare_record(name, roster):
    folder=root/'data/locata'
    def original(key):
        path=folder/key
        assert sha(path)==roster[str(key)]
        return path
    relative=Path(name)
    rate,mics=wavfile.read(original(relative),mmap=True)
    assert rate==48000 and mics.shape[1]==12
    centers=np.arange(len(mics)//12000)*12000+6000
    tracks=[]
    for path in sorted((folder/relative.parent).glob('VAD_source_*.txt')):
        key=path.stem.removeprefix('VAD_source_')
        near=relative.parent/path.name
        far=relative.parent/('VAD_benchmark2_'+key+'.txt')
        speech=relative.parent/('audio_source_'+key+'.wav')
        src=activity(original(near))
        arr=activity(original(far))
        sr,dry=wavfile.read(original(speech),mmap=True)
        assert sr==rate and dry.shape==src.shape==arr.shape==(len(mics),)
        u=dry.astype('float64')-np.mean(dry,dtype='float64')
        usq=u@u
        assert usq>0
        lags=[]
        for channel in [0,7]:
            y=mics[:,channel].astype('float64')-np.mean(mics[:,channel],dtype='float64')
            cross=signal.correlate(y,u,'full',method='fft')
            peak=int(np.argmax(np.abs(cross)))
            lags.append(dict(microphone=channel+1,lag_samples=peak-len(u)+1,
                             normalized_correlation=float(cross[peak]/np.sqrt(usq*(y@y)))))
        a=np.flatnonzero(src[1:]!=src[:-1])+1
        b=np.flatnonzero(arr[1:]!=arr[:-1])+1
        matching=bool(len(a)==len(b) and src[0]==arr[0])
        row=dict(source=key,playback_sha256=roster[str(speech)],source_mask_sha256=roster[str(near)],
                 array_mask_sha256=roster[str(far)],samples=len(u),identical_labels=bool(np.array_equal(src,arr)),
                 source_edges=a.tolist(),array_edges=b.tolist(),boundary_differences_samples=(b-a).tolist() if matching else None,
                 different_samples=int(np.count_nonzero(src!=arr)),different_frame_centers=int(np.count_nonzero(src[centers]!=arr[centers])),
                 waveform_lags=lags)
        tracks.append((row,src[centers],arr[centers]))
    a=np.stack([s for _,s,_ in tracks])
    b=np.stack([s for _,_,s in tracks])
    return dict(recording=name,raw_array_sha256=roster[name],frames=len(centers),tracks=[r for r,_,_ in tracks],
                different_source_activity_at_center=int(np.any(a!=b,axis=0).sum()),
                changed_single_active_selection=int(np.count_nonzero((a.sum(axis=0)==1)!=(b.sum(axis=0)==1))))


def main(full):
    inputs=base/'evidence/inputs'
    manifest=root/'data/locata/manifest.json'
    roster={r['file']:r['sha256'] for r in read(manifest)}
    sources=sorted(n for n in roster if n.endswith('/audio_array_benchmark2.wav'))
    assert len(sources)==31
    manual=root/'docs/locata.pdf'
    text=subprocess.check_output(['pdftotext','-layout',manual,'-'],text=True)
    compact=' '.join(text.split())
    assert 'no Recording 2 for Task 2 and a corrected source signal and voice activity labeling for Recording 3 of Task 2' in compact
    exceptional='dev/task2/recording3/benchmark2/audio_array_benchmark2.wav'
    assert exceptional in sources and not any(n.startswith('dev/task2/recording2/') for n in sources)
    pilot=inputs/'phase-locata-source-clock-pilot.json'
    cases=[exceptional,'dev/task1/recording1/benchmark2/audio_array_benchmark2.wav']
    rows=[]
    prior={}
    if full:
        previous=read(pilot)
        assert previous['code']==sha(Path(__file__)) and previous['input_manifest_sha256']==sha(manifest)
        prior={r['recording']:r for r in previous['rows']}
        assert set(prior)==set(cases)
    for name in sources if full else cases:
        if name in prior:
            row=prior[name]
            assert row['raw_array_sha256']==roster[name]
        else:
            row=compare_record(name,roster)
        rows.append(row)
    checks=read(inputs/'phase-static-roster-control.json')
    hypothetical,=[r for r in checks['leave_one_out'] if r['omitted']==exceptional]
    result=dict(code=sha(Path(__file__)),input_manifest_sha256=sha(manifest),organizer_document_sha256=sha(manual),
                corpus_url='https://zenodo.org/records/3630471',original_challenge_counts=dict(task1=16,task2=16),
                final_release_counts=dict(task1=16,task2=15),phasecoder_counts=checks['paper_tasks'],rows=rows,
                recordings=len(rows),sources=sum(len(r['tracks']) for r in rows),centers=sum(r['frames'] for r in rows),
                identical_source_and_array_masks=[(r['recording'],x['source']) for r in rows for x in r['tracks'] if x['identical_labels']],
                changed_center_activity=sum(r['different_source_activity_at_center'] for r in rows),
                changed_single_active_selection=sum(r['changed_single_active_selection'] for r in rows),
                diagnostic_if_corrected_recording_also_omitted=hypothetical['diagnostic'],
                omitted_recording_score_receipt_sha256=sha(inputs/'phase-static-roster-control.json'),
                scope='The final official corpus omits the second development Task 2 recording and corrects the third. '
                      'We measured delays on the original source and microphone audio. Whether PhaseCoder retained the corrected recording is unknown.')
    out=inputs/'phase-locata-source-clock.json' if full else pilot
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['recordings'],result['sources'],result['changed_center_activity'],result['changed_single_active_selection'],
          len(result['identical_source_and_array_masks']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    main(parser.parse_args().full)
