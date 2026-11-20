"""WOLF array/headset windows and explicit unverified reference candidates.

Headset ASR is a review aid, never human ground truth. Preserve source channels,
timings and every transcript so a reviewer can replace the candidate manifest.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from .common import ROOT,SR,dump,sha,progress
from .models import AcousticModels


REFERENCE_STATUS='UNVERIFIED headset-ASR reference candidates; crosstalk and transcription errors possible; no official WOLF WER/DER claim'


def run(args):
    root=ROOT.parents[1]/'wolf-dataset';out=Path(args.output).resolve()
    folders=sorted(root.glob('wolf_*/audio'))
    plan=[]
    for folder in folders:
        arrays=sorted(folder.glob('*_array[1-8].wav'));heads=sorted(folder.glob('*_[A-Z].wav'))
        if len(arrays)!=8 or not heads:raise RuntimeError(f'Incomplete WOLF channels: {folder}')
        infos=[sf.info(p) for p in arrays+heads]
        if len({i.samplerate for i in infos})!=1:raise RuntimeError('Mismatched WOLF source sample rates')
        duration=min(i.duration for i in infos);length=min(120.,duration)
        start=(duration-length)/2
        plan.append(dict(session=folder.parent.name,arrays=[str(p) for p in arrays],headsets=[str(p) for p in heads],
                         source_rate=infos[0].samplerate,start=start,end=start+length))
    dump(out/'selection.json',dict(rule='Centered 120-second window from every locally available WOLF recording; chosen before inference',
        source_reference='https://www.idiap.ch/en/dataset/wolf',recordings=plan,
        reference_status=REFERENCE_STATUS,selected_array_channels='array1..array7 for fixed seven-channel CSS; array8 retained in original recording',
        scope='All 14 local recordings, not a claim to cover every file in the original corpus release'))
    model=AcousticModels(asr=True,embedding=False);manifest=[];review=[]
    for c in plan:
        folder=out/c['session'];folder.mkdir(parents=True,exist_ok=True)
        def load(path):
            x,rate=sf.read(path,start=round(c['start']*c['source_rate']),stop=round(c['end']*c['source_rate']),dtype='float32')
            if x.ndim!=1:raise RuntimeError('Expected one channel in each WOLF WAV')
            g=np.gcd(rate,SR);return resample_poly(x,SR//g,rate//g).astype(np.float32)
        audio=folder/'array7.wav'
        if not audio.exists():
            channels=[load(p) for p in c['arrays'][:7]]
            if len({len(x) for x in channels})!=1:raise RuntimeError('WOLF array channel lengths differ')
            sf.write(audio,np.stack(channels,1),SR,subtype='FLOAT')
        refs=[]
        for path in c['headsets']:
            name=Path(path).stem;result=folder/(name+'_asr.json');wave=folder/(name+'.wav')
            if not result.exists():
                x=load(path);sf.write(wave,x,SR,subtype='FLOAT')
                dump(result,dict(source=path,source_start=c['start'],reference_status=REFERENCE_STATUS,asr=model.transcribe(x)))
            tr=json.loads(result.read_text())['asr']
            for i,s in enumerate(tr['segments']):
                words=[dict(symbol=w['word'],start=w['start'],end=w['end']) for w in tr['words']
                       if s['start']<=((w['start']+w['end'])/2)<s['end']]
                refs.append(dict(start=s['start'],end=s['end'],speaker=name,text=s['text'],words=words))
                review.append(dict(session=c['session'],headset=name,segment=i,start=s['start'],end=s['end'],
                    candidate_text=s['text'],verified_text='',verified_speaker='',verified_start='',verified_end='',
                    keep='',reviewer='',headset_audio=str(wave),array_audio=str(audio)))
        info=sf.info(audio)
        row=dict(id=c['session'],sample_rate=SR,num_samples=info.frames,channel_ids=list(range(7)),
                 audio_files=[dict(path=str(audio),file_channels=list(range(7)),channel_ids=list(range(7)))],
                 segments=sorted(refs,key=lambda r:(r['start'],r['speaker'])),
                 metadata=dict(dataset='wolf',meeting_id=c['session'],reference_status=REFERENCE_STATUS,
                               source_start=c['start'],source_end=c['end'],human_verified=False,
                               audio_sha256=sha(audio)),target=None)
        dump(folder/'reference_candidates.json',row);manifest.append(row)
        dump(out/'manifest_candidates.json',manifest)
        progress('WOLF_prepare',session=c['session'],headsets=len(c['headsets']),candidate_segments=len(refs))
    if len(manifest)!=len(plan):raise RuntimeError('Incomplete WOLF preparation')
    with (out/'human_review.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
    dump(out/'completion.json',dict(status='completed',recordings=len(manifest),candidate_segments=len(review),
        verified_reference_available=False,reference_status=REFERENCE_STATUS,
        review_instructions='Listen to array and headset audio, correct all text, speakers and boundaries, mark keep yes/no and reviewer. Do not treat blank review cells as confirmation.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);run(p.parse_args())
