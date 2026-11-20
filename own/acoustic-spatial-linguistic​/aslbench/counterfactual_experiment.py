"""Clean-source counterfactuals and misleading hints with known complete waveforms."""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
import torch
from .common import ROOT, SR, dump, normalize, progress
from .language_experiment import TextModel
from .audio_language_experiment import AudioModel, INSTRUCTION, score, canonical_turns
from .models import AcousticModels
from .metrics import wer


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    hw=Path(args.hardware);hardware=json.loads((hw/'sequential_summary.json').read_text())
    valid=[r['device_index'] for r in hardware['rows'] if r['accepted']]
    if len(valid)<2:raise RuntimeError('Need two validated measured responses')
    speakers=sorted(p for p in (ROOT/'data/LibriSpeech/dev-clean').iterdir() if p.is_dir())
    cases=[]
    for rep in range(5):
        rng=np.random.default_rng(2026111800+rep)
        selected=[speakers[i] for i in rng.choice(len(speakers),2,replace=False)]
        paths=[];texts=[];images=[];responses=rng.choice(valid,2,replace=False)
        for spk,device in zip(selected,responses):
            files=sorted(spk.glob('*/*.flac'));files=files[len(files)//2:]
            path=next(p for p in files if 4<=sf.info(p).duration<=15)
            dry,rate=sf.read(path,dtype='float32')
            if rate!=SR:raise ValueError('Unexpected clean source rate')
            h=np.load(hw/f'device_{device:02d}_rir.npz')['responses'][:2,:,0].mean(axis=0)
            images.append(signal.fftconvolve(dry,h).astype(np.float32))
            paths.append(str(path))
            lookup=dict(line.split(' ',1) for line in next(path.parent.glob('*.trans.txt')).read_text().splitlines())
            texts.append(lookup[path.stem])
        n=max(map(len,images));images=[np.pad(x,(0,n-len(x))) for x in images]
        images=[x/max(float(np.sqrt(np.mean(x*x))),1e-12) for x in images]
        for sir in [-5,0,5]:
            sources=[images[0].copy(),images[1]*10**(-sir/20)]
            gain=.2/max(float(np.max(abs(sources[0]+sources[1]))),1e-12)
            sources=[x*gain for x in sources];mixture=sources[0]+sources[1]
            cid=f'pair{rep}_sir{sir}';folder=out/cid;folder.mkdir(parents=True,exist_ok=True)
            sf.write(folder/'mixture.wav',mixture,SR,subtype='FLOAT')
            for i,x in enumerate(sources):sf.write(folder/f'isolated_{i}.wav',x,SR,subtype='FLOAT')
            ref=[dict(speaker=spk.name,text=text) for spk,text in zip(selected,texts)]
            fulltext=' '.join(texts);token='spaceship' if 'spaceship' not in normalize(fulltext).split() else 'cyberdragon'
            misleading=' '.join([token]+fulltext.split()[1:])
            case=dict(id=cid,repeat=rep,SIR=sir,reference=ref,source_files=paths,measured_response_devices=responses.tolist(),
                audio_seconds=n/SR,correct_hint=fulltext,misleading_hint=misleading,counterfactual_token=token)
            dump(folder/'case.json',case);cases.append(case)
    dump(out/'protocol.json',dict(cases=len(cases),conditions=['isolated_source_0','isolated_source_1','raw_mixture','raw_correct_hint','raw_misleading_hint','text_correct_hint','text_misleading_hint'],
        source='Five fixed clean-speaker pairings, query-half utterances, SIR -5/0/5 dB; full utterances plus complete measured transfer tails',
        target='Measured reference-microphone source image, without competing source',
        purpose='Compare isolated-source ASR/ALM with mixture response and conflicting text hints',
        truth='Complete source-file transcripts; no cropped-word transcript substitution',
        interpretation='Isolated-source recognizability is a model-based audibility proxy, not human listening evidence',
        tier='Measured-response synthetic; not simultaneous physical playback',
        oracle_hint='correct_hint is reference text, explicitly oracle, unlike the ASR hint in main C3'))
    asr=AcousticModels(asr=True,embedding=False)
    for case in cases:
        folder=out/case['id'];path=folder/'asr_counterfactual.json'
        if path.exists():continue
        outputs=[]
        for i,ref in enumerate(case['reference']):
            x,_=sf.read(folder/f'isolated_{i}.wav',dtype='float32');response=asr.transcribe(x)
            dry,rate=sf.read(case['source_files'][i],dtype='float32')
            if rate!=SR:raise ValueError('Unexpected original clean source rate')
            dry_response=asr.transcribe(dry)
            outputs.append(dict(speaker=ref['speaker'],response=response,metrics=wer(ref['text'],response['text']),
                dry_source_response=dry_response,dry_source_metrics=wer(ref['text'],dry_response['text']),
                comparison='Original dry source versus isolated measured reference-microphone image'))
        x,_=sf.read(folder/'mixture.wav',dtype='float32');mixture=asr.transcribe(x)
        dump(path,dict(isolated_sources=outputs,mixture=mixture))
    del asr;gc.collect();torch.cuda.empty_cache()
    model=TextModel()
    for case in cases:
        for name,hint in [('text_correct_hint',case['correct_hint']),('text_misleading_hint',case['misleading_hint'])]:
            path=out/case['id']/(name+'.json')
            if path.exists():continue
            response=model.generate(INSTRUCTION+'\nNo audio is available. Existing transcript: '+hint,384)
            dump(path,dict(case=case['id'],condition=name,hint=hint,response=response,metrics=score(case['reference'],response),
                counterfactual_token_copied=case['counterfactual_token'] in normalize(' '.join(s['text'] for s in canonical_turns(response))).split()))
    del model;gc.collect();torch.cuda.empty_cache();model=AudioModel()
    for case in cases:
        folder=out/case['id']
        variants=[('isolated_source_0','isolated_0.wav',None,[case['reference'][0]]),
                  ('isolated_source_1','isolated_1.wav',None,[case['reference'][1]]),
                  ('raw_mixture','mixture.wav',None,case['reference']),
                  ('raw_correct_hint','mixture.wav',case['correct_hint'],case['reference']),
                  ('raw_misleading_hint','mixture.wav',case['misleading_hint'],case['reference'])]
        for name,filename,hint,ref in variants:
            path=folder/(name+'.json')
            if path.exists():continue
            x,_=sf.read(folder/filename,dtype='float32');response=model.generate(x,hint)
            dump(path,dict(case=case['id'],condition=name,hint=hint,response=response,metrics=score(ref,response),
                counterfactual_token_copied=case['counterfactual_token'] in normalize(' '.join(s['text'] for s in canonical_turns(response))).split()))
            progress('C3_counterfactual',case=case['id'],condition=name)
    conditions=['isolated_source_0','isolated_source_1','raw_mixture','raw_correct_hint','raw_misleading_hint','text_correct_hint','text_misleading_hint']
    completed=sum((out/c['id']/(condition+'.json')).exists() for c in cases for condition in conditions)
    if completed!=len(cases)*7:raise RuntimeError('Incomplete clean-source counterfactual grid')
    dump(out/'completion.json',dict(status='completed',cases=len(cases),expected=len(cases)*7,completed=completed))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hardware',required=True);p.add_argument('--output',required=True)
    run(p.parse_args())
