"""Measure speaker-similarity selection without access to ASR hypotheses or test words."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf
import speechbrain
from speechbrain.inference.speaker import SpeakerRecognition
import torch

from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.spatialnet_demo_verification import solo_segment

M=Path('results/metrics')
OUT=M/'spatialnet_corpus_voice_choice'
ORIG=M/'spatialnet_thousand_updates_libricss'
CFG=Path('configs/spatialnet_corpus_voice_choice.json')


def bind(path,obj):
    if path.exists():
        if json.loads(path.read_text())!=obj:raise ValueError('Frozen record changed: '+str(path))
        return
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)


def register():
    sessions=[s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss']
    test={r['source_utterance_id'] for s in sessions if s['split']=='test' for r in s['utterances']}
    sources={r['manifest_utterance_id']:r for r in read_jsonl(M/'libricss_original_asr_dev/inputs.jsonl')}
    enrollment={}
    for s in sorted((s for s in sessions if s['split']=='dev'),key=lambda s:s['session']):
        for r in sorted(s['utterances'],key=lambda u:(u['start'],u['utterance_id'])):
            speaker=r['speaker']
            if speaker in enrollment or r['source_utterance_id'] in test:continue
            occupied=[(t['start'],t['end']) for t in s['utterances'] if t['speaker']!=speaker]
            clip=solo_segment(r['start'],r['end'],occupied,.2,2.)
            if clip is None:continue
            native=sources[r['utterance_id']]
            first=round((clip[0]-r['start'])*16000)
            if first<0 or first+32000>native['frames']:raise ValueError('Development clock')
            enrollment[speaker]=dict(source_id=r['source_utterance_id'],speaker=speaker,path=native['path'],sha256=digest(native['path']),
                session=s['session'],split='dev',start_sample=first,frames=32000,utterance_id=r['utterance_id'])
    speakers={r['utterance_id']:r['speaker'] for s in sessions if s['split']=='test' for r in s['utterances']}
    targets={r['utterance_id']:dict(speaker=speakers[r['manifest_utterance_id']],path=r['path'],session=r['session'])
             for r in read_jsonl(M/'libricss_original_asr_test/inputs.jsonl')}
    if len(targets)!=4479:raise ValueError('Unexpected cohort')
    return enrollment,targets


def main():
    OUT.mkdir(exist_ok=True)
    guard=(OUT/'lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2);torch.manual_seed(2026)
    cfg=json.loads(CFG.read_text());enroll,targets=register()
    hc=Path(os.environ.get('HF_HUB_CACHE',Path.home()/'.cache/huggingface/hub'))
    weights=hc/('models--'+cfg['model'].replace('/','--'))/'snapshots'/cfg['revision']
    hashed={p.name:digest(p) for p in weights.iterdir() if p.is_file()}
    if hashed!=json.loads((M/'spatialnet_demo_verification/protocol.json').read_text())['model_files']:
        raise ValueError('Voice weights changed')
    bind(OUT/'development_enrollment.json',enroll)
    bind(OUT/'protocol.json',dict(config=digest(CFG),enrollment=digest(OUT/'development_enrollment.json'),
        torch=torch.__version__,speechbrain=speechbrain.__version__,device='CPU verifier, CUDA separator',model=hashed,
        weights=digest(ORIG/'model.pt'),worker=digest('experiments/spatialnet_rerender.py'),runner=digest(__file__),
        solo_rule=digest('experiments/spatialnet_demo_verification.py'),native_protocol=digest(ORIG/'protocol.json')))
    begin=time.perf_counter()
    model=SpeakerRecognition.from_hparams(source=str(weights),savedir=str(OUT/'model_links'),overrides={'pretrained_path':str(weights)},run_opts={'device':'cpu'})
    def embed(v):
        with torch.inference_mode():out=model.encode_batch(torch.from_numpy(np.ascontiguousarray(v))[None,:],normalize=False).reshape(-1)
        if out.numel()!=192 or not torch.isfinite(out).all():raise ValueError('Invalid ECAPA result')
        return out
    def cos(v,stream):return float(torch.nn.functional.cosine_similarity(v,stream,dim=0))
    prior={}
    for ident,ref in enroll.items():
        samples,fs=sf.read(ref['path'],start=ref['start_sample'],frames=32000,always_2d=True,dtype='float32')
        if samples.shape!=(32000,7) or fs!=16000:raise ValueError('Development enclosure')
        prior[ident]=embed(samples[:,0])
    setup=time.perf_counter()-begin
    folders=OUT/'groups';folders.mkdir(exist_ok=True)
    expected={'first_utterances'}|{r['session'] for r in targets.values()}
    if len(expected)!=55:raise ValueError('Unexpected recording groups')
    while True:
        for name in sorted(expected,key=lambda n:(n!='first_utterances',n)):
            src=ORIG/'groups'/name;done=folders/(name+'.json')
            if done.exists() or not (src/'completion.json').exists():continue
            sealed=json.loads((src/'completion.json').read_text())
            if digest(src/'separation.jsonl')!=sealed['separation_sha256']:raise ValueError('Changed original PCM ledger')
            batch=read_jsonl(src/'separation.jsonl');out=[];duration=0.
            with tempfile.TemporaryDirectory(prefix='voice_',dir=OUT) as t:
                dest=Path(t)
                cmd=['.venv-gpu/bin/python','-m','experiments.spatialnet_rerender',str(src),str(dest)]
                subprocess.run(cmd,check=True)
                for s in batch:
                    key=s['utterance_id'];target=targets[key];speaker=target['speaker']
                    raw,fs=sf.read(target['path'],dtype='float32',always_2d=True)
                    pcm=np.load(dest/(key+'.npy'),allow_pickle=False)
                    if raw.shape!=(s['samples'],7) or pcm.shape!=(2,len(raw)) or fs!=16000:raise ValueError('Shape changed')
                    if [hashlib.sha256(a.astype('<f4',copy=False).tobytes()).hexdigest() for a in pcm]!=s['output_sha256']:raise ValueError('Shuttle PCM changed')
                    tick=time.perf_counter()
                    vs=[embed(a) for a in pcm];query=embed(raw[:,0])
                    mix=[cos(query,v) for v in vs];ref=[cos(prior[speaker],v) for v in vs] if speaker in prior else []
                    elapsed=time.perf_counter()-tick;duration+=elapsed
                    out.append(dict(key=key,speaker=speaker,mixture_stream=int(np.argmax(mix)),mixture_scores=mix,
                        enrolled_stream=int(np.argmax(ref)) if ref else None,enrolled_scores=ref,output_sha256=s['output_sha256'],
                        verified_input_sha256=s['input_sha256'],cpu_seconds=elapsed))
            ledger=folders/(name+'.jsonl');write_jsonl(ledger,out)
            bind(done,dict(records=len(out),reference_pcm=digest(src/'separation.jsonl'),
                decision_sha256=digest(ledger),protocol=digest(OUT/'protocol.json'),cpu_seconds=duration))
            print(name,len(out),round(duration,2),'seconds',flush=True)
        if all((folders/(name+'.json')).exists() for name in expected):break
        time.sleep(30)
    count=sum(json.loads((folders/(name+'.json')).read_text())['records'] for name in expected)
    if count!=4479:raise ValueError('Incomplete decisions')
    bind(OUT/'predictions_complete.json',dict(total=count,groups={name:digest(folders/(name+'.json')) for name in sorted(expected)},
        protocol=digest(OUT/'protocol.json')))
    print('Startup and enrollment seconds for this process:',setup,flush=True)


if __name__=='__main__':main()
