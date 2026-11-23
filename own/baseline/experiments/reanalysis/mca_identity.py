"""Recover the exact native NOTSOFAR activity at recording scope, for fixed-ID scoring."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import kaldiio
import numpy as np
import torch

from baselines.mca_dcf_ds.upstream import load_predecessor_nsd
from evaluation.io import digest,read_jsonl
from experiments import notsofar_precursor as native
from experiments.reanalysis.census import OUT,read
from experiments.reanalysis.matched import MCA
from scripts.serial_experiments import save


def main():
    sessions={s['session']:s for s in read_jsonl(native.MANIFEST) if s['dataset']=='notsofar'}
    state=torch.load(MCA/'selected.pt',map_location='cpu',weights_only=True,mmap=True)
    model,_=load_predecessor_nsd(native.PARENT)
    model.load_state_dict(state['nsd'],strict=True)
    model.eval()
    with kaldiio.ReadHelper('ark:'+native.BANK) as reader:
        bank=np.stack([v for _,v in reader]).reshape(-1,100)
    dst=OUT/'native_activity'
    dst.mkdir(exist_ok=True)
    for i in range(18,36):
        case=read(OUT/'matched'/f'{i:02}_mca.json')
        sid=case['session'];s=sessions[sid];name=case['recording']
        rec=next(r for r in s['recordings'] if r['recording']==name)
        archived=MCA/sid/'activity.json'
        target=dst/(sid+'.json')
        if target.exists():
            segments=read(target)['segments']
        elif archived.is_file():
            assert digest(archived)==read(archived.parent/'complete.json')['segments_sha256']
            segments=read(archived)
        else:
            with TemporaryDirectory(dir='/dev/shm',prefix='activity-') as directory:
                root=Path(directory)
                cached=native.OUT/s['split']/sid/name
                if (cached/'complete.json').is_file():
                    meta=read(cached/'complete.json')
                    prior=cached/'sc_prior.json'
                    assert digest(prior)==meta['files']['sc_prior.json'] and meta['source_sha256']==case['source_hashes'][0]
                else:
                    plan=root/'audio.json'
                    save(plan,[dict(dataset='notsofar',session=sid,recording=name,audio_path=rec['audio_paths'][0],
                                    channel=0,sample_rate=16000,duration=rec['duration'])])
                    subprocess.run(['.venv/bin/python','-m','baselines.mca_dcf_ds.initial_clustering','--input',str(plan),
                                    '--output',str(root/'sc')],check=True)
                    prior=root/'sc/000/prior.json'
                front=root/'front'
                subprocess.run(['.venv/bin/python','-m','baselines.mca_dcf_ds.kaldi_features','--dataset','notsofar',
                                '--session',sid,'--recording',name,'--prior',str(prior),'--output',str(front),
                                '--fbank-frame-shift-ms','10'],check=True)
                _,segments,_,_=native.infer(front,model,bank)
        a=case['start'];b=a+case['duration']
        assert [v for v in segments if v['end']>a and v['start']<b]==case['estimated_activities']
        if not target.exists():
            save(target,dict(segments=segments,session=sid,model=case['model'],inputs=case['source_hashes'],
                             native_recording=name,verified_crop=i))
        print(i,sid,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    main()
