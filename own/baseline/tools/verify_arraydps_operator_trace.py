"""Check the host profiler on the first full-waveform iteration before profiling a new separation trial."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import soundfile as sf
import torch

base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial import ROOT,build_sampler,run
from arraydps_spatial_benchmark import restored_roster,trial_seed
from arraydps_step_timing import host_operations


class FinishedIteration(Exception):
    pass


def sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def first(sampler,audio,seed,profile):
    ns=sampler.separate.__func__.__globals__
    captured=[]
    timing={}
    def one_step(iterations,*args,**kwargs):
        assert iterations==range(400)
        with host_operations(timing,0) if profile else nullcontext():
            yield 0
        raise FinishedIteration
    official=sampler.get_score
    def observe(*args,**kwargs):
        output=official(*args,**kwargs)
        captured.append((int(args[3]),sha(output)))
        return output
    with patch.dict(ns,tqdm=one_step),patch.object(sampler,'get_score',observe):
        try:
            run(sampler,audio,2,torch.device('cpu'),seed)
        except FinishedIteration:
            pass
        else:
            raise AssertionError('Expected to observe exactly the first sampler iteration')
    assert [idx for idx,_ in captured]==[0,1]
    return dict(scores=captured,rng_sha256=sha(torch.get_rng_state())),timing


def main():
    torch.set_num_threads(1)
    roster=restored_roster(2)
    path=ROOT/'data/arraydps/merl-2mix-test/0000/mix.flac'
    source=hashlib.sha256(path.read_bytes()).hexdigest()
    assert source==roster[0]['files']['mix']['sha256']
    seed=trial_seed(2,3,0,0,True)
    audio,sr=sf.read(path,dtype='float32',always_2d=True)
    assert sr==8000 and audio.shape==(roster[0]['files']['mix']['frames'],4)
    states=[]
    for enable in (False,True):
        sampler=build_sampler(2,3,400,torch.device('cpu'))
        state,profile=first(sampler,audio[:,:3],seed,enable)
        states.append(state)
        del sampler
    assert states[0]==states[1] and profile['0']['aten::item']['calls']>0
    result=dict(table=5,role='independent',index=0,trial=0,seed=seed,mixture_sha256=source,
                frames=len(audio),channels=[1,2,3],steps=400,observed_step=0,
                predictor_and_corrector_scores=states[1]['scores'],rng_sha256=states[1]['rng_sha256'],
                cpu_operator_counts={k:r['calls'] for k,r in profile['0'].items()},
                scope='Control on the complete original waveform through the first predictor and corrector. Compares score tensors and RNG state before and after enabling host profiling. No benchmark score.')
    path=base/'evidence/inputs/arraydps-profiler-cpu-control.json'
    if path.exists():
        assert json.loads(path.read_bytes())==json.loads(json.dumps(result))
    else:
        path.write_text(json.dumps(result,indent=2)+'\n')
    print('frames',len(audio),'predictor and corrector unchanged','operators',len(profile['0']),flush=True)


if __name__=='__main__':
    main()
