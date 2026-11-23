"""Inspect all four real count distributions and directly replay each checkpoint on full meetings."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train import select_recording
from evaluation.io import digest, read_jsonl, load_audio


def verify():
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']=='test'}
    result={}
    seed=json.loads(Path('configs/beyond_der_local_evaluation.json').read_text())['seed']
    for profile in ('baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline'):
        weight=Path(f'checkpoints/beyond_der_local_{profile}/averaged.pt')
        model,frontend,_=load_checkpoint(weight,'cuda')
        folder=Path('results/metrics/beyond_der_local')/profile/'notsofar'
        hist=Counter(); replay=[];seen=set()
        with (folder/'predictions.jsonl').open() as f:
            for line in f:
                row=json.loads(line); sid=row['session'];seen.add(sid)
                p=row['existence_probabilities']
                k=next((i for i,v in enumerate(p) if v<=.5),len(p))
                assert k==row['estimated_count']
                hist[k]+=1
                if sid not in sorted(sessions)[::32]:
                    continue
                assert row['checkpoint_sha256']==digest(weight)
                rec=select_recording(sessions[sid])
                wave,rate=load_audio(rec)
                x=features(wave,rate,frontend)
                identity=f'{seed}|notsofar|{sid}'.encode()
                rng=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(identity).digest()[:8],'little'))
                with torch.inference_mode():
                    actual=model(x.cuda()[None],generator=rng)['existence_logits'][0].sigmoid().cpu().numpy()
                stop=next((i for i,v in enumerate(actual) if v<=.5),len(actual))
                err=float(np.max(np.abs(actual-p)))
                assert stop==k and err<1e-4, (profile,sid,stop,k,err)
                replay.append(dict(session=sid,count=k,probability_max_abs=err))
        assert seen==sessions.keys() and len(replay)==5
        result[profile]=dict(weight=digest(weight),count_histogram=hist,raw_full_meeting_replay=replay)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    args.output.write_text(json.dumps(verify(),indent=2)+'\n')
