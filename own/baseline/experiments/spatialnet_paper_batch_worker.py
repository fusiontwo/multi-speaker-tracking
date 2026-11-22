"""Compute disjoint frozen test batches with the same normal evaluator while CPU capacity is free."""
from pathlib import Path
import os
from tempfile import TemporaryDirectory

import torch

from baselines.spatialnet.system import load_trained
from evaluation.io import digest, read_jsonl
from experiments.spatialnet_paper_streams import M, OUT, STAGE, WEIGHTS, freeze_plan, read, run_group


def main():
    freeze_plan()
    lock=read(OUT/'dev_frozen.json')
    if lock['plan']!=digest(OUT/'plan.json') or lock['summary']!=digest(OUT/'dev/scores.json'):
        raise ValueError('Unverified development decisions')
    raw=read_jsonl(M/'libricss_original_asr_test/inputs.jsonl')
    if len(raw)!=4479:raise ValueError('Incomplete test')
    inputs=[{k:r[k] for k in ('utterance_id','frames','path','audio_sha256')} for r in raw]
    folder=OUT/'test/10000'
    folder.mkdir(parents=True,exist_ok=True)
    key=dict(plan=lock['plan'],split='test',weight=digest(WEIGHTS[10000]))
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    model=load_trained(WEIGHTS[10000],'cuda')[0].eval()
    # Leave a full quarter of the second checkpoint to the main worker, which
    # verifies the complete cohort. No hypotheses or errors steer scheduling.
    for i in range(30):
        if (OUT/'test/2100'/f'{32*STAGE:04}.json').exists():
            break
        start=i*STAGE
        dest=folder/f'{start:04}.json'
        if dest.exists():continue
        with TemporaryDirectory(dir=folder) as tmp:
            batch=Path(tmp)/dest.name
            run_group(inputs[start:start+STAGE],model,batch,key)
            try:
                os.link(batch,dest)
            except FileExistsError:
                if read(dest)['key']!=key:raise
        print('test',10000,start+STAGE,len(inputs),flush=True)


if __name__=='__main__':
    main()
