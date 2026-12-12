"""Seal an independent natural fixed-four roster before the stage training."""
from pathlib import Path
import importlib.util
import sys
import os
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'continuation'))
import run as study


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    c=study.c
    base=study.training_route.prepare()
    file=base/study.training_route.DATA
    spec=importlib.util.spec_from_file_location('fresh_fixed_four',file)
    repair=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repair)
    cfg=c.read(c.CFG)
    seed=202612040156
    ds=study.dataset(repair,cfg,'val_data',seed,0)
    train=study.dataset(repair,cfg,'train_data',cfg['random_seed'],0)
    assert set(ds.speaker_ids).isdisjoint(train.speaker_ids)
    prior=c.read(study.OUT/'fresh-inputs.json')['rows']+c.read(study.OUT/'historical-inputs.json')['rows']
    prior+=c.read(c.BASE/'preflight.json')['groups']['heldout']['rows']
    known={r['mix'] for r in prior}
    old=c.read(c.PARENT/'preflight.json')['sets']
    known.update(r['mix'] for d in old.values() for r in d['rows'])
    folder=study.OUT.parent/'functional'/'fresh-input'
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    bind=dict(seed=seed,renderer=c.sha(file),prereg=c.sha(HERE/'fresh-registration.md'),cfg=c.sha(c.CFG),code=c.sha(Path(__file__)))
    for i in range(16):
        dest=folder/f'{i:02}.pt'
        meta=dest.with_suffix('.json')
        if meta.exists():
            row=c.read(meta)
            assert row['binding']==bind and c.sha(dest)==row['sha256']
        else:
            scene=c.render(ds,i)
            report=c.record(scene)
            assert len(set(report['cue_hashes']))==3 and len(report['source_hashes'])==3
            c.save_pt(dest,scene)
            row=dict(index=i,binding=bind,**report,sha256=c.sha(dest),path=str(dest))
            c.dump(meta,row)
        assert row['mix'] not in known
        known.add(row['mix'])
        rows.append(row)
    c.dump(HERE/'fresh-inputs.json',dict(binding=bind,rows=rows,train_val_speaker_overlap=0,thresholds=dict(joint=12,quiet=12,n=16)))
if __name__=='__main__':main()
