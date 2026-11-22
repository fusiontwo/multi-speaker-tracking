"""Complete the two existing Plaza development cases with one synchronized Rockfall capture each."""
from pathlib import Path
import json
import numpy as np
from experiments import notsofar_precursor as base
from evaluation.io import digest,read_jsonl
from scripts.serial_experiments import save

OUT=Path('results/metrics/design_validation/dev_pairs')


def main():
    OUT.mkdir(exist_ok=True)
    sessions={s['session']:s for s in read_jsonl(base.MANIFEST) if s['dataset']=='notsofar' and s['split']=='dev'}
    ids=sorted({k.split('/')[0] for k in base.read(base.OUT/'dev/completion.json')['receipts']})
    base.torch.manual_seed(2026); np.random.seed(2026);base.torch.set_num_threads(2)
    model,prov=base.load_predecessor_nsd(base.PARENT);model.eval()
    with base.kaldiio.ReadHelper('ark:'+base.BANK) as reader: rows=list(reader)
    keys=[k for k,v in rows];bank=np.stack([v for k,v in rows]).reshape(len(rows),100)
    plan=dict(dev_sessions=ids,device='mc_rockfall_2',seed=2026,parent_sha=digest(base.PARENT),implementation=digest(base.__file__),selection='Existing Plaza development Whisper/SC cases, identical Rockfall device type in both development rooms. No Test outcome used.')
    prot=OUT/'protocol.json'
    if prot.exists() and base.read(prot)!=plan:raise ValueError('Protocol changed')
    save(prot,plan)
    for sid in ids:
        s=sessions[sid];name=plan['device'];rec=next(r for r in s['recordings'] if r['recording']==name)
        base.process(digest(rec['audio_paths'][0]),s,name,OUT/sid/name,model,bank,keys)
    save(OUT/'completion.json',{s:digest(OUT/s/plan['device']/'complete.json') for s in ids})


if __name__=='__main__':main()
