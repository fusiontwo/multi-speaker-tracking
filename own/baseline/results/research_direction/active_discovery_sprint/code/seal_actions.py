"""Seal deployable verification choices and completed/late observations without opening annotations."""
import argparse
import pandas as pd
from common import OUT, digest, read, save
from active import BASES, VARIANTS


def seal(stage):
    rules=read(OUT/'frozen_gate.json');deadline=rules['deadline_seconds']
    path=OUT/(stage+'_verification_requests.csv.gz')
    req=pd.read_csv(path)
    rows=[]
    for (sid,base),run in req.groupby(['session','base']):
        for stride in [1,2,4]:
            for variant in VARIANTS[1:]:
                sel='fixed' if variant.startswith('fixed') else 'uncertain'
                method=variant[len(sel)+1:]
                chosen=run[(run.selection==sel)&(run.epoch%stride==0)]
                threshold=rules['thresholds'][base+'_'+method]
                for q in chosen.itertuples():
                    actual=q.spatial_s if method=='spatial' else q.joint_s
                    late=actual>deadline
                    rows.append(dict(session=sid,base=base,stride=stride,variant=variant,ix=q.ix,epoch=q.epoch,
                                     seconds=actual,late=late,veto=not late and getattr(q,method)<threshold))
    dest=OUT/(stage+'_blind_gate.csv.gz')
    pd.DataFrame(rows).to_csv(dest,index=False,compression={'method':'gzip','mtime':0})
    save(OUT/(stage+'_gate_receipt.json'),dict(requests=digest(path),decisions=digest(dest),gate=digest(OUT/'frozen_gate.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split');seal(p.parse_args().split)
