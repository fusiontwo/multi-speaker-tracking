"""Freeze and run causal policies using only the redacted audio cohort and block-end features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import pandas as pd
from common import HERE, OUT, cohort, digest, read, save
from inventory import POLICIES, observations, load_features, run

CONTROLS={'immediate_at_defer':('immediate','defer_combined'),'acc_at_defer':('acc_combined','defer_combined'),
          'immediate_at_acc':('immediate','acc_combined'),
          'immediate_acoustic_at_acc':('immediate_acoustic','acc_acoustic')}


def per_session(row):
    rules=read(OUT/'frozen_rules.json')
    f=load_features(row['session']);obs=observations(f,rules['detector'])
    parts=[];cost={}
    for name in [*POLICIES,*CONTROLS]:
        policy,key=CONTROLS.get(name,(name,name))
        start=perf_counter();events=run(obs,policy,rules['thresholds'][key]);cost[name]=perf_counter()-start
        df=pd.DataFrame(events)
        df.insert(0,'policy',name)
        parts.append(df)
    d=pd.concat(parts,ignore_index=True);sid=row['session']
    p=OUT/'blind'/row['split']/(sid+'.csv.gz');p.parent.mkdir(parents=True,exist_ok=True)
    d.to_csv(p,index=False,compression={'method':'gzip','mtime':0})
    return dict(session=sid,rows=len(d),elapsed=cost,sha256=digest(p))


def main(stage,workers):
    if stage=='test':
        from design import verify
        verify()
    with ProcessPoolExecutor(workers) as pool: res=list(pool.map(per_session,cohort(stage)))
    save(OUT/(stage+'_blind_receipt.json'),dict(rules=digest(OUT/'frozen_rules.json'),sessions=res))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();main(a.split,a.workers)
