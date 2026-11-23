"""Choose rules on official dev only, with a room-separated calibration check."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
from common import CONFIG, OUT, SCRATCH, cohort, digest, save
from inventory import POLICIES, load_features, observations, run
from scoring import rates, refs, score_session

# Threshold grid covers negative and positive cosine values for the standardized modalities.
GRIDS=dict(acoustic=[-.05,.05,.15,.25,.35,.45,.55],spatial=[-.60,-.35,-.10,.15,.40,.65,.85],
           combined=[-.10,0,.10,.20,.30,.40,.50])
DEV_ROWS=[]
FROZEN_DETECT=0.


def choose_detector(fit):
    frames=[]
    for row in fit:
        f=load_features(row['session']);g=refs(row['session']);m=g['uem']
        frames.append(pd.DataFrame(dict(score=f['detect'][m],possible=f['available'][m],overlap=g['concurrent'][m],
                                       solo=(g['coverage'][m]>.1).sum(1)==1)))
    d=pd.concat(frames)
    cand=list(np.quantile(d.loc[d.possible,'score'],CONFIG['threshold_grid_quantiles']))+[1.]
    rows=[]
    for th in cand:
        hit=d.possible&(d.score>=th)
        rows.append(dict(threshold=float(th),false_rate=float(hit[d.solo].mean()),recall=float(hit[d.overlap].mean())))
    acceptable=[r for r in rows if r['false_rate']<=CONFIG['detector_dev_singleton_false_alarm_cap']]
    best=max(acceptable,key=lambda r:(r['recall'],-r['false_rate']))
    return best['threshold'],rows


def fit_one(arg):
    policy,theta=arg;total=Counter()
    for obs,ref in DEV_ROWS:
        total+=score_session(run(obs,policy,theta),ref)['metrics']
    r=rates(total)
    # Per-speaker coverage and first-commit precision have equal weight. A 30 s deadline penalizes defer-all.
    p,rec=r['first_id_accuracy'],r['recall30']
    utility=2*p*rec/(p+rec) if p+rec else 0.
    return dict(policy=policy,threshold=theta,utility=utility,**r)


def main(workers):
    global DEV_ROWS
    dev=cohort('dev');rooms=sorted({r['room'] for r in dev})
    fit=[r for r in dev if r['room'] in rooms[::2]];cal=[r for r in dev if r['room'] not in rooms[::2]]
    assert len(fit)+len(cal)==36
    detect,screen=choose_detector(fit)
    DEV_ROWS=[(observations(load_features(r['session']),detect),refs(r['session'])) for r in fit]
    tasks=[(p,t) for p,(mode,_,_,_) in POLICIES.items() for t in GRIDS[mode]]
    with ProcessPoolExecutor(workers) as ex:res=list(ex.map(fit_one,tasks))
    table=pd.DataFrame(res)
    table.to_csv(OUT/'dev_policy_grid.csv',index=False)
    selected={}
    for p in POLICIES:
        best=table[table.policy==p].sort_values(['utility','recall30','first_id_accuracy','threshold'],
                                                ascending=[False,False,False,True]).iloc[0]
        selected[p]=float(best.threshold)
    save(OUT/'frozen_rules.json',dict(detector=detect,detector_grid=screen,thresholds=selected,
             fit_sessions=[r['session'] for r in fit],calibration_sessions=[r['session'] for r in cal],
             dev_room_split=dict(fit=rooms[::2],calibration=rooms[1::2]),grid_sha256=digest(OUT/'dev_policy_grid.csv'),
             selection='Dev-only maximum harmonic mean of first-publication precision and 30-second speaker recall.'))
    print(detect,selected,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);main(p.parse_args().workers)
