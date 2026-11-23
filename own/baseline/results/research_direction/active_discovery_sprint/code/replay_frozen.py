"""Isolated end-to-end replay of primary outcomes against immutable rules and measured verification receipts.

Set distinct DISCOVERY_SPRINT_OUT and DISCOVERY_SPRINT_CACHE. No source files in the sprint are overwritten;
the small comparison receipt may subsequently be copied back. Fresh wall times have separate semantics.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from common import BASE,HERE,OUT,SCRATCH,cohort,digest,read,save

def tool(name,*args):
    subprocess.run([sys.executable,str(HERE/'code'/(name+'.py')),*args],check=True,stdout=subprocess.DEVNULL)

def parallel(script,*args):
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(tool,script,*args,'--shards','4','--shard',str(i)) for i in range(4)]
        for job in jobs:job.result()

def run():
    assert OUT.resolve()!=HERE and not (OUT/'test_summary.csv').exists(),'Use a fresh isolated output directory'
    assert SCRATCH.resolve()!=Path('/dev/shm/active-discovery-sprint')
    OUT.mkdir(parents=True,exist_ok=True);SCRATCH.mkdir(parents=True,exist_ok=True)
    lock=read(HERE/'design_lock.json')
    for f in [*lock['resources'],'design_lock.json']:
        shutil.copy2(HERE/f,OUT/f)
    tool('cohort')
    parallel('features')
    comparison={}
    for stage in ['dev','test']:
        tool('run_policies','--split',stage)
        tool('shared_gallery','blind','--split',stage)
        for tag in ['verification_requests.csv.gz','separator_requests.csv.gz','separator_receipt.json']:
            shutil.copy2(HERE/(stage+'_'+tag),OUT/(stage+'_'+tag))
        tool('seal_actions',stage)
        tool('separator_gate','seal','--split',stage)
        tool('equal_cost','seal','--split',stage)
        parallel('reference','--split',stage)
        tool('evaluate','--split',stage)
        tool('commit_gate',stage)
        tool('separator_gate','score','--split',stage)
        tool('equal_cost','score','--split',stage)
        tool('shared_gallery','score','--split',stage)
        aud=[];scores=[];raw=[]
        for row in cohort(stage):
            sid=row['session']
            assert read(OUT/'feature_receipts'/(sid+'.json'))['cache_sha256']==read(HERE/'feature_receipts'/(sid+'.json'))['cache_sha256']
            assert read(OUT/'reference_receipts'/(sid+'.json'))['reference_sha256']==read(HERE/'reference_receipts'/(sid+'.json'))['reference_sha256']
            for k in ['blind','scored']:
                rel=Path(k)/stage/(sid+'.csv.gz')
                assert digest(OUT/rel)==digest(HERE/rel),str(rel)
            aud.append(sid)
        for suffix in ['shared_receipt.json','gate_receipt.json','separator_seal.json','equal_cost_seal.json',
                       'births.csv.gz','people.csv.gz','metrics_by_meeting.csv','summary.csv','discovery.csv','gate_metrics.csv.gz',
                       'equal_cost_metrics.csv.gz','separator_metrics.csv','shared_confusion.csv','shared_discrimination.csv']:
            f=stage+'_'+suffix
            assert digest(OUT/f)==digest(HERE/f),f
            scores.append(f)
        comparison[stage]=dict(raw_recordings=len(aud),identical_feature_and_reference_caches=len(aud),
                identical_blind_and_scored_sessions=len(aud),identical_tables={f:digest(OUT/f) for f in scores})
    save(OUT/'independent_replay.json',dict(comparison=comparison,base_rules=digest(HERE/'design_lock.json'),
          acoustic='All seven input-file hashes re-read. Four-channel front end and Kaldi embeddings recomputed. No prior sprint feature cache.',
          service='Measured verification observations and timing receipts held fixed. Extra decision sealing, evaluation and equal-cost scores recomputed.'))
if __name__=='__main__':run()
