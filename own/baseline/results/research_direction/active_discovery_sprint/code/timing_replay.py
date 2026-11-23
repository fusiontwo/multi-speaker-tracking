"""Export service times, or restore them onto freshly acquired local two-view signals for exact replay."""
import argparse
import numpy as np
import pandas as pd
from common import HERE,OUT,digest,read,save

def run(stage,restore):
    root=OUT/'identity_reroute';original=HERE/'identity_reroute';receipt=read(original/(stage+'_observation_seal.json'))
    path=original/(stage+'_hardware_times.csv.gz')
    if restore:assert OUT.resolve()!=HERE and path.exists(),'Restore only in a separate output directory'
    groups={} if not restore else {k:v for k,v in pd.read_csv(path).groupby('session')}
    rows=[];done={}
    for sid,h in sorted(receipt.items()):
        p=root/'observations'/(sid+'.npz')
        with np.load(p) as f:a=dict(f)
        if restore:
            g=groups[sid].set_index('ix')
            a['wall']=np.array([float.fromhex(g.at[i,'seconds_hex']) for i in a['ix']])
            np.savez_compressed(p,**a)
        assert digest(p)==h,(sid,'Signal/timing digest differs from the released receipt')
        done[sid]=h
        rows.extend(dict(session=sid,ix=int(i),seconds_hex=float(t).hex()) for i,t in zip(a['ix'],a['wall']))
    if restore:save(root/(stage+'_observation_seal.json'),done)
    else:pd.DataFrame(rows).to_csv(path,index=False,compression={'method':'gzip','mtime':0})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['export','restore']);p.add_argument('--split',required=True)
    a=p.parse_args();run(a.split,a.job=='restore')
