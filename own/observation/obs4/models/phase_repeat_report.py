"""Aggregate diagnostic repeat counts, preserving repeated-stream dependence."""
import json
from pathlib import Path

import numpy as np

root=Path('results/raw')
eps='A1 A2 A3 A4 B1 B2 B3 B4'.split()
methods=['direction_raw','direction_estimated','direction_ORACLE','calibrated_raw','calibrated_estimated','calibrated_ORACLE']

def evaluate(a,m,mask):
    b=a[m][mask]
    w=(b==a['w'][mask,None]).any(1)
    d=(b==a['d'][mask,None]).any(1)
    return dict(n=len(w),weak=int(w.sum()),dom=int(d.sum()),pair=int((w&d).sum()),
                rate=float(w.mean()),both=float((w&d).mean()),dom_rate=float(d.mean()))
def main():
    streams=set()
    results={}
    for ep in eps:
        with np.load(root/f"phase_repeats_{ep}.npz") as a:
            stream=json.loads((root/f"phase_repeats_{ep}.json").read_text())["stream"]
            streams.add(stream)
            all_=np.ones(len(a['pos']),bool)
            meta=dict(total={k:evaluate(a,k,all_) for k in methods})
            for lo,hi in zip([0,3,6,12,18,24],[3,6,12,18,24,np.inf]):
                mask=(a['gap']>=lo)&(a['gap']<hi)
                meta[str(lo)]={k:evaluate(a,k,mask) for k in methods}
            results[ep]=meta
    assert len(streams)==1
    (root/'phase_repeats_summary.json').write_text(json.dumps(results,indent=2)+'\n')
    for ep,r in results.items():
        print('|',ep,'|',r['total'][methods[0]]['n'],'|',' | '.join('%.2f / %.2f'%(100*r['total'][k]['rate'],100*r['total'][k]['both']) for k in methods),'|')
    print('gap')
    for key in ['0','3','6','12','18','24']:
        arr=np.array([[r[key][k]['rate'] for k in methods] for r in results.values()])
        n=[r[key][methods[0]]['n'] for r in results.values()]
        print('|',key,'|',min(n),'-',max(n),'|',' | '.join(['%.2f–%.2f'%(100*x.min(),100*x.max()) for x in arr.T]),'|')
if __name__=='__main__':
    main()
