"""Rescore all retained new intervention waveforms from frozen source bytes in a second installation."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[2]/'spatex-level-followup/full-duration/attempt-001'


def read(p):
    return json.loads(p.read_bytes())


def sha(array):
    return hashlib.sha256(array.tobytes(order='C')).hexdigest()


def scores(output,refs):
    signal=output[0,0].astype(np.float64)
    eps=np.finfo(np.float64).eps
    values=[]
    for raw in refs[:,0]:
        target=raw.astype(np.float64)
        gain=(np.dot(signal,target)+eps)/(np.dot(target,target)+eps)
        delta=signal-gain*target
        values.append(10*np.log10((gain*gain*np.dot(target,target)+eps)/(np.dot(delta,delta)+eps)))
    return np.array(values)


def verify():
    roster=read(OLD/'roster.json')['rows']
    native=read(HERE/'results.json')
    checks={}
    n=0
    mx=0.
    for model,levels in [('85.pt',[0]),('hold3',[0]),('corrected',[0,-9,9])]:
        for level in levels:
            hits=[]
            for index,scene in enumerate(roster):
                key=f'{model}-{index:02d}-{level}'
                row=read(HERE/(key+'.json'))
                refs=np.load(OLD/f'scene-{index:02d}-images.npy',allow_pickle=False)
                assert [sha(t) for t in refs]==scene['full_image_sha256']
                powers=(refs[:,0].astype(np.float64)**2).mean(axis=1)
                refs[1]*=np.float32(np.sqrt(powers[0]/powers[1])*10**(level/20))
                mixture=((refs[0]+refs[1])+refs[2])[None]
                assert sha(mixture)==row['binding']['mix_sha'] and [sha(r) for r in refs]==row['binding']['reference_sha']
                correct=[]
                for j,item in enumerate(row['cues']):
                    out=np.load(HERE/(key+f'-{j}.npy'),allow_pickle=False)
                    assert sha(out)==item['sha'] and out.shape==mixture.shape
                    result=scores(out,refs)
                    mx=max(mx,float(np.max(np.abs(result-item['si_snr']))),float(np.max(np.abs(result-scores(mixture,refs)-item['si_snri']))))
                    correct.append(bool(result[j]>result[1-j]))
                    n+=1
                hits.append(correct)
            for label,ids in [('all',list(range(16))),('primary',[i for i in range(16) if i not in (0,5,10,15)])]:
                values=np.asarray([hits[i] for i in ids])
                actual=dict(scenes=len(ids),hits=values.sum(axis=0).tolist(),joint=int(values.all(axis=1).sum()))
                k=f'{model}/{label}/{level}'
                assert actual==native[k]
                checks[k]=actual
    assert n==160 and mx<1e-8
    result=dict(fresh_forwards=n,max_abs_si_snr_or_si_snri_error_db=mx,checks=checks,
                source_roster_sha256=hashlib.sha256((OLD/'roster.json').read_bytes()).hexdigest(),
                native_result_sha256=hashlib.sha256((HERE/'results.json').read_bytes()).hexdigest())
    tmp=HERE/'independent.pending'
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(HERE/'independent.json')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--follow',action='store_true')
    if p.parse_args().follow:
        while not (HERE/'results.json').is_file() or 'corrected/all/0' not in read(HERE/'results.json'):
            time.sleep(15)
    verify()
