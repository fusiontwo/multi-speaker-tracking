"""Verify the admission decision and compare both whole FP32 outputs and earlier AMP scores."""
import argparse
import csv
from fractions import Fraction
import io
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fp32_b import SRC,OUT,TARGETS,score,put,read
def bound():
    prior=read(HERE.parents[2]/'evidence/inputs/spatex-paperfaithful-tolerance-20261202.json')
    def walk(v):
        if isinstance(v,dict):
            if v.get('condition_id')=='spatex-67e21df4a4aa6a37' and v.get('metric')=='delta_ITD_gccphat_mean':yield v
            for x in v.values():yield from walk(x)
        elif isinstance(v,list):
            for x in v:yield from walk(x)
    r,=walk(prior)
    return float(r['paper']),float(r['pf_tolerance'])
def decode():
    import summarize
    return {k:summarize.raw_rows(k,False) for k in TARGETS}
def admit():
    target,tol=bound()
    a=read(SRC/'summary.json')['pooled_9_10_unmatched']
    assert a['scenes']==1000 and (SRC/'SHA256SUMS').is_file()
    native=decode()
    for k in TARGETS:
        first=read(OUT/k/'000000.json')
        assert first['api_identical'] and first['ref']==native[k]['000000']['ref']['lag']
    decision=bool(abs(a['independent_us']-target)<=tol)
    put(HERE/'fp32-B-admission.json',dict(admitted=decision,paper=target,existing_posthoc_tolerance=tol,a_us=a['independent_us'],
                                         source_sha256=score.file_hash(SRC/'summary.json')))
    return decision
def verify():
    import numpy as np
    sc=decode()
    target,tol=bound()
    with (SRC/'scenes.csv').open() as f:
        amp={(r['subset'],r['scene']):float(r['local_B_us']) for r in csv.DictReader(f)}
    rows=[];subs={}
    for subset in TARGETS:
        n=score.MICS[subset]; pair=np.triu_indices(n,1)
        for i in range(500):
            uid=f'{i:06}';a=sc[subset][uid];b=read(OUT/subset/(uid+'.json'))
            wave=np.load(OUT/subset/(uid+'.npy'),allow_pickle=False)
            assert wave.shape==(16000,n) and score.digest(wave.tobytes())==b['wave_sha256']
            assert b['hashes'][:3]==a['inputs'] and b['ref']==a['ref']['native_lag']==a['ref']['lag']
            pred,_,_=score.independently_score(wave.T,pair)
            assert pred.tolist()==b['pred']
            steps=int(np.abs(pred-b['ref']).sum())
            assert steps==b['steps']
            va=Fraction(125*sum(abs(x-y) for x,y in zip(a['pred']['lag'],b['ref'],strict=True)),len(pair[0]))
            vb=Fraction(125*steps,len(pair[0]))
            rows.append(dict(subset=subset,scene=uid,cpu_A_us=float(va),cpu_B_us=float(vb),AMP_B_us=amp[subset,uid],
                          cpu_wave_hash_equal=b['wave_sha256']==a['output_sha256'],cpu_lags_equal=b['pred']==a['pred']['lag'],
                          same_cpu_score=va==vb,weight=1/1000,fp32_wave_sha256=b['wave_sha256']))
        group=[r for r in rows if r['subset']==subset]
        subs[subset]=sum(r['cpu_B_us'] for r in group)/500
    assert len(rows)==1000
    a,b=(sum(r[c] for r in rows)/1000 for c in ('cpu_A_us','cpu_B_us'))
    stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    pending=HERE/'fp32-B-scenes.pending';pending.write_text(stream.getvalue());pending.replace(HERE/'fp32-B-scenes.csv')
    result=dict(n=1000,subsets=subs,cpu_A_us=a,cpu_B_us=b,paper_us=target,
        cpu_wave_hash_equal=sum(r['cpu_wave_hash_equal'] for r in rows),cpu_lag_vector_equal=sum(r['cpu_lags_equal'] for r in rows),
        cpu_scene_score_equal=sum(r['same_cpu_score'] for r in rows),historical_posthoc_tolerance=tol,
        both_inside_historical_band=max(abs(a-target),abs(b-target))<=tol,strict_promotion=False,
        per_scene_sha256=score.file_hash(HERE/'fp32-B-scenes.csv'))
    put(HERE/'fp32-B-result.json',result)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['admit','verify']);arg=parser.parse_args()
    if arg.action=='admit':sys.exit(0 if admit() else 3)
    verify()
