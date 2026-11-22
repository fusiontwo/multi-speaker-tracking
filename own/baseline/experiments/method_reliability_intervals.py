"""Paired uncertainty for the diagnostics, preserving the sampling unit."""
from pathlib import Path
import json
import numpy as np
from evaluation.io import read_jsonl
from scripts.serial_experiments import save

ROOT=Path('results/metrics/method_reliability')
RNG=20261123
N=5000


def paired_ratio(rows):
    a=np.asarray(rows,dtype=float)
    rng=np.random.default_rng(RNG)
    draw=a[rng.integers(len(a),size=(N,len(a)))].sum(1)
    gain=(draw[:,0]-draw[:,1])/draw[:,2]
    return dict(units=len(a),delta=(a[:,0]-a[:,1]).sum()/a[:,2].sum(),
                percentile_95=np.quantile(gain,[.025,.975]).tolist())


def main():
    beyond={}
    for split in ['notsofar_test','locata_eval']:
        arms=[json.loads((ROOT/'beyond'/('eval_'+name)/(split+'.json')).read_text()) for name in ('physical','serial')]
        assert [s['session'] for s in arms[0]]==[s['session'] for s in arms[1]]
        pieces=[]
        for p,s in zip(*arms,strict=True):
            denom=p['reference_speaker_seconds'];assert abs(denom-s['reference_speaker_seconds'])<1e-8
            pieces.append([sum(x[k] for k in ('miss_seconds','false_alarm_seconds','confusion_seconds')) for x in [p,s]]+[denom])
        beyond[split]=paired_ratio(pieces)
    records=read_jsonl(ROOT/'phasecoder/real_frames.jsonl')
    phase={}
    for lvl0,dec0,lvl1,dec1 in [('common','signed','common','colab'),('common','signed','raw','signed')]:
        def subset(lvl,dec):
            return {(r['session'],r['frame']):r for r in records if r['n']==1 and r['gain']==lvl and r['decoder']==dec}
        a,b=subset(lvl0,dec0),subset(lvl1,dec1)
        assert a.keys()==b.keys()
        rows=[]
        for session in sorted({k[0] for k in a}):
            ks=[k for k in a if k[0]==session]
            def hits(rec):return sum(rec[k]['err'] is not None and rec[k]['err']<=10 for k in ks)
            rows.append([hits(a),hits(b),len(ks)])
        phase['-'.join([lvl0,dec0,lvl1,dec1])]=paired_ratio(rows)
    arows=read_jsonl(ROOT/'arraydps/meeting_errors.jsonl')
    array={}
    for ds in ('libricss','notsofar'):
        groups={}
        for a in arows:
            if a['dataset']!=ds:continue
            metadata=json.loads((Path('results/metrics/four_model_validation/arraydps')/f"case_{a['case']:02}"/'score.json').read_text())
            gs=groups.setdefault(metadata['group'],np.zeros(3))
            s=a['score'];gs+=[s['oracle']['errors'],s['raw']['errors'],s['raw']['length']]
        array[ds]=paired_ratio(list(groups.values()))
    save(ROOT/'paired_intervals.json',dict(seed=RNG,replicates=N,unit='recording for Beyond and Phase; parent meeting/session for ArrayDPS',
         beyond_der_simultaneous_minus_serial=beyond,phase_single_Acc10=phase,array_cpwer_separated_minus_raw=array,
         scope='Percentile paired cluster bootstrap on measured cohorts; no uncertainty from new training seeds, data selection or decoder discovery.'))
if __name__=='__main__':main()
