"""Paired contrasts with declared correlation units and pilot precision planning."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm
from .common import dump
from .metrics import paired_cluster_ci


def jsonlines(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def run(args):
    root=Path(args.run);contrasts=[];planning=[]
    def add(experiment,condition,metric,rows,unit):
        valid=[r for r in rows if r.get('delta') is not None]
        stat=paired_cluster_ci(valid,'delta','cluster')
        contrasts.append(dict(experiment=experiment,condition=condition,metric=metric,
            **stat,cluster_definition=unit,paired_observations=len(valid),unscored_observations=len(rows)-len(valid)))
        groups=defaultdict(list)
        for r in valid:groups[str(r['cluster'])].append(r['delta'])
        values=np.array([np.mean(v) for v in groups.values()])
        if len(values)>1:
            sd=float(np.std(values,ddof=1));z=norm.ppf(.975)+norm.ppf(.8)
            planning.append(dict(experiment=experiment,condition=condition,metric=metric,n_clusters=len(values),
                paired_cluster_sd=sd,approximate_80pct_power_minimum_detectable_difference=z*sd/np.sqrt(len(values)),
                planning_effect_size=.05 if metric in ['DER','cpWER','target_WER','false_extraction_rate','identity_error'] else 1.,
                required_independent_clusters_normal_approximation=max(2,int(np.ceil((z*sd/(.05 if metric in ['DER','cpWER','target_WER','false_extraction_rate','identity_error'] else 1.))**2))),
                interpretation='Pilot planning only, two-sided alpha=.05 and 80% nominal power; does not establish achieved power, independence, or significance'))
    for split in ['dev','test']:
        baseline={json.loads(p.read_text())['session']:json.loads(p.read_text()) for p in (root/f'notsofar_{split}').glob('*/result.json')}
        for model in ['community','sortformer']:
            comparisons=defaultdict(list)
            for p in (root/f'{model}_{split}').glob('*/result.json'):
                r=json.loads(p.read_text());b=baseline[r['session']]
                for count in ['unknown','known'] if model=='community' else ['unknown']:
                    m=r['metrics'][count] if model=='community' else r['metrics'];bm=b['metrics'][count]
                    strata=['all']+(['capacity_le4' if m['n_reference_speakers']<=4 else 'capacity_gt4'] if model=='sortformer' else [])
                    for stratum in strata:
                        for metric,a,z in [('DER',m['der'],bm['der']),('cpWER',m['cpwer']['error_rate'],bm['cpwer']['error_rate'])]:
                            comparisons[(count,stratum,metric)].append(dict(cluster=b['cluster'],delta=a-z if a is not None and z is not None else None))
            for (count,stratum,metric),rows in comparisons.items():
                add('A2 '+split,f'{model}-{count} minus ECAPA-{count}/{stratum}',metric,rows,'meeting; devices averaged within meeting before bootstrap')
    tse=jsonlines(root/'target_extraction/trials.jsonl')
    for present in [True,False]:
        for metric in (['SI_SDRi','target_WER'] if present else ['false_extraction_rate']):
            rows=[]
            for r in tse:
                if r['target_present']!=present:continue
                a=r['metrics']['speakerbeam'];b=r['metrics']['blind_css_enrollment_selection']
                if metric=='SI_SDRi':x,y=a['si_sdri'],b['si_sdri']
                elif metric=='target_WER':x,y=a['target_wer']['wer'],b['target_wer']['wer']
                else:x,y=float(a['target_absent_false_extraction']),float(b['target_absent_false_extraction'])
                rows.append(dict(cluster=r['repeat'],delta=x-y if x is not None and y is not None else None))
            add('A3','SpeakerBeam minus enrollment-selected blind CSS',metric,rows,'seeded speaker pairing; five pairings, not hundreds of independent SIR/enrollment trials')
    spatial=jsonlines(root/'measured_rir_spatial/trials.jsonl')
    raw={(r['repeat'],r['K'],r['SIR'],r['imposed_overlap']):r for r in spatial if r['method']=='S0_reference_mic'}
    groups=defaultdict(list)
    for r in spatial:
        if r['method']=='S0_reference_mic':continue
        baseline=raw[(r['repeat'],r['K'],r['SIR'],r['imposed_overlap'])]
        name=r['method']+'/'+r['variant']
        groups[(name,'SI_SDRi')].append(dict(cluster=r['repeat'],delta=r['si_sdri']))
        x,y=r['target_wer']['wer'],baseline['target_wer']['wer']
        groups[(name,'target_WER')].append(dict(cluster=r['repeat'],delta=x-y if x is not None and y is not None else None))
    for (condition,metric),rows in groups.items():add('B2',condition+' minus reference mic',metric,rows,'seeded clean-speaker/response pairing; conditional SI-SDR summary excludes undefined silent outputs, counts retained')
    for name in ['clean_identity','wolf_identity']:
        records=jsonlines(root/name/'trials.jsonl')
        key=lambda r:(r['repeat'],r['K'],r['duration'],r['SIR'],r['imposed_overlap'])
        baseline={key(r):r for r in records if r['N']==2};rows=[]
        for r in records:
            if r['N']!=10 or key(r) not in baseline:continue
            b=baseline[key(r)]
            rows.append(dict(cluster=r['target'] if name=='clean_identity' else r['session'],delta=float(r['target_rank']!=1)-float(b['target_rank']!=1)))
        add('A1 '+name,'N10 minus N2 on identical queries, K<=2','identity_error',rows,
            'target identity; competing identities may recur across clusters' if name=='clean_identity' else 'WOLF session; cross-session person identities remain unverified')
    out=root/'paired_statistics'
    dump(out/'contrasts.json',contrasts)
    dump(out/'pilot_precision.json',planning)
    dump(out/'completion.json',dict(status='completed',contrasts=len(contrasts),
        policy='Paired cluster bootstrap with 2000 fixed-seed replicates; preserve undefined-output counts; exploratory planning is not post-hoc achieved power',
        limitations='Five synthetic pairings are a small pilot. Overlapping source identities and shared rooms limit independent-generalization claims. No additional repetitions chosen to chase significance.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);run(p.parse_args())
