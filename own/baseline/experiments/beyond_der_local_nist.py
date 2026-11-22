"""Independently check local TA/EDA scores on every original evaluation recording."""
import json
from pathlib import Path
import tempfile
import pandas as pd
from evaluation.io import digest,read_jsonl
from evaluation.intervals import merge
from experiments.beyond_der_ami_analysis import nist_score

ROOT=Path('results/metrics/beyond_der_local')
PLAN=Path('configs/beyond_der_eda_evaluation.json')


def verify_recordings(profiles, target, plan=PLAN):
    manifest=Path('results/manifests/sessions.jsonl')
    if digest(manifest)!=json.loads(plan.read_text())['manifest_sha256']:
        raise ValueError('Original local evaluation manifest changed')
    refs={(s['dataset'],s['session']):s for s in read_jsonl(manifest) if s['split']=='test'}
    ledger=[];inputs={}
    with tempfile.TemporaryDirectory() as d:
        work=Path(d)
        for domain,expected in [('libricss',54),('notsofar',129)]:
            for profile in profiles:
                folder=ROOT/profile/domain
                receipt=json.loads((folder/'completion.json').read_text())
                inputs[str(folder/'completion.json')]=digest(folder/'completion.json')
                for k in ['predictions','metrics']:
                    if digest(folder/(k+'.jsonl'))!=receipt[k+'_sha256']:raise ValueError('Changed native inference or metric')
                predictions={r['session']:r for r in read_jsonl(folder/'predictions.jsonl')}
                metrics=read_jsonl(folder/'metrics.jsonl')
                if len(metrics)!=expected or len(predictions)!=expected:raise ValueError('Incomplete inference')
                for row in metrics:
                    session=row['session']; s=refs[domain,session]
                    times={}
                    for u in s['utterances']:times.setdefault(u['speaker'],[]).append([u['start'],u['end']])
                    ref=work/'ref.rttm';uem=work/'score.uem'
                    ref.write_text(''.join(f'SPEAKER input 1 {a:.9f} {b-a:.9f} <NA> <NA> spk_{i} <NA> <NA>\n'
                        for i,v in enumerate(times.values()) for a,b in merge(v) if b>a))
                    uem.write_text(''.join(f'input 1 {a:.9f} {b:.9f}\n' for a,b in s['uem']))
                    result=nist_score('input',predictions[session],ref,uem,work)
                    diff={k:abs(row[k]-v) for k,v in result.items()}
                    if max(diff.values())>.005001:raise ValueError(f'Independent NIST mismatch {domain} {session} {profile} {diff}')
                    ledger.append(dict(dataset=domain,session=session,profile=profile,maximum_s=max(diff.values()),**result))
    target.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(ledger);table=target/'recordings.csv';frame.to_csv(table,index=False)
    out=dict(conditions=len(frame),max_abs_difference_seconds=float(frame.maximum_s.max()),
         input_sha256=inputs,table_sha256=digest(table),manifest_sha256=digest(manifest),original_scorer_sha256=digest('vendor/dscore/scorelib/md-eval-22.pl'),
         code_sha256=digest(__file__),scope='NIST md-eval totals for every TA and EDA recording. Full published evaluation regions, no collar, overlap included. Common-speaker overlapping labels are first merged into active intervals.')
    (target/'summary.json').write_text(json.dumps(out,indent=2)+'\n');print(out['conditions'],out['max_abs_difference_seconds'])
    return out


def main():
    verify_recordings(['baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline'],ROOT/'nist_all_local')


if __name__=='__main__':
    main()
