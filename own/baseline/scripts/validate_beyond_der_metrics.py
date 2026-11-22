"""Validate actual completed local-model scores against original NIST/dscore."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from evaluation.intervals import by_speaker,duration,intersect
from evaluation.io import digest,read_jsonl

sys.path.insert(0,'vendor/dscore')
from scorelib.metrics import jer


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--profiles',nargs='+',default=['baseline','hybrid_alpha1','hybrid_alpha2'])
    args=parser.parse_args()
    sessions={(s['dataset'],s['session']):s for s in read_jsonl('results/manifests/sessions.jsonl')}
    root=Path('results/metrics/beyond_der_local')
    for profile in args.profiles:
        out=root/profile/'official_scorer_parity';out.mkdir(exist_ok=False)
        checks=[];sources={}
        for dataset,count in [('notsofar',129),('libricss',54)]:
            folder=root/profile/dataset
            done=json.loads((folder/'completion.json').read_text())
            assert done['sessions']==count
            for name in ['predictions','metrics']:
                p=folder/(name+'.jsonl');sources[str(p)]=digest(p)
                assert sources[str(p)]==done[name+'_sha256']
            predictions={p['session']:p for p in read_jsonl(folder/'predictions.jsonl')}
            metrics=read_jsonl(folder/'metrics.jsonl')
            assert len(predictions)==len(metrics)==count
            for i,metric in enumerate(metrics):
                session=sessions[dataset,metric['session']];pred=predictions[metric['session']]
                key=f'{dataset}_{i:03d}'
                for name,turns in [('ref',session['utterances']),('hyp',pred['segments'])]:
                    (out/f'{key}.{name}.rttm').write_text(''.join(
                        f'SPEAKER recording 1 {u["start"]:.9f} {u["end"]-u["start"]:.9f} <NA> <NA> {u["speaker"]} <NA> <NA>\n' for u in turns))
                (out/f'{key}.uem').write_text(''.join(f'recording 1 {a:.9f} {b:.9f}\n' for a,b in session['uem']))
                cmd=['perl','vendor/dscore/scorelib/md-eval-22.pl','-af','-r',str(out/f'{key}.ref.rttm'),
                    '-s',str(out/f'{key}.hyp.rttm'),'-u',str(out/f'{key}.uem'),'-c','0']
                run=subprocess.run(cmd,capture_output=True,text=True,check=True)
                (out/f'{key}.log').write_text(run.stdout+'\n'+run.stderr)
                errors={field:abs(metric[field]-float(re.findall(pattern+r' =\s*([\d.]+)',run.stdout)[-1]))
                    for field,pattern in [('reference_speaker_seconds','SCORED SPEAKER TIME'),
                        ('miss_seconds','MISSED SPEAKER TIME'),('false_alarm_seconds','FALARM SPEAKER TIME'),
                        ('confusion_seconds','SPEAKER ERROR TIME')]}
                assert max(errors.values())<=.005001,(key,errors)
                references={k:v for k,v in by_speaker(session['utterances'],session['uem']).items() if v}
                hypotheses={k:v for k,v in by_speaker(pred['segments'],session['uem']).items() if v}
                overlaps=np.array([[duration(intersect(r,h)) for h in hypotheses.values()] for r in references.values()]).reshape(len(references),len(hypotheses))
                _,official_jer=jer({'recording':np.array([duration(v) for v in references.values()])},
                    {'recording':np.array([duration(v) for v in hypotheses.values()])},{'recording':overlaps})
                jer_error=abs(metric['JER']-official_jer/100)
                assert jer_error<=1e-10,(key,jer_error)
                checks.append(dict(dataset=dataset,session=metric['session'],command=cmd,
                    absolute_error_seconds=errors,JER_absolute_error=jer_error))
        result=dict(status='all_actual_local_model_scores_match_original_NIST_and_dscore',profile=profile,
            sessions=len(checks),checks=checks,native_print_tolerance_seconds=.005001,JER_tolerance=1e-10,
            source_hashes=sources,validator_sha256=digest(__file__),
            scorer_hashes={p:digest(p) for p in ['vendor/dscore/scorelib/md-eval-22.pl','vendor/dscore/scorelib/metrics.py']},
            original_paper_reproduction=False)
        (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(profile=profile,sessions=len(checks),status=result['status'])),flush=True)


if __name__=='__main__':main()
