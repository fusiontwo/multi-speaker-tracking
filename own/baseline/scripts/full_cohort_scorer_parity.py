"""Independent NIST validation of all full-cohort and count-oracle outputs."""
from pathlib import Path
import argparse,json,re,subprocess
from evaluation.io import read_jsonl,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args()
    root=Path(a.root);out=root/'nist_parity';out.mkdir(exist_ok=False)
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    checks=[]
    for split,expected in [('dev',6),('test',54)]:
        metrics=read_jsonl(root/split/'evaluation/metrics.jsonl')
        preds=read_jsonl(root/split/'predictions.jsonl');assert len(metrics)==len(preds)==expected
        for index,(m,pred) in enumerate(zip(metrics,preds)):
            assert m['session']==pred['session'];s=sessions[m['session']];key=f'{split}_{index:03d}'
            for name,turns in [('ref',s['utterances']),('hyp',pred['segments'])]:
                (out/f'{key}.{name}.rttm').write_text(''.join(f'SPEAKER recording 1 {u["start"]:.9f} {u["end"]-u["start"]:.9f} <NA> <NA> {u["speaker"]} <NA> <NA>\n' for u in turns))
            (out/f'{key}.uem').write_text(''.join(f'recording 1 {x:.9f} {y:.9f}\n' for x,y in s['uem']))
            cmd=['perl','vendor/dscore/scorelib/md-eval-22.pl','-af','-r',str(out/f'{key}.ref.rttm'),
                 '-s',str(out/f'{key}.hyp.rttm'),'-u',str(out/f'{key}.uem'),'-c','0']
            r=subprocess.run(cmd,capture_output=True,text=True,check=True)
            (out/f'{key}.log').write_text(r.stdout+'\n'+r.stderr)
            native={field:float(re.findall(pattern+r' =\s*([\d.]+)',r.stdout)[-1]) for field,pattern in
                [('reference_speaker_seconds','SCORED SPEAKER TIME'),('miss_seconds','MISSED SPEAKER TIME'),
                 ('false_alarm_seconds','FALARM SPEAKER TIME'),('confusion_seconds','SPEAKER ERROR TIME')]}
            errors={field:abs(m[field]-v) for field,v in native.items()}
            assert max(errors.values())<=.005001,(split,index,errors)
            checks.append(dict(split=split,session=m['session'],command=cmd,absolute_errors_seconds=errors))
    result=dict(recordings=len(checks),tolerance_seconds=.005001,all_within_native_print_precision=True,
        checks=checks,scorer_sha256=digest('vendor/dscore/scorelib/md-eval-22.pl'))
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(f'All {len(checks)} recordings agree with NIST.')


if __name__=='__main__':main()
