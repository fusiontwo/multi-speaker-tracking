"""Compare all 60 real SC outputs with independent NIST md-eval."""
from pathlib import Path
import json
import re
import subprocess
from evaluation.io import read_jsonl, digest


def main():
    out=Path('results/logs/sc_initializer_scorer_parity');out.mkdir(exist_ok=True)
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    checks=[]
    for split,expected in [('dev',6),('test',54)]:
        root=Path(f'results/metrics/espnet_libricss_sc_{split}')
        metrics=read_jsonl(root/'evaluation/metrics.jsonl')
        predictions=read_jsonl(root/'predictions.jsonl')
        assert len(metrics)==len(predictions)==expected
        for i,(m,pred) in enumerate(zip(metrics,predictions)):
            key=f'{split}_{i:03d}';s=sessions[m['session']]
            assert m['session']==pred['session']
            for name,turns in [('ref',s['utterances']),('hyp',pred['segments'])]:
                (out/f'{key}.{name}.rttm').write_text(''.join(
                    f'SPEAKER recording 1 {u["start"]:.9f} {u["end"]-u["start"]:.9f} <NA> <NA> {u["speaker"]} <NA> <NA>\n' for u in turns))
            (out/f'{key}.uem').write_text(''.join(f'recording 1 {a:.9f} {b:.9f}\n' for a,b in s['uem']))
            argv=['perl','vendor/dscore/scorelib/md-eval-22.pl','-af','-r',str(out/f'{key}.ref.rttm'),
                  '-s',str(out/f'{key}.hyp.rttm'),'-u',str(out/f'{key}.uem'),'-c','0']
            result=subprocess.run(argv,text=True,capture_output=True,check=True)
            (out/f'{key}.log').write_text(result.stdout+'\n'+result.stderr)
            native={field:float(re.findall(pattern+r' =\s*([\d.]+)',result.stdout)[-1]) for field,pattern in
                [('reference_speaker_seconds','SCORED SPEAKER TIME'),('miss_seconds','MISSED SPEAKER TIME'),
                 ('false_alarm_seconds','FALARM SPEAKER TIME'),('confusion_seconds','SPEAKER ERROR TIME')]}
            errors={field:abs(m[field]-v) for field,v in native.items()}
            # md-eval prints speaker-time components rounded to 0.01 s.
            checks.append(dict(split=split,session=m['session'],argv=argv,absolute_errors_seconds=errors,
                               within_native_print_precision=max(errors.values())<=.005001))
    summary=dict(recordings=len(checks),checks=checks,tolerance_seconds=.005001,
                 scorer_sha256=digest('vendor/dscore/scorelib/md-eval-22.pl'),
                 all_within_native_print_precision=all(c['within_native_print_precision'] for c in checks))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    if not summary['all_within_native_print_precision']:raise AssertionError('Real-data scorer discrepancy; retained evidence')
    print(f'All {len(checks)} real recordings agree within native 0.01 s printing precision.')


if __name__=='__main__':main()
