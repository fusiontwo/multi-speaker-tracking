"""Independently quantify the score tests on existing Community outputs, without invoking acceptance."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from pyannote.core import Annotation
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

HERE = Path(__file__).resolve().parent
ART = (HERE.parents[1]/'.artifacts').resolve()


def score(mode, independent):
    name = 'community-benchmark-' + ('independent-' if independent else '') + mode
    run = ART/'outputs'/name
    assert Path(sys.executable).parent.parent.samefile(Path(json.loads((run/'command.json').read_bytes())[0]).parent.parent)
    ref_dir = run/'protocol/truth'
    hyp_dir, = run.glob('*.Benchmark.test/rttm')
    csv_path, = run.glob('*.Benchmark.test.csv')
    uem = load_uem(str(run/'protocol/test.uem'))
    with csv_path.open() as f:
        raw=list(csv.reader(f))
    assert raw[-1][0]=='TOTAL'
    csv_rows={r[0]:r for r in raw[3:-1]}
    assert set(uem)==set(csv_rows)=={p.stem for p in ref_dir.glob('*.rttm')}=={p.stem for p in hyp_dir.glob('*.rttm')}
    target={'msdwild':22.8,'ramc':20.8}[mode]
    metrics={k:DiarizationErrorRate(collar=0.,skip_overlap=False) for k in (
        ('used','participant_control') if mode=='ramc' else ('used',))}
    segments=0
    max_ref_diff=0.
    for uid in sorted(uem):
        hyp=load_rttm(str(hyp_dir/(uid+'.rttm'))).get(uid,Annotation(uri=uid))
        segments+=len(hyp)
        for route,m in metrics.items():
            root=ref_dir if route=='used' else ART/'data/ramc-speaker-reference'
            ref=load_rttm(str(root/(uid+'.rttm')))[uid]
            comp=m(ref,hyp,uem=uem[uid],detailed=True)
            if route=='used':
                max_ref_diff=max(max_ref_diff,abs(comp['total']-float(csv_rows[uid][2])))
    observed=json.loads((run/'score.json').read_bytes())
    stored=observed['DER_percent']
    assert hashlib.sha256(csv_path.read_bytes()).hexdigest()==observed['csv_sha256']
    assert float(raw[-1][1])==stored and max_ref_diff < 1e-8
    der=100*abs(metrics['used'])
    bound=100*2*segments*.001/metrics['used'].accumulated_['total']
    return dict(run=name, metric='DER_percent', collar_s=0, skip_overlap=False, recordings=len(uem),
                csv_sha256=observed['csv_sha256'],stored=stored,rescored=der,target=target,
                hypothesis_segments=segments,reference_s=metrics['used'].accumulated_['total'],
                max_abs_reference_seconds_difference_vs_CSV=max_ref_diff,rounding_bound_pp=bound,
                abs_rescore_minus_stored_pp=abs(der-stored),rounding_within_bound=abs(der-stored)<=bound,
                target_tolerance_pp=.10,stored_within_tolerance=abs(stored-target)<=.10,
                rescored_within_tolerance=abs(der-target)<=.10,
                participant_control_rescored=(100*abs(metrics['participant_control']) if mode=='ramc' else None))


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('A','B')
    rows=[score(mode,sys.argv[1]=='B') for mode in ('msdwild','ramc')]
    (HERE/('scores-'+sys.argv[1]+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
