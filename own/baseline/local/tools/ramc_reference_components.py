"""Measure the effect of the released placeholder label on two systems under the same UEM and DER."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

base = Path(__file__).resolve().parents[1]
out = (base/'.artifacts/outputs').resolve()
inputs = base/'evidence/inputs'
keys = ('total','correct','missed detection','false alarm','confusion')
errors = ('missed detection','false alarm','confusion')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def totals(rows):
    rows=list(rows)
    return {k:sum(r[k] for r in rows) for k in keys}


def effect(before,after):
    old, new = (sum(r[k] for k in errors) for r in (before,after))
    a,b = before['total'],after['total']
    result = dict(before_DER_percent=100*old/a,after_DER_percent=100*new/b,
                  delta_pp=100*(new/b-old/a),before_seconds=before,after_seconds=after,
                  component_delta_seconds={k:after[k]-before[k] for k in keys},
                  component_contribution_pp={k:100*(after[k]-before[k])/b for k in errors},
                  denominator_contribution_pp=100*old*(a-b)/(a*b))
    reconstructed = sum(result['component_contribution_pp'].values())+result['denominator_contribution_pp']
    assert math.isclose(reconstructed,result['delta_pp'],abs_tol=1e-10)
    return result


def run(pilot):
    first = out/'community-benchmark-ramc'
    community = out/'community-benchmark-independent-ramc'
    diarizen = out/'diarizen-independent-ramc'
    p1,p2 = (read(d/'protocol.json') for d in (first,community))
    for field in ('benchmark_sha256','uem_sha256','source_commit','records','num_speakers','optimize'):
        assert p1[field]==p2[field]
    assert p2['record_native_details'] and p2['records']==43
    uem=community/'protocol/test.uem'
    assert sha(uem)==p2['uem_sha256']
    regions=load_uem(uem)
    sources={x['uri']:x for x in read(first/'recordings.json')}
    dzen={x['uri']:x for x in read(diarizen/'recordings.json')}
    assert set(sources)==set(dzen)==set(regions)
    ids=sorted(sources)
    if pilot:
        ids=ids[:1]
        second={}
    else:
        second={x['uri']:x for x in read(community/'recordings.json')}
        assert second.keys()==sources.keys()
    rows=[]
    for uid in ids:
        ref=community/'protocol/truth'/(uid+'.rttm')
        details=community/'native-details'/(uid+'.json')
        pred=diarizen/(uid+'.rttm')
        wav,=(community/'protocol/audio').glob(uid+'.*')
        waveform=sha(wav)
        assert waveform==sources[uid]['input_sha256']==dzen[uid]['input_sha256']
        assert sha(ref)==sources[uid]['reference_sha256'] and sha(pred)==dzen[uid]['output_sha256']
        if second:
            assert (waveform,sha(ref),sha(details))==tuple(second[uid][k] for k in
                ('input_sha256','reference_sha256','unrounded_annotation_and_score_sha256'))
        observed=read(details)
        reference=load_rttm(ref)[uid]
        assert len(reference.labels())==3 and 'G00000000' in reference.labels()
        participants=reference.subset([s for s in reference.labels() if s!='G00000000'])
        unrounded=Annotation(uri=uid)
        for start,end,track,label in observed['segments']:
            unrounded[Segment(start,end),track]=label
        systems={}
        for name,hyp in (('community',unrounded),('diarizen',load_rttm(pred)[uid])):
            result={ref_name:DiarizationErrorRate()(truth,hyp,uem=regions[uid],detailed=True)
                    for ref_name,truth in (('publisher',reference),('participants',participants))}
            if name=='community':
                assert result['publisher']==observed['components']
            systems[name]=result
        rows.append(dict(uri=uid,waveform_sha256=waveform,reference_sha256=sha(ref),native_trace_sha256=sha(details),
                         diarizen_rttm_sha256=sha(pred),systems=systems))
    models={}
    for name in ('community','diarizen'):
        before,after=(totals(r['systems'][name][key] for r in rows) for key in ('publisher','participants'))
        models[name]=effect(before,after)
    for key in ('before_seconds','after_seconds'):
        assert math.isclose(models['community'][key]['total'],models['diarizen'][key]['total'],abs_tol=1e-7)
    if not pilot:
        score=read(community/'score.json')
        assert sha(community/score['official_csv'])==score['csv_sha256']
        assert math.isclose(models['community']['before_DER_percent'],score['DER_percent'],abs_tol=1e-9)
    report=dict(pilot=pilot,recordings=len(ids),uem_sha256=sha(uem),models=models,rows=rows,
        scope='Frozen full-duration Community-1 UEM and scorer for both systems. DiariZen Table VIII uses its own dscore run. Author placeholder policy remains unverified.')
    tag='first' if pilot else 'full'
    (inputs/('ramc-shared-reference-components-'+tag+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(len(rows),{k:(v['before_DER_percent'],v['after_DER_percent'],v['delta_pp']) for k,v in models.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    run(p.parse_args().pilot)
