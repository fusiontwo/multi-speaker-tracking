"""Compare official pyannote DER versions on typed, unrounded raw-run annotations."""
import argparse
import hashlib
import inspect
import json
import math
import sys
from importlib.metadata import version
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
inputs = base/'evidence/inputs'
corpora = ('msdwild','ava','alimeeting','aishell4','voxconverse')
components = ('total','correct','missed detection','false alarm','confusion')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def evaluate(corpus,pilot):
    folder = root/'outputs'/('community-benchmark-'+corpus)
    score = read(folder/'score.json')
    protocol = read(folder/'protocol.json')
    assert score['in_memory'] and not protocol['pilot'] and protocol['record_native_details']
    assert sha(folder/score['official_csv'])==score['csv_sha256']
    manifest = read(folder/'recordings.json')
    assert len(manifest)==len({r['uri'] for r in manifest})==protocol['records']
    uem = folder/'protocol/test.uem'
    assert sha(uem)==protocol['uem_sha256']
    regions = load_uem(uem)
    assert set(regions)=={r['uri'] for r in manifest}
    metric = DiarizationErrorRate()
    native_seconds = {k:0. for k in components}
    changed = []
    traces = hashlib.sha256()
    for record in manifest:
        uid = record['uri']
        if pilot and uid!='01226':
            continue
        ref = folder/'protocol/truth'/(uid+'.rttm')
        detail = folder/'native-details'/(uid+'.json')
        assert sha(ref)==record['reference_sha256']
        assert sha(detail)==record['unrounded_annotation_and_score_sha256']
        traces.update(json.dumps([uid,sha(ref),sha(detail)]).encode()+b'\n')
        observed = read(detail)
        hypothesis = Annotation(uri=uid)
        for start, end, track, speaker in observed['segments']:
            hypothesis[Segment(start,end),track] = speaker
        reference = load_rttm(ref).get(uid,Annotation(uri=uid))
        scored = metric(reference,hypothesis,uem=regions[uid],detailed=True)
        original = observed['components']
        if scored!=original:
            changed.append(dict(uri=uid,original=original,rescored=scored))
        for key in components:
            native_seconds[key] += original[key]
    count = len(metric.results_)
    assert count==(1 if pilot else protocol['records'])
    native = 100*sum(native_seconds[k] for k in ('missed detection','false alarm','confusion'))/native_seconds['total']
    if not pilot:
        assert math.isclose(native,score['DER_percent'],abs_tol=1e-9,rel_tol=0)
    return dict(recordings=count,native_csv_sha256=score['csv_sha256'],uem_sha256=sha(uem),
                recording_manifest_sha256=sha(folder/'recordings.json'),used_trace_and_reference_sha256=traces.hexdigest(),
                native_DER_percent=native,rescored_DER_percent=100*abs(metric),
                native_seconds=native_seconds,rescored_seconds={k:metric[k] for k in components},
                changed_recordings=changed)


def control(pilot):
    versions = {k:version(k) for k in ('pyannote.metrics','pyannote.core','pyannote.database','numpy','scipy')}
    scorers = {obj.__name__:sha(Path(inspect.getsourcefile(obj))) for obj in (DiarizationErrorRate,Annotation,load_rttm)}
    datasets = {c:evaluate(c,pilot) for c in (('msdwild',) if pilot else corpora)}
    if versions['pyannote.metrics']=='4.2.0':
        assert not any(d['changed_recordings'] for d in datasets.values()), 'Frozen native scorer disagrees with raw-run traces'
    report = dict(executable=sys.executable,versions=versions,source_sha256=scorers,pilot=pilot,datasets=datasets,
                  scope='Scorer-only diagnostic on full-precision primary outputs. This does not add an independent inference.')
    tag = ('01226' if pilot else 'full')+'-'+versions['pyannote.metrics']
    (root/'outputs'/('community-der-versions-'+tag+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(versions,{c:(d['recordings'],len(d['changed_recordings']),d['rescored_DER_percent']) for c,d in datasets.items()},flush=True)


def compare(first_score_lock=False):
    reports = {}
    historical='4.0.0rc1' if first_score_lock else '4.0.0'
    for version_id in ('4.2.0',historical):
        for scope in ('01226','full'):
            path = root/'outputs'/f'community-der-versions-{scope}-{version_id}.json'
            reports[scope,version_id] = read(path)
    comparisons = {}
    for corpus in corpora:
        a,b=[reports['full',v]['datasets'][corpus] for v in ('4.2.0',historical)]
        assert a['used_trace_and_reference_sha256']==b['used_trace_and_reference_sha256'] and a['uem_sha256']==b['uem_sha256']
        comparisons[corpus]=dict(recordings=a['recordings'],current_DER_percent=a['rescored_DER_percent'],
                                 release_era_DER_percent=b['rescored_DER_percent'],different_recordings=len(b['changed_recordings']),
                                 delta_pp=b['rescored_DER_percent']-a['rescored_DER_percent'])
    out = dict(comparison=comparisons,runs={f'{scope}-{v}':r for (scope,v),r in reports.items()})
    file=inputs/'community-der-version-comparison.json'
    if first_score_lock:
        env=inputs/'community-first-score-metrics-lock.json'
        lock=read(env)
        run_python=Path(reports['full',historical]['executable'])
        expected_python=Path(lock['executable'])
        assert run_python.name==expected_python.name and run_python.parent.samefile(expected_python.parent)
        for package,v in reports['full',historical]['versions'].items():
            assert lock['packages'][package.replace('.','-')]['version']==v
        out['lock_receipt_sha256']=sha(env)
        file=inputs/'community-first-score-metrics-comparison.json'
    file.write_text(json.dumps(out,indent=2)+'\n')
    print(comparisons,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('pilot','full','compare','compare-first-score'))
    args=p.parse_args()
    if args.action in ('compare','compare-first-score'):
        compare(args.action=='compare-first-score')
    else:
        control(args.action=='pilot')
