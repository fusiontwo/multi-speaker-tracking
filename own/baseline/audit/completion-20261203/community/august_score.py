"""Score the new August predictions using the benchmark-date locked metrics environment."""
from importlib.metadata import version
import hashlib
import json
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCAL = ROOT / '.artifacts/outputs/community-benchmark-msdwild'
KEYS = ('missed detection','false alarm','confusion','total')


def read(path):
    return json.loads(path.read_bytes())


def main():
    full = read(HERE/'august-full.json')
    out = Path(full['receipts'])
    lock = read(ROOT/'evidence/inputs/community-first-score-metrics-lock.json')
    versions = {k:version(k) for k in ('pyannote.metrics','pyannote.core','pyannote.database','numpy','scipy')}
    assert all(lock['packages'][k.replace('.','-')]['version'] == v for k,v in versions.items())
    uem = load_uem(LOCAL/'protocol/test.uem')
    metric = DiarizationErrorRate(collar=0,skip_overlap=False)
    same_components = 0
    receipts = hashlib.sha256()
    changed_release = []
    for uid in sorted(uem):
        path = out/(uid+'.json')
        data = path.read_bytes()
        receipts.update(hashlib.sha256(data).digest())
        row = json.loads(data)
        assert row['binding'] == full['binding'] and row['uri'] == uid
        ref = load_rttm(LOCAL/'protocol/truth'/(uid+'.rttm'))[uid]
        hyp = Annotation(uri=uid)
        for start,end,track,speaker in row['segments']:
            hyp[Segment(start,end),track] = speaker
        current = metric(ref,hyp,uem=uem[uid],detailed=True)
        same_components += all(abs(current[k]-row['components'][k]) < 1.e-6 for k in KEYS)
        release = read(LOCAL/'native-details'/(uid+'.json'))['components']
        if any(abs(current[k]-release[k]) > 1.e-6 for k in KEYS):
            changed_release.append(uid)
    assert len(metric.results_) == full['recordings'] == 490
    result = dict(source='August public pipeline; CPU FP32, release inference dependencies',
                  binding=full['binding'],versions=versions,combined_receipts_sha256=receipts.hexdigest(),
                  recordings=490,historical_DER=100*abs(metric),components={k:metric[k] for k in KEYS},
                  same_current_scorer=same_components,independent_disagreements=full['disagreement'],
                  release_native_component_changes=changed_release,strict_change=False)
    path = HERE/'august-score.json'
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(path)


if __name__ == '__main__':
    main()
