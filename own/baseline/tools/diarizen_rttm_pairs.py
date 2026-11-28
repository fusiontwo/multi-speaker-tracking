"""Score DiariZen RTTM pairs against each other and against the reference for one meeting (pyannote.metrics, collar 0).

    <env/diarizen-gpu python> -I tools/diarizen_rttm_pairs.py REFERENCE_RTTM A.rttm+B.rttm [...]
"""
import hashlib, json, sys
from pathlib import Path
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate
def load(p, uri='L_R004S02C01'):
    a = Annotation(uri=uri)
    for i, l in enumerate(Path(p).read_text().splitlines()):
        f = l.split()
        if f and f[1] == uri:
            a[Segment(float(f[3]), float(f[3]) + float(f[4])), i] = f[7]
    return a
ref = load(sys.argv[1])
out = []
for pair in sys.argv[2:]:
    x, y = pair.split('+')
    a, b = load(x), load(y)
    m = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    la, lb = Path(x).read_bytes().splitlines(), Path(y).read_bytes().splitlines()
    out.append(dict(a=x.split('/outputs/')[-1], b=y.split('/outputs/')[-1], sha=[hashlib.sha256(Path(p).read_bytes()).hexdigest()[:8] for p in (x, y)],
                    lines=[len(la), len(lb)], lines_only_in_a=len(set(la) - set(lb)), lines_only_in_b=len(set(lb) - set(la)),
                    speakers=[len(a.labels()), len(b.labels())], der_a_vs_b_percent=100 * m(a, b),
                    der_vs_reference_percent=[100 * DiarizationErrorRate(collar=0.0, skip_overlap=False)(ref, h) for h in (a, b)]))
print(json.dumps(out, indent=1))
