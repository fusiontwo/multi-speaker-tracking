"""CPU spot check that stored outputs are what the official pipeline + locked checkpoint produce on the stated input.
Runs pyannote.audio 4.0.0 Pipeline.from_pretrained(.artifacts/models/community) on CPU on a few recordings and compares
the result with the stored A and B RTTMs (label-invariant: DER of stored-vs-new and identical segment boundaries).
Writes only to the output JSON given.  Run with the env whose python executes it (A or B):
  CUDA_VISIBLE_DEVICES= nice -n 19 <env python> -I inference_spotcheck.py <repo> <out.json> <corpus:uri[:channel]> ...
"""
import json, sys, time
from pathlib import Path
import torch
from pyannote.audio import Pipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

BASE = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]); ROOT = (BASE / '.artifacts').resolve(); O = ROOT / 'outputs'
RUNS = dict(voxconverse=('community-benchmark-voxconverse', 'community-benchmark-independent-voxconverse', 'Evalvoxconverse'),
            ava=('community-benchmark-ava-excerpts', 'community-benchmark-independent-ava-excerpts', 'Evalava'),
            alimeeting=('community-benchmark-alimeeting-channel1', 'community-benchmark-independent-alimeeting-channel1', 'Evalalimeeting'),
            sdm=('community-benchmark-sdm', 'community-benchmark-independent-sdm', 'Evalsdm'))
torch.set_num_threads(4)
with torch.serialization.safe_globals([Problem, Resolution, Specifications]):
    pipe = Pipeline.from_pretrained(str(ROOT / 'models/community'))
pipe.to(torch.device('cpu'))
res = dict(python=sys.executable, torch=torch.__version__, items={})
for spec in sys.argv[3:]:
    corpus, uri, *ch = spec.split(':')
    a, b, db = RUNS[corpus]
    audio = next((O / a / 'protocol/audio').glob(uri + '.*')).resolve()
    f = dict(uri=uri, audio=str(audio))
    if ch: f['channel'] = int(ch[0])
    t = time.time(); out = pipe(f); el = time.time() - t
    new = out.speaker_diarization
    item = dict(audio=str(audio), channel=f.get('channel'), seconds=el, segments=len(new))
    for side, run in (('A', a), ('B', b)):
        stored = load_rttm(str(O / run / f'{db}.SpeakerDiarization.Benchmark.test/rttm/{uri}.rttm'))[uri]
        m = DiarizationErrorRate(collar=0.0, skip_overlap=False)
        d = m(stored, new, detailed=True)
        sb = sorted((round(s.start, 3), round(s.end, 3)) for s, _ in stored.itertracks())
        nb = sorted((round(s.start, 3), round(s.end, 3)) for s, _ in new.itertracks())
        item[side] = dict(der_stored_vs_new=d['diarization error rate'], boundaries_identical=sb == nb, stored_segments=len(sb),
                          speakers_stored=len(stored.labels()), speakers_new=len(new.labels()))
        nat = O / run / 'native-details' / f'{uri}.json'
        if nat.exists():
            segs = json.loads(nat.read_text())['segments']
            exact = Annotation(uri=uri)
            for s0, e0, tr, lab in segs: exact[Segment(s0, e0), tr] = lab
            m2 = DiarizationErrorRate(collar=0.0, skip_overlap=False)
            item[side]['der_native_vs_new'] = m2(exact, new, detailed=True)['diarization error rate']
            se = sorted((s.start, s.end) for s, _ in exact.itertracks()); ne = sorted((s.start, s.end) for s, _ in new.itertracks())
            item[side]['native_boundaries_max_abs_s'] = max((max(abs(a[0]-b[0]), abs(a[1]-b[1])) for a, b in zip(se, ne)), default=0.0) if len(se) == len(ne) else None
            item[side]['native_segments_bitwise_identical'] = se == ne
    res['items'][spec] = item
    print(spec, json.dumps(item), flush=True)
OUT.write_text(json.dumps(res, indent=1) + '\n')
