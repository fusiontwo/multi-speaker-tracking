"""VoxConverse: local reference + UEM (as scored by the Community-1 runs) versus the authors' published frame targets and
UEM of VoxConverse.SpeakerDiarization.Benchmark (aplaquet/IS2024-powerset-calibration @f16484d; only the uem, ref_* and
uri columns were fetched by HTTP byte range).  Also compares the authors' chunk count with the local audio duration.
Run: <env/community python> -I vox_reference_check.py <repo> <NPZ dir> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np
from pyannote.core import Segment
from pyannote.database.util import load_rttm, load_uem

BASE = Path(sys.argv[1]).resolve(); NPZ = Path(sys.argv[2]) / 'voxconverse'; OUT = Path(sys.argv[3])
prot = (BASE / '.artifacts/outputs/community-benchmark-voxconverse/protocol').resolve()
uem = load_uem(str(prot / 'test.uem'))
DUR, NF, STEP = 5.0, 293, 1.25
res, tot = {}, dict(ref_diff=0, uem_diff=0, files_ref_identical=0, files_uem_identical=0, chunk_count_diff=0)
for uri in sorted(json.load(open(NPZ / 'index.json'))['files']):
    pub = np.load(NPZ / f'{uri}.npz'); n = len(pub['uem']) // NF
    ref = load_rttm(str(prot / 'truth' / f'{uri}.rttm'))[uri].crop(uem[uri]); labels = sorted(ref.labels())
    pcols = [k for k in range(64) if f'ref_{k}' in pub.files and (pub[f'ref_{k}'] >= 0).any()]
    um = uem[uri].support().to_annotation(); um = um.rename_labels(mapping={l: 'u' for l in um.labels()})
    rd = ud = 0
    for i in range(n):
        ext = Segment(i * STEP, i * STEP + DUR)
        mine = ref.discretize(support=ext, resolution=DUR / NF, duration=DUR, labels=labels).data > 0.5
        p = np.stack([pub[f'ref_{k}'][i * NF:(i + 1) * NF] for k in range(len(labels))], -1) if labels else np.zeros((NF, 0))
        rd += int((mine != p).sum())
        mu = um.discretize(support=ext, resolution=DUR / NF, duration=DUR, labels=['u']).data[:, 0] > 0.5
        ud += int((mu != pub['uem'][i * NF:(i + 1) * NF].astype(bool)).sum())
    dur = uem[uri].extent().end
    expected = int(np.ceil(max(dur - DUR, 0) / STEP)) + 1
    res[uri] = dict(chunks=n, expected_chunks_from_local_duration=expected, local_labels=len(labels), published_label_columns=len(pcols),
                    ref_frames_differing=rd, uem_frames_differing=ud, local_uem_end=dur)
    tot['ref_diff'] += rd; tot['uem_diff'] += ud; tot['files_ref_identical'] += rd == 0; tot['files_uem_identical'] += ud == 0
    tot['chunk_count_diff'] += n != expected
tot['files'] = len(res)
tot['label_count_mismatch'] = [u for u, v in res.items() if v['local_labels'] != v['published_label_columns']]
OUT.write_text(json.dumps(dict(summary=tot, per_file=res), indent=1) + '\n')
print(json.dumps(tot))
worst = sorted(res.items(), key=lambda kv: -kv[1]['ref_frames_differing'])[:8]
for u, v in worst: print(u, v)
