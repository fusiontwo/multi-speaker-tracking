"""Reviewer: size of the difference between the Track B test sets (OMP_NUM_THREADS=4) and a single-thread regeneration."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
A = Path('/home/yereum/speech-official-XyMSS1/outputs/spatex-trackb-20261130')
B = Path('/home/yereum/proj/multi-speaker/own/baseline/audit/trackb-review-20261130/out/spatex-regen-omp1')
ha = dict(l.split()[::-1] for l in (A / 'Testset.sha256').read_text().splitlines())
hb = dict(l.split()[::-1] for l in (B / 'Testset.sha256').read_text().splitlines())
assert set(ha) == set(hb)
diff = sorted(f for f in ha if ha[f] != hb[f])
by = {}
maxlsb = 0; diffsamples = 0; total = 0
for f in diff:
    parts = f.split('/'); key = f'{parts[2]}/{parts[3]}'
    by[key] = by.get(key, 0) + 1
    if f.endswith('.wav'):
        a, _ = sf.read(A / f, dtype='int16', always_2d=True); b, _ = sf.read(B / f, dtype='int16', always_2d=True)
        d = np.abs(a.astype(int) - b.astype(int)); maxlsb = max(maxlsb, int(d.max())); diffsamples += int((d > 0).sum()); total += d.size
res = dict(files=len(ha), differing_files=len(diff), by_subset_and_kind=by, max_abs_diff_lsb=maxlsb,
           differing_samples_in_differing_wavs=diffsamples, samples_in_differing_wavs=total)
print(json.dumps(res, indent=1)); (Path(sys.argv[1]) / 'spatex-thread-diff.json').write_text(json.dumps(res, indent=1))
