"""Re-audit step 7 (CPU): recount the 1-thread vs 4-thread PCM differences of the thread control (iv) for seg_2s."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
O = Path('/home/yereum/speech-official-XyMSS1/outputs/spatex-strict-20261201')
res = {}
for sub in ('1_4ch_fixed', '3_var_match'):
    e = {}
    for role in ('mixture', 'target', 'enrollment'):
        files = diff = samples = one = more = 0
        for i in range(500):
            a, _ = sf.read(str(O/'Testset/seg_2s'/sub/role/('%06d.wav' % i)), dtype='int16', always_2d=True)
            b, _ = sf.read(str(O/'thread-control-4/seg2/Testset/seg_2s'/sub/role/('%06d.wav' % i)), dtype='int16', always_2d=True)
            d = np.abs(a.astype(np.int32) - b.astype(np.int32))
            files += 1; diff += int(d.any()); samples += d.size; one += int((d == 1).sum()); more += int((d > 1).sum())
        e[role] = dict(files=files, files_with_differences=diff, samples=samples, off_by_one=one, beyond_one=more)
    meta_eq = sum((O/'Testset/seg_2s'/sub/'meta'/('%06d.json' % i)).read_bytes() == (O/'thread-control-4/seg2/Testset/seg_2s'/sub/'meta'/('%06d.json' % i)).read_bytes() for i in range(500))
    e['meta_byte_identical'] = meta_eq
    res[sub] = e
Path(sys.argv[1]).write_text(json.dumps(res, indent=1)+'\n'); print(json.dumps(res, indent=1))
