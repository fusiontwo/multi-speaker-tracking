"""Write the LS-EEND decisions of one official test run as per-recording RTTMs (no inference).

Released AMI inference YAML: 8 kHz, hop 80, subsampling 10 -> one posterior row per 100 ms,
decision = posterior > 0.5, no median filter. Row k covers [0.1 k, 0.1 (k + 1)) seconds, which is
how the release `metrics.py` places hypothesis frames.

    .artifacts/env/lseend/bin/python research_baseline/lseend_to_rttm.py <official run folder> <rttm folder>
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

run, target = Path(sys.argv[1]), Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
receipt = {}
for path in sorted(run.glob('*.h5')):
    with h5py.File(path, 'r') as store:
        active = np.asarray(store['T_hat']) > 0.5
    lines = []
    for speaker in range(active.shape[1]):
        change = np.flatnonzero(np.diff(np.concatenate([[0], active[:, speaker].astype(np.int8), [0]])))
        lines += [(0.1 * a, f'SPEAKER {path.stem} 1 {0.1 * a:.3f} {0.1 * (b - a):.3f} <NA> <NA> spk{speaker} <NA> <NA>')
                  for a, b in zip(change[::2], change[1::2])]
    text = ''.join(line + '\n' for _, line in sorted(lines))
    (target / (path.stem + '.rttm')).write_text(text)
    receipt[path.stem] = dict(posterior_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), frames=int(active.shape[0]),
                              rttm_sha256=hashlib.sha256(text.encode()).hexdigest())
(target / 'source.json').write_text(json.dumps(dict(run=str(run), threshold=0.5, frame_seconds=0.1, recordings=receipt), indent=2) + '\n')
print(len(receipt), 'recordings ->', target)
