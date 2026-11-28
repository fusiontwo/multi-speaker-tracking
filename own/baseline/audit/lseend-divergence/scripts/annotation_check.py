"""Label construction as actually executed by metrics.gen_ref (metrics.py:48-69): are coincident segments of two
speakers kept or overwritten? gen_ref builds Segment(s, e) from 0-d torch tensors; pyannote.core Segment is a frozen
dataclass hashed on its fields, and tensors hash by identity, so equal-valued segments may stay distinct keys.
Compares, per recording, the number of (segment, speaker) pairs created with the number of tracks the Annotation
holds, for the 10 ms reference and for the 100 ms hypothesis, and the same construction with Python ints.
Usage: python -I annotation_check.py OUT.json"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, load_cfg, label_set  # noqa: E402
import numpy as np, torch, h5py  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from pyannote.core import Segment, Annotation  # noqa: E402


def build(matrix, scale, as_int):
    ann = Annotation(uri='x'); created = 0; pairs = set(); coincident = 0
    for spkid, frames in enumerate(matrix.T):
        frames = F.pad(frames, (1, 1), 'constant')
        changes, = torch.where(torch.diff(frames, dim=0) != 0)
        for s, e in zip(changes[::2], changes[1::2]):
            key = (int(s) * scale, int(e) * scale)
            coincident += key in pairs; pairs.add(key)
            seg = Segment(*key) if as_int else Segment(s * scale, e * scale)
            ann[seg] = str(spkid); created += 1
    return created, len(list(ann.itertracks())), coincident


res = {}
for split in ('test', 'dev'):
    run = OUT / f'lseend-native-{split}'
    ds = label_set(run, load_cfg(run)); rows = []
    for i in range(len(ds)):
        label, rec = ds.__getfulllabel__(i)
        T, n = label.shape            # metrics.py:41-46 sorts columns by first appearance (no effect on counts)
        with h5py.File(run / f'{rec}.h5', 'r') as h:
            pred = torch.where(torch.from_numpy(np.array(h['T_hat'])).float() > 0.5, 1, 0)
        r_t = build(label, 1, False); r_i = build(label, 1, True)
        h_t = build(pred, 10, False); h_i = build(pred, 10, True)
        rows.append(dict(uid=rec, ref_created=r_t[0], ref_kept_tensor=r_t[1], ref_kept_int=r_i[1], ref_coincident=r_t[2],
                         hyp_created=h_t[0], hyp_kept_tensor=h_t[1], hyp_kept_int=h_i[1], hyp_coincident=h_t[2]))
    tot = {k: sum(r[k] for r in rows) for k in rows[0] if k != 'uid'}
    res[split] = dict(totals=tot, rows=rows)
    print(split, tot, flush=True)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1) + '\n')
