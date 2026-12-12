"""Compare the actual cu13 and cu12 low-latency run outputs on the native scoring interval."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'nemo-phase-followup/clean-repeat'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def first(mask):
    locations = np.flatnonzero(mask)
    return int(locations[0]) if locations.size else None


def compare(a, b):
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    active_a, active_b = a > .5, b > .5
    masks = ((a != b).any(axis=1), (active_a != active_b).any(axis=1),
             active_a.sum(axis=1) != active_b.sum(axis=1))
    result = {}
    for key, mask in zip(('posterior', 'activity', 'active_count'), masks, strict=True):
        frame = first(mask)
        # Independent straight-line search runs only to the first differing frame.
        checked = None
        for i in range(len(a)):
            x, y = a[i].tolist(), b[i].tolist()
            if key != 'posterior':
                x, y = [v > .5 for v in x], [v > .5 for v in y]
            differs = sum(x) != sum(y) if key == 'active_count' else x != y
            if differs:
                checked = i
                break
        assert checked == frame
        result[key] = dict(frame=frame, seconds=frame / 100 if frame is not None else None,
                           affected_frames=int(mask.sum()), a=a[frame].tolist() if frame is not None else None,
                           b=b[frame].tolist() if frame is not None else None)
    return result


def main():
    a = np.array([[.1,.2],[.2,.3],[.51,.49],[.5,.3]], np.float32)
    b = a.copy()
    assert all(v['frame'] is None for v in compare(a,b).values())
    b[1,1] = .4
    b[2] = [.49,.51]
    b[3,0] = .51
    assert [v['frame'] for v in compare(a,b).values()] == [1,2,3]
    with (SOURCE/'baseline-recordings.csv').open() as stream:
        hashes = {(r['run'],r['uid']):r['posterior_sha256'] for r in csv.DictReader(stream)}
    reg = json.loads((SOURCE/'registration.json').read_bytes())
    p = {}
    specs = {}
    for side, src in reg['inputs'].items():
        file = Path(src['manifest'])
        assert digest(file.read_bytes()) == src['manifest_sha256']
        cache = torch.load(file.with_name('predictions.pt'), mmap=True, weights_only=True, map_location='cpu')
        assert cache['metadata']['output_subsampling_factor'] == 1
        ids = cache['metadata']['recording_ids']
        assert len(ids) == len(set(ids)) == 16
        p[side] = dict(zip(ids,cache['predictions'],strict=True))
        specs[side] = {r['uid']:r for r in src['rows']}
        assert set(p[side]) == set(specs[side])
    assert specs['A'] == specs['B'] and list(p['A']) == list(p['B'])
    records = {}
    for uid in p['A']:
        n = math.ceil(specs['A'][uid]['duration'] * 100)
        pair = []
        for side in ('A','B'):
            values = p[side][uid].contiguous().numpy()
            assert digest(memoryview(values).cast('B')) == hashes[side,uid]
            assert values.shape[0] == 1 and values.shape[1] >= n-1 and values.shape[2] == 8
            pair.append(values[0,:n])
        records[uid] = dict(manifest_frames_ceiling=n, valid_frames=len(pair[0]), **compare(*pair))
    assert len(records) == 16 and reg['seed'] == 42
    receipt = dict(source_registration_sha256=digest((SOURCE/'registration.json').read_bytes()),
                   design_sha256=digest((HERE/'registration.md').read_bytes()), records=records,
                   first_compressed_feedback_seconds=39.12,
                   before_compressed_feedback={k:sum(row[k]['seconds'] is not None and row[k]['seconds']<39.12
                                                        for row in records.values()) for k in ('posterior','activity','active_count')})
    tmp = HERE/'sdm-first.pending'
    tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    tmp.replace(HERE/'sdm-first.json')
    print(receipt['before_compressed_feedback'], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
