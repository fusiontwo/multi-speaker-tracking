"""Fresh-process test of RIR regeneration for the first four training room IDs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]


def render(path):
    import pyroomacoustics as pra
    sys.path.insert(0, str(BASE / 'recipes'))
    import phasecoder_1p5m_retrain_20261202 as training
    rooms = [training._room_job((training.SEED_TRAIN, i)) for i in range(4)]
    training.write_shard(path, rooms)
    initial = hashlib.sha256(path.read_bytes()).hexdigest()
    training.write_shard(path, rooms, initial)
    try:
        training.write_shard(path, rooms, '0' * 64)
    except ValueError:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == initial and not Path(str(path)+'.tmp').exists()
    else:
        raise AssertionError('changed historical shard hash accepted')
    print(json.dumps(dict(version=pra.__version__, requested_threads=os.environ['PRA_NUM_THREADS'],
                          effective_threads=pra.constants.get('num_threads'), shard_sha256=initial,
                          mismatched_rebuild_rejected=True)))


def main():
    with tempfile.TemporaryDirectory(dir=HERE) as scratch:
        report = {}
        arrays = {}
        for name, threads in [('one', 1), ('repeat_one', 1), ('two', 2)]:
            path = Path(scratch) / f'{name}.npz'
            env = dict(os.environ, PRA_NUM_THREADS=str(threads), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            raw = subprocess.check_output([sys.executable, '-IB', __file__, path], text=True, env=env)
            report[name] = json.loads(raw.splitlines()[-1])
            with np.load(path, allow_pickle=False) as data:
                arrays[name] = {k:data[k] for k in data.files}
            report[name]['hashes'] = {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays[name].items()}
            if name == 'one':
                continue
            changed = {}
            for k, ref in arrays['one'].items():
                actual = arrays[name][k]
                if ref.shape != actual.shape:
                    changed[k] = dict(reference_shape=ref.shape, shape=actual.shape)
                elif not np.array_equal(ref, actual):
                    changed[k] = dict(elements=int(np.count_nonzero(ref != actual)),
                                      maximum_absolute_difference=float(np.max(np.abs(ref.astype('f8')-actual))))
            report[name]['changed_fields_vs_one'] = changed
        assert all(r['shard_sha256'] == report['one']['shard_sha256'] for r in report.values())
        (HERE/'renderer-results.json').write_text(json.dumps(report, indent=2)+'\n')
        print({k:r.get('changed_fields_vs_one') for k,r in report.items()})


if __name__ == '__main__':
    if len(sys.argv) == 2:
        render(Path(sys.argv[1]))
    else:
        main()
