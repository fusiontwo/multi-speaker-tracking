"""Exercise the released encoder's coordinate conversion on a centroid microphone."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE.parents[1] / '.artifacts'
sys.path.insert(0, str(ART / 'src/phasecoder-pristine-7db2e47c'))
from phasecoder_jax.phasecoder_model import arbitrary_mic_geometry_embeddings


def main():
    xy = [[0, 0], [1, 0], [0, 1], [-1, -1], [2, 0], [-2, 0], [0, 2], [0, -2]]
    mics = np.column_stack([xy, np.zeros(8)]) / 32
    control = mics.copy()
    control[0, 0] += 1 / 1024
    with np.errstate(invalid='ignore', divide='ignore'):
        bad = arbitrary_mic_geometry_embeddings(mics)
        good = arbitrary_mic_geometry_embeddings(control)
    assert np.isfinite(bad[1:]).all() and not np.isfinite(bad[0]).all() and np.isfinite(good).all()
    base = ART / 'outputs/phasecoder-1p5m-retrain-20261202'
    summary = {}
    for path in [base / 'rir-val.npz', *sorted((base / 'rirring').glob('shard-*.npz'))]:
        with np.load(path, allow_pickle=False) as data:
            arrays = np.unique(data['mics'], axis=0)
        total = hits = 0
        for size in range(3, 9):
            for subset in combinations(range(8), size):
                selected = arrays[:, subset].astype(np.float64)
                radii2 = ((selected - selected.mean(axis=1, keepdims=True)) ** 2).sum(axis=-1)
                hits += int((radii2 == 0).any(axis=1).sum())
                total += len(arrays)
        summary[path.name] = dict(distinct_arrays=len(arrays), subsets=total, with_centroid_mic=hits)
    result = dict(geometry_m=mics.tolist(), single_mic_positive_control_displacement_m=1/1024,
                  nonfinite_embedding_elements=int((~np.isfinite(bad)).sum()), control_nonfinite=0,
                  observed_files=summary, total_subsets=sum(r['subsets'] for r in summary.values()),
                  total_centroid_hits=sum(r['with_centroid_mic'] for r in summary.values()))
    (HERE / 'centroid.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result['nonfinite_embedding_elements'], result['total_centroid_hits'], result['total_subsets'])


if __name__ == '__main__':
    main()
