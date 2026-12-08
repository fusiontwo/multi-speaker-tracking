"""Count directional labels on completely silent dry contexts in the fixed development stream."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'recipes'))
import phasecoder_1p5m_retrain_20261202 as r


def main():
    win = r.Window()
    win.shards = {0: r.load_shard(r.VALBANK)}
    win.keys, win.counts = [0], [len(win.shards[0]['length'])]
    pool = r.load_pool(r.val_pool_files(), threads=1)
    rows = []
    for name, esc in [('clean', None), ('noisy', r.load_esc({5}))]:
        for channels in range(3, 9):
            seed = [r.SEED_VAL, channels, int(esc is not None)]
            before, after = (np.random.default_rng(seed) for _ in range(2))
            corrections = 0
            for _ in range(r.CFG['val_per_mics']//128):
                old = r.assemble(before, channels, 128, win, pool, esc)
                fixed = r.assemble(after, channels, 128, win, pool, esc, label_empty_context=True)
                for key in old.keys() - {'keep_s','lab','truth'}:
                    np.testing.assert_array_equal(old[key], fixed[key])
                changed = np.any(old['lab'] != fixed['lab'], axis=1)
                np.testing.assert_array_equal(changed, old['keep_s'].astype(bool) & ~old['spc'].any(axis=1))
                assert np.all(fixed['lab'][changed] == [r.NO_AZ, r.NO_EL, r.NO_DI])
                np.testing.assert_array_equal(old['truth'][~changed], fixed['truth'][~changed])
                assert np.isnan(fixed['truth'][changed]).all()
                corrections += changed.sum()
                del old, fixed
            rows.append(dict(split=name, channels=channels, n=r.CFG['val_per_mics'],
                             silent_direction_labels_before=int(corrections), after=0))
    (HERE/'phase-validation-labels.json').write_text(json.dumps(rows, indent=2)+'\n')


if __name__ == '__main__':
    main()
