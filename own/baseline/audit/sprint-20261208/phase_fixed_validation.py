"""Check finite-corpus endpoints on the original full G4 dev cohort and score saved rows independently."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def verify():
    path = HERE / 'phase-fixed-clips-predictions.npz'
    report = json.loads((HERE / 'phase-fixed-clips.json').read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report['row_sha256']
    count = 0
    with np.load(path, allow_pickle=False) as f:
        for model, groups in report['learning_curve'].items():
            for group, expected in groups.items():
                bounds = f[f'{group}__truth'][:, 0]
                ids = f[f'{group}__{model}']
                errors, full, emitted, silence = [], 0, 0, 0
                for (force, decision), truth in zip(ids, bounds, strict=True):
                    if np.isnan(truth):
                        silence += int(decision == 37)
                        continue
                    guess = float(force)*10 - 180
                    error = min(abs(guess-truth+k*360) for k in (-1, 0, 1))
                    errors.append(error)
                    if decision != 37:
                        assert decision == force
                        emitted += 1
                        full += int(error <= 10)
                assert full == expected['full_hits10'] and emitted == expected['emitted']
                assert silence == expected['correct_silence'] and len(errors) == expected['n']
                np.testing.assert_allclose(np.mean(errors), expected['mae'], atol=1e-9, rtol=0)
                count += len(ids)
    return count


def main():
    from phase_fixed_clips import p, r
    import jax
    assert {d.platform for d in jax.devices()} == {'cpu'}
    scope, template = p.native.setup()
    fns = r.make_fns(scope['gd'], scope['rest'], scope['hp'], scope['ut'])
    vs, sha = r.build_val(fns, None)
    ref = HERE.parent / 'final-20261206/phase/registered-gate4/repeat/cursor.json'
    official = json.loads(ref.read_bytes())['val_wave_sha256']
    base = r.OUT / 'sprint-finite-clean'
    sources = dict(parent=p.PARENT, fixed=base/'fixed-99168.npz', redrawn=base/'redrawn-99168.npz')
    runs = {}
    for model, path in sources.items():
        w, _ = r.tree_load(path, template)
        native = p.G.eval_gate4(fns, w, vs)
        shuffled = p.G.eval_gate4(fns, w, vs, permute=True)
        assert native['n'] == shuffled['n'] == 2912
        runs[model] = dict(sha256=p.native.sha(path), native=native, permuted=shuffled,
                           shuffle_drop_pp=native['acc10']-shuffled['acc10'])
    r.write_json(HERE/'phase-fixed-validation.json', dict(runs=runs, waveform_sha256=sha,
                 registered_execution_waveform_sha256=official, backend='cpu', formal_gate=False,
                 independently_scored_rows=verify()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    if parser.parse_args().verify:
        print(verify())
    else:
        import sys
        sys.path.insert(0, str(HERE))
        main()
