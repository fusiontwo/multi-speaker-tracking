"""Compare same-seed raw sampler traces from independent installations at the first guidance update."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_arraydps_table2_draws import base, read, root, sha


def compare(mode):
    trial = base / 'evidence/inputs/arraydps-table2-0004-same-seed.json'
    full = read(trial)
    keys = ['schedule', 'padded_mixture', 'iva_stft', 'iva_separated_stft', 'iva', 'random_0',
            'initial_state', 'gamma', 'initial_filter', 'random_1', 'first_sigma', 'first_noisy_input',
            'first_denoised']
    if mode != 'step':
        keys.extend(['all_channels_hat', 'loss_0', 'denoised_cotangent_0', 'input_gradient_0',
                     'loss_1', 'denoised_cotangent_1', 'input_gradient_1'])
    keys.append('first_guided_score')
    records, stages = [], {}
    with ExitStack() as guard:
        arrays = []
        for role, original in zip(('primary', 'independent'), full['full_draw_receipts'], strict=True):
            folder = root / 'outputs' / f'arraydps-0004-first-{mode}-{role}'
            path = folder / 'paper.npz'
            runtime = read(folder / 'prefix-runtime.json')
            assert str(Path(runtime['original'])) == original['path']
            assert sha(Path(runtime['original']) / 'recordings.json') == runtime['original_receipt_sha256'] == original['sha256']
            assert runtime['python'] == original['record']['executable'] and runtime['device'] == 'cuda'
            assert runtime['seed'] == original['record']['seed'] and sha(path) == runtime['tensor_archive_sha256']
            assert bool(runtime.get('deterministic_algorithms')) == (mode == 'deterministic')
            assert bool(runtime.get('guidance_detail')) == (mode != 'step')
            if mode=='workspace':
                assert runtime['cublas_workspace_config']==':4096:8'
            arrays.append(guard.enter_context(np.load(path, allow_pickle=False)))
            records.append(runtime)
        differing_runtime_fields = {'python', 'original', 'original_receipt_sha256', 'tensor_archive_sha256'}
        assert {k:v for k,v in records[0].items() if k not in differing_runtime_fields} == {
            k:v for k,v in records[1].items() if k not in differing_runtime_fields}
        assert set(arrays[0].files) == set(arrays[1].files) == set(keys)
        for key in keys:
            left, right = [a[key] for a in arrays]
            assert left.shape == right.shape and left.dtype == right.dtype
            precision = np.complex128 if np.iscomplexobj(left) else np.float64
            diff = np.abs(left.astype(precision) - right)
            assert np.isfinite(diff).all()
            stages[key] = dict(shape=list(left.shape), dtype=str(left.dtype), elements=int(diff.size),
                               different=int(np.count_nonzero(diff)), max_abs=float(diff.max()),
                               rms=float(np.sqrt(np.mean(diff**2))),
                               sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in (left, right)])
    result = dict(full_same_seed_sha256=sha(trial), checkpoint_sha256=full['checkpoint_sha256'],
                  mixture_sha256=full['protocol']['mixture_sha256'], runs=records, stages=stages,
                  first_observed_difference=next((k for k in keys if stages[k]['different']), None),
                  scope='First sampler evaluation of raw 2Mix observation 0004 at seed 200400020.')
    out = base / 'evidence/inputs' / f'arraydps-table2-0004-first-{mode}.json'
    tmp = out.with_suffix('.pending')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    tmp.replace(out)
    print(result['first_observed_difference'], [(k,v['different'],v['max_abs']) for k,v in stages.items() if v['different']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['step', 'gradient', 'deterministic','workspace'])
    compare(parser.parse_args().mode)
