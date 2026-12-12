"""Compare full Table 2 draws from two installations at a fixed seed."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from verify_arraydps_table2_draws import base, read, root, sha, verified


def main(deterministic=False):
    prefix = read(base / 'evidence/inputs/arraydps-table2-paired-first10.json')
    mixture = prefix['observations'][4]
    assert mixture['index'] == 4
    original = mixture['roles']['primary']
    other = mixture['roles']['independent']
    assert (original['official_selection'], other['official_selection']) == (0, 4)
    draw = original['draws'][0]
    folder = root / 'data/arraydps/merl-2mix-test/0004'
    manifest = read(folder / 'manifest.json')
    assert sha(folder / 'manifest.json') == mixture['manifest_sha256']
    assert all(sha(folder / f['file']) == f['sha256'] for f in manifest['files'].values())
    assert sha(root / 'models/arraydps/model_ckpt.pt') == prefix['checkpoint_sha256']
    outputs = root / 'outputs'
    paths = [outputs / 'arraydps-table2-primary/0004/trial0', outputs / 'arraydps-table2-0004-same-seed-independent']
    regular = base / 'evidence/inputs/arraydps-table2-0004-same-seed.json'
    if deterministic:
        paths = [outputs / ('arraydps-0004-full-deterministic-'+role) for role in ('primary','independent')]
    receipts, arrays = [], []
    for path, env in zip(paths, ['arraydps-gpu', 'arraydps-independent'], strict=True):
        verified(path, manifest, 4, draw['seed'])
        record = read(path / 'recordings.json')
        assert record['executable'] == str(root / 'env' / env / 'bin/python')
        assert record['device'] == 'cuda' and record['steps'] == 400 and record['seed'] == 200400020
        with np.load(path / 'reference_channel.npz', allow_pickle=False) as archive:
            arrays.append(archive['estimates'])
        receipts.append(record)
    excluded = {'executable', 'inference_seconds', 'peak_cuda_allocated', 'peak_cuda_reserved',
                'cuda_memory_fraction', 'estimates_sha256', 'reconstruction_snr'}
    protocol = {k: v for k, v in receipts[0].items() if k not in excluded}
    assert protocol == {k: v for k, v in receipts[1].items() if k not in excluded}
    if deterministic:
        assert protocol['deterministic_algorithms'] and protocol['cublas_workspace_config']==':4096:8'
        standard=read(regular)['protocol']
        driver=base/'recipes/arraydps_spatial.py'
        old_driver=subprocess.check_output(['git','-C',base,'show','118eb3748:own/baseline/recipes/arraydps_spatial.py'])
        assert hashlib.sha256(old_driver).hexdigest()==standard['recipe_sha256']
        assert sha(driver)==protocol['recipe_sha256']
        def inference_functions(source):
            return {n.name:ast.dump(n) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in ('run','build_sampler')}
        assert inference_functions(old_driver)==inference_functions(driver.read_bytes())
        assert {k:v for k,v in protocol.items() if k not in ('deterministic_algorithms','cublas_workspace_config','recipe_sha256')} == {
            k:v for k,v in standard.items() if k!='recipe_sha256'}
    else:
        assert draw['receipt_sha256'] == sha(paths[0] / 'recordings.json')
    assert arrays[0].shape == arrays[1].shape == (2, 44898)
    diff = arrays[0].astype(np.float64) - arrays[1]
    result = dict(mixture=mixture['mixture'], index=4, input_manifest_sha256=mixture['manifest_sha256'],
                  checkpoint_sha256=prefix['checkpoint_sha256'], protocol=protocol,
                  full_draw_receipts=[dict(path=str(p), sha256=sha(p / 'recordings.json'), record=r)
                                      for p, r in zip(paths, receipts, strict=True)],
                  differing_values=int(np.count_nonzero(diff)), samples=int(diff.size),
                  maximum_absolute_error=float(np.abs(diff).max()), rms_error=float(np.mean(diff**2)**0.5),
                  selected_SI_SDR_original_seeds=[draw['metrics']['SI_SDR_dB'],
                                                  other['draws'][4]['metrics']['SI_SDR_dB']],
                  same_seed_reconstruction_SNR=[r['reconstruction_snr'] for r in receipts],
                  scope='One full 400-step draw for one of 3000 mixtures, selected for a fixed-seed diagnostic after observing the first ten.')
    dest = regular
    if deterministic:
        result['default_fixed_seed_receipt_sha256'] = sha(regular)
        result['deterministic_prefix_sha256'] = sha(base/'evidence/inputs/arraydps-table2-0004-first-deterministic.json')
        dest=base/'evidence/inputs/arraydps-table2-0004-full-deterministic.json'
    pending = dest.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    pending.replace(dest)
    print(result['samples'], result['differing_values'], result['maximum_absolute_error'],
          result['same_seed_reconstruction_SNR'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deterministic-control',action='store_true')
    main(parser.parse_args().deterministic_control)
