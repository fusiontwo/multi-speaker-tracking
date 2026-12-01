"""SPATEX Strict attempt on recovered-rule scenes (PROTOCOL.md "Registered 2026-12-01 03:01 KST", CE1 of
research_baseline/deep-search-20261201/spatex.json): scene builder.

Runs the UNMODIFIED official builder src.training.build_testsets.main() of the official tree 9d0cd2d5 with exactly one
change made in memory: src.training.dataset._compose_sample_seed is replaced by (base, epoch, index) -> base + index,
with epoch 0 asserted. Nothing in the official tree is edited (checked before and after; PYTHONDONTWRITEBYTECODE=1 is
required so no byte code is written into the tree either).

Usage (cwd = the official tree, as the README runs the builder from the repository root):
  env/spatex/bin/python <this file> --record <json> -- <official build_testsets arguments>
The official arguments are passed to the builder's own argparse unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
tree = root / 'src/spatex'
COMMIT = '9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05'
SOURCE_SHA256 = {
    'src/training/dataset.py': '624e744ded3792475a0094eb41d9ba554ddfcc2a554e237feb6a586f218c1d01',
    'src/training/build_testsets.py': '717d54c7cfc10756ccf4508eb339113a354f59a845e70ff6a485d0ec97ae5855',
}


def sha(path):
    digest = hashlib.sha256()
    with open(str(path), 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def tree_state():
    head = subprocess.check_output(['git', '-C', str(tree), 'rev-parse', 'HEAD'], universal_newlines=True).strip()
    status = subprocess.check_output(['git', '-C', str(tree), 'status', '--porcelain', '--untracked-files=no'],
                                     universal_newlines=True)
    files = {rel: sha(tree / rel) for rel in SOURCE_SHA256}
    return dict(head=head, tracked_changes=status.splitlines(), source_sha256=files)


def check_tree(state):
    assert state['head'] == COMMIT, state['head']
    assert state['tracked_changes'] == [], state['tracked_changes']
    assert state['source_sha256'] == SOURCE_SHA256, state['source_sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--record', required=True, type=Path)
    parser.add_argument('builder_args', nargs=argparse.REMAINDER)
    options = parser.parse_args()
    builder_args = options.builder_args
    if builder_args[:1] == ['--']:
        builder_args = builder_args[1:]
    assert not options.record.exists(), 'record exists: %s' % options.record
    assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1', 'set PYTHONDONTWRITEBYTECODE=1'
    assert Path.cwd().resolve() == tree, 'run from the official tree (README)'
    before = tree_state()
    check_tree(before)

    sys.path.insert(0, str(tree))
    from src.training import build_testsets as builder, dataset
    import pyroomacoustics as pra
    import torch
    import torchaudio
    import numpy
    import scipy
    assert Path(dataset.__file__).resolve() == tree / 'src/training/dataset.py'
    assert Path(builder.__file__).resolve() == tree / 'src/training/build_testsets.py'

    calls = []
    released = dataset._compose_sample_seed

    def recovered_seed(base_seed, epoch, index):
        # The only change: seed = base + index (the recovered rule), for the validation/test epoch 0 only.
        assert int(epoch) == 0, epoch
        calls.append((int(base_seed), int(index)))
        return int(base_seed) + int(index)

    threads = dict(
        environment={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PRA_NUM_THREADS',
                                                     'OPENBLAS_NUM_THREADS')},
        torch_num_threads=torch.get_num_threads(), torch_num_interop_threads=torch.get_num_interop_threads(),
        pyroomacoustics_num_threads=pra.constants.get('num_threads'), os_cpu_count=os.cpu_count(),
        sched_affinity_cpus=len(os.sched_getaffinity(0)))
    record = dict(
        purpose='SPATEX Strict attempt (PROTOCOL.md 2026-12-01 03:01 KST, CE1): official builder, only '
                'dataset._compose_sample_seed replaced by (base, epoch, index) -> base + index, epoch 0 asserted',
        official_command=['python', '-m', 'src.training.build_testsets'] + builder_args,
        wrapper=str(Path(__file__).resolve()), wrapper_sha256=sha(Path(__file__)),
        cwd=str(Path.cwd()), python=sys.executable, python_version=platform.python_version(),
        versions=dict(torch=torch.__version__, torchaudio=torchaudio.__version__, numpy=numpy.__version__,
                      scipy=scipy.__version__, pyroomacoustics=pra.__version__),
        platform=platform.platform(), threads=threads, tree_before=before,
        released_seed_function_replaced=released.__module__ + '._compose_sample_seed',
        start=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    print(json.dumps(dict(threads=threads, command=record['official_command'])), flush=True)

    dataset._compose_sample_seed = recovered_seed
    sys.argv = ['build_testsets'] + builder_args
    started = time.time()
    try:
        builder.main()
    finally:
        dataset._compose_sample_seed = released
    record['seconds'] = round(time.time() - started, 1)
    record['end'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')

    # Proof the replacement ran: one call per built scene, base 42, epoch 0, and every saved meta carries 42 + index.
    record['seed_function_calls'] = len(calls)
    record['seed_function_bases'] = sorted({b for b, _ in calls})
    after = tree_state()
    check_tree(after)
    record['tree_after'] = after
    out_root = Path(builder_args[builder_args.index('--out_root') + 1]).resolve()
    built = {}
    for meta_dir in sorted(out_root.glob('seg_*/*/meta')):
        files = sorted(meta_dir.glob('*.json'))
        seeds_ok = all(json.loads(p.read_text())['sample_seed'] == 42 + int(p.stem) for p in files)
        built[str(meta_dir.parent.relative_to(out_root))] = dict(scenes=len(files), sample_seed_is_42_plus_index=seeds_ok)
        assert seeds_ok
    record['built'] = built
    assert len(calls) == sum(v['scenes'] for v in built.values()), (len(calls), built)
    assert record['seed_function_bases'] == [42]
    manifest = out_root.parent / (out_root.name + '.sha256')
    lines = ['%s  %s' % (sha(p), p.relative_to(out_root.parent)) for p in sorted(out_root.rglob('*')) if p.is_file()]
    manifest.write_text('\n'.join(lines) + '\n')
    record['manifest'] = dict(path=str(manifest), files=len(lines), sha256=sha(manifest))
    options.record.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(seconds=record['seconds'], built=built, manifest=record['manifest'])), flush=True)


if __name__ == '__main__':
    main()
