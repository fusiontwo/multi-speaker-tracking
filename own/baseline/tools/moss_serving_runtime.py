"""Record or reconstruct the local native MOSS serving diagnostic installation."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
artifacts = (base/'.artifacts').resolve()
lock = base/'locks/moss-native-serving-runtime.json'
checkout = artifacts/'src'/('sglang-omni-'+json.loads((base/'evidence/inputs/moss-serving-ci-sources.json').read_bytes())['revision'][:12])
groups = ('support-imports','engine-extra','engine-deps','deps')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(directory):
    packages = {}
    for p in sorted(directory.glob('*.dist-info')):
        if p.is_symlink():
            continue
        metadata = md.PathDistribution(p)
        packages[metadata.metadata['Name']] = dict(version=metadata.version, metadata_sha256=digest(p/'METADATA'),
                                                   wheel_sha256=digest(p/'WHEEL'))
    return packages


def snapshot(work):
    site = work/'venv/lib/python3.12/site-packages'
    bins = [(g,work/g) for g in groups] + [('venv',site)]
    packages = {g:inventory(path) for g,path in bins}
    assert all(packages.values()) and packages['venv']['torch']['version'] == '2.14.1'
    overlays = [str(Path(p).relative_to(artifacts)) for p in (site/'existing_runtime.pth').read_text().splitlines()]
    links = {p.name:str(p.resolve()) for p in site.iterdir() if p.is_symlink()}
    return dict(python_version=subprocess.check_output([work/'venv/bin/python','--version'],text=True).strip(),
                source_revision=json.loads((base/'evidence/inputs/moss-serving-ci-sources.json').read_bytes())['revision'],
                packages=packages, shared_python_packages=overlays, shared_cuda_library_links=links)


def serving_environment(work):
    assert snapshot(work)==json.loads(lock.read_bytes())
    return dict(os.environ, PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', CUDA_HOME='/usr/local/cuda',
                PATH='/usr/local/cuda/bin:'+os.environ['PATH'], OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                PYTHONPATH=os.pathsep.join(str(p) for p in [checkout,*[work/g for g in groups]]))


def rebuild(work):
    expected = json.loads(lock.read_bytes())
    if (work/'venv').exists():
        if snapshot(work) != expected:
            raise ValueError('Existing runtime differs from lock. Use a new destination to reconstruct.')
        return
    work.mkdir(parents=True, exist_ok=True)
    uv = artifacts/'tools/bin/uv'
    subprocess.run([uv,'venv','--python','/usr/bin/python3.12',work/'venv'],check=True)
    py = work/'venv/bin/python'
    site = work/'venv/lib/python3.12/site-packages'
    for name,target in expected['shared_cuda_library_links'].items():
        if not Path(target).exists():
            raise FileNotFoundError(target)
        (site/name).symlink_to(target)
    (site/'existing_runtime.pth').write_text(''.join(str(artifacts/p)+'\n' for p in expected['shared_python_packages']))
    for group, entries in expected['packages'].items():
        command = [uv,'pip','install','--python',py,'--no-cache','--no-deps']
        if group!='venv':
            command.extend(['--target',work/group])
        command.extend(k+'=='+v['version'] for k,v in entries.items())
        subprocess.run(command,check=True)
    if snapshot(work) != expected:
        raise RuntimeError('The installed package metadata differs from the recorded native runtime.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['record','verify','rebuild','run'])
    p.add_argument('directory',type=Path)
    p.add_argument('command',nargs=argparse.REMAINDER)
    args=p.parse_args()
    work=args.directory.resolve()
    if args.action=='record':
        contents=snapshot(work)
        if lock.is_file() and contents!=json.loads(lock.read_bytes()):
            raise FileExistsError('Retain the existing runtime lock and record the new revision separately.')
        lock.write_text(json.dumps(contents,indent=2,sort_keys=True)+'\n')
    elif args.action=='rebuild':
        rebuild(work)
    elif args.action=='verify':
        assert snapshot(work)==json.loads(lock.read_bytes())
    else:
        assert args.command
        py=str(work/'venv/bin/python')
        os.execve(py,[py,*args.command],serving_environment(work))
