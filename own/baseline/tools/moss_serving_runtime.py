"""Record or reconstruct the local native MOSS serving diagnostic installation."""
import argparse
import base64
import csv
import fcntl
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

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


def pending(directory, expected):
    installed = inventory(directory)
    for name, entry in installed.items():
        if expected.get(name) != entry:
            raise ValueError(f'Unexpected distribution or metadata for {name} in {directory}')
    missing = set(expected) - installed.keys()
    for info in directory.glob('*.dist-info'):
        if info.is_symlink():
            continue
        name = md.PathDistribution(info).metadata['Name']
        record = info/'RECORD'
        if not record.is_file():
            missing.add(name)
            continue
        with record.open(newline='') as stream:
            for rel, signature, size in csv.reader(stream):
                path = directory/rel
                if not path.is_file() or (size and path.stat().st_size != int(size)):
                    missing.add(name)
                    break
                if signature:
                    algo, expected_hash = signature.split('=', 1)
                    with path.open('rb') as data:
                        actual_hash = hashlib.file_digest(data, algo).digest()
                    if base64.urlsafe_b64encode(actual_hash).rstrip(b'=').decode('ascii') != expected_hash:
                        missing.add(name)
                        break
    return [name+'=='+entry['version'] for name, entry in expected.items() if name in missing]


def install(work, requirements, target=None):
    if not requirements:
        return
    with tempfile.TemporaryDirectory(dir=work, prefix='wheel-stage-') as staging:
        cmd = [artifacts/'tools/bin/uv', 'pip', 'install', '--python', work/'venv/bin/python',
               '--no-cache', '--no-deps', '--reinstall', '--link-mode', 'hardlink']
        if target is not None:
            cmd.extend(['--target', target])
        # Both uv's ephemeral wheel cache and build-isolation scratch belong to this filesystem.
        subprocess.run([*cmd, *requirements], env=dict(os.environ, TMPDIR=staging), check=True)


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


cutlass_packages=('nvidia-cutlass-dsl','nvidia-cutlass-dsl-libs-base','nvidia-cutlass-dsl-libs-core',
                  'nvidia-cutlass-dsl-libs-cu12','nvidia-cutlass-dsl-libs-cu13')
cutlass_lock=base/'locks/moss-native-cutlass.json'


def cutlass_files(work):
    directory=work/'cutlass-runtime'
    info=inventory(directory)
    assert set(info)==set(cutlass_packages) and all(v['version']=='4.8.0' for v in info.values())
    metadata=next(directory.glob('nvidia_cutlass_dsl-*.dist-info'))
    pth=directory/'nvidia_cutlass_dsl_packages.pth'
    lines=(metadata/'METADATA').read_text().splitlines()
    assert 'Requires-Dist: nvidia-cutlass-dsl-libs-base==4.8.0' in lines
    assert pth.read_text().strip()=="import sys, os, nvidia_cutlass_dsl; sys.path.insert(0, os.path.join(nvidia_cutlass_dsl.__path__[0], 'dsl_packages'))"
    impl=directory/'nvidia_cutlass_dsl/dsl_packages/cutlass'
    assert (impl/'__init__.py').is_file() and (impl/'cute/__init__.py').is_file()
    return dict(packages=info,pth_sha256=digest(pth),cutlass_sha256=digest(impl/'__init__.py'),
                cute_sha256=digest(impl/'cute/__init__.py'),base_runtime_lock_sha256=digest(lock))


def install_cutlass(work):
    serving_environment(work)
    directory=work/'cutlass-runtime'
    expected=json.loads(cutlass_lock.read_bytes())['packages']
    install(work, pending(directory, expected), directory)
    assert cutlass_files(work)==json.loads(cutlass_lock.read_bytes())


ninja_lock = base/'locks/moss-native-ninja.json'


def verify_ninja(work):
    recorded=json.loads(ninja_lock.read_bytes())
    folder=work/'native-build-tools'
    executable=folder/'bin/ninja'
    metadata,=(work/'venv/lib/python3.12/site-packages').glob('flashinfer_python-*.dist-info/METADATA')
    assert digest(metadata)==recorded['required_by_sha256'] and 'Requires-Dist: ninja' in metadata.read_text().splitlines()
    assert inventory(folder)==recorded['packages'] and digest(executable)==recorded['binary_sha256']
    assert subprocess.check_output([executable,'--version'],text=True).strip()==recorded['version']
    return executable


def install_ninja(work):
    dest = work/'native-build-tools'
    install(work, pending(dest, json.loads(ninja_lock.read_bytes())['packages']), dest)
    verify_ninja(work)


def serving_environment(work, with_cutlass=False, with_ninja=False):
    assert snapshot(work)==json.loads(lock.read_bytes())
    paths=[checkout,*[work/g for g in groups]]
    if with_cutlass:
        assert cutlass_files(work)==json.loads(cutlass_lock.read_bytes())
        # Python does not process a wheel's .pth when it is outside a site-packages directory.
        package_dir=work/'cutlass-runtime'
        paths[:0]=[package_dir/'nvidia_cutlass_dsl/dsl_packages',package_dir]
    search_path='/usr/local/cuda/bin:'+os.environ['PATH']
    if with_ninja:
        search_path=str(verify_ninja(work).parent)+':'+search_path
    return dict(os.environ, PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', CUDA_HOME='/usr/local/cuda',
                PATH=search_path, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                PYTHONPATH=os.pathsep.join(map(str,paths)))


def rebuild(work):
    expected = json.loads(lock.read_bytes())
    py = work/'venv/bin/python'
    if not (work/'venv').exists():
        subprocess.run([artifacts/'tools/bin/uv','venv','--python','/usr/bin/python3.12',work/'venv'],check=True)
    if subprocess.check_output([py, '--version'],text=True).strip() != expected['python_version']:
        raise ValueError(f'Interpreter version differs from runtime lock in {work}')
    site = work/'venv/lib/python3.12/site-packages'
    for name,target in expected['shared_cuda_library_links'].items():
        if not Path(target).exists():
            raise FileNotFoundError(target)
        link = site/name
        if link.is_symlink():
            if link.resolve() != Path(target):
                raise ValueError(f'CUDA library link changed: {link}')
        else:
            link.symlink_to(target)
    pth = site/'existing_runtime.pth'
    overlays = ''.join(str(artifacts/p)+'\n' for p in expected['shared_python_packages'])
    if pth.exists() and pth.read_text() != overlays:
        raise ValueError(f'Shared libraries differ from runtime lock in {pth}')
    if not pth.exists():
        pth.write_text(overlays)
    for group, entries in expected['packages'].items():
        dest = site if group == 'venv' else work/group
        requirements = pending(dest, entries)
        print(f'{group}: {len(entries)-len(requirements)}/{len(entries)} locked distributions verified', flush=True)
        install(work, requirements, None if group == 'venv' else dest)
        if pending(dest, entries):
            raise RuntimeError(f'Incomplete distribution files after installation in {dest}')
    if snapshot(work) != expected:
        raise RuntimeError('The installed package metadata differs from the recorded native runtime.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['record','verify','rebuild','run','install-cutlass','run-cutlass','install-ninja','run-native-build'])
    p.add_argument('directory',type=Path)
    p.add_argument('command',nargs=argparse.REMAINDER)
    args=p.parse_args()
    work=args.directory.resolve()
    if args.action=='record':
        contents=snapshot(work)
        if lock.is_file() and contents!=json.loads(lock.read_bytes()):
            raise FileExistsError('Retain the existing runtime lock and record the new revision separately.')
        lock.write_text(json.dumps(contents,indent=2,sort_keys=True)+'\n')
    elif args.action in ('rebuild', 'install-cutlass', 'install-ninja'):
        work.mkdir(parents=True, exist_ok=True)
        with (work/'.install.lock').open('a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            {'rebuild': rebuild, 'install-cutlass': install_cutlass, 'install-ninja': install_ninja}[args.action](work)
    elif args.action=='verify':
        assert snapshot(work)==json.loads(lock.read_bytes())
    else:
        assert args.command
        py=str(work/'venv/bin/python')
        os.execve(py,[py,*args.command],serving_environment(work,with_cutlass=args.action in ('run-cutlass','run-native-build'),with_ninja=args.action=='run-native-build'))
