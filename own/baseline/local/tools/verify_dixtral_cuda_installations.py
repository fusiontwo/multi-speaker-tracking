"""Check the two installed CUDA runtimes against the release wheel receipts and binary RECORD hashes."""
import base64
import csv
import json
import os
from pathlib import Path

from dixtral_asr_runs import base, root, sha


def verify():
    lock_path = base / 'locks/dixtral-torch210-cuda.json'
    lock = json.loads(lock_path.read_bytes())
    paths = {}
    installations = {}
    for role, suffix, original in [('A', '', 'dixtral-gpu'), ('B', '-independent', 'dixtral-independent')]:
        work = Path('/dev/shm') / f'dixtral-torch210-{os.getuid()}{suffix}'
        packages = work / 'venv/lib/python3.12/site-packages'
        runtime = json.loads((work / 'runtime.json').read_bytes())
        assert runtime['torch'] == runtime['torchaudio'] == '2.10.0+cu128'
        assert runtime['cuda'] == '12.8' and runtime['python'] == str(work / 'venv/bin/python')
        for name, wheel in lock['wheels'].items():
            assert json.loads((work / f'{name}-installed.json').read_bytes()) == wheel
        binaries = {}
        for name, library in [('torch', 'libtorch_cuda.so'), ('torchaudio', 'libtorchaudio.so')]:
            member = f'{name}/lib/{library}'
            path = packages / member
            assert path.resolve().is_relative_to(packages)
            record, = packages.glob(f'{name}-2.10.0+cu128.dist-info/RECORD')
            with record.open() as stream:
                row, = (r for r in csv.reader(stream) if r[0] == member)
            checksum = sha(path)
            expected = base64.urlsafe_b64encode(bytes.fromhex(checksum)).decode().rstrip('=')
            assert row[1] == 'sha256=' + expected and int(row[2]) == path.stat().st_size
            binaries[member] = dict(bytes=int(row[2]), sha256=checksum)
            paths[role, member] = path
        for package in ('transformers', 'mistral_common'):
            linked = (packages / package).resolve(strict=True)
            assert linked.is_relative_to(root / 'env' / original)
            paths[role, package] = linked
        installations[role] = dict(python=runtime['python'], runtime=runtime,
                                   runtime_sha256=sha(work / 'runtime.json'), binaries=binaries,
                                   base_environment=str(root / 'env' / original))
    assert installations['A']['binaries'] == installations['B']['binaries']
    for role, member in paths:
        if role == 'A':
            assert not paths['A', member].samefile(paths['B', member])
    report = dict(wheel_lock_sha256=sha(lock_path), verified_wheels=list(lock['wheels']),
                  separate_installations=True, installations=installations)
    out = base / 'evidence/inputs/dixtral-cuda-paired-installations.json'
    if out.exists():
        assert json.loads(out.read_bytes()) == report
    else:
        with out.open('x') as stream:
            stream.write(json.dumps(report, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    verify()
