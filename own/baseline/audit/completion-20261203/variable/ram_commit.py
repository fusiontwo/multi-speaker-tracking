"""Verify complete scores and retain bounded RAM-only waves after disk space recovers."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
OUT = (HERE.parents[2]/'.artifacts/outputs/spatex-ditd-fp32-b-20261203').resolve()
FLOOR = 43_200_000_000
SUBSETS = {'9ch_unmatch':9, '10ch_unmatch':10}


def read(path):
    return json.loads(path.read_bytes())


def install(dest, data):
    with tempfile.NamedTemporaryFile(dir=dest.parent) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        try:
            os.link(f.name,dest)
        except FileExistsError:
            return False
    return True


def persist_scores(stage):
    scripts = stage/'scripts'
    result = read(scripts/'fp32-B-result.json')
    content = (scripts/'fp32-B-scenes.csv').read_bytes()
    assert result['per_scene_sha256'] == hashlib.sha256(content).hexdigest()
    rows = list(csv.DictReader(content.decode().splitlines()))
    expected = {(subset,f'{i:06}') for subset in SUBSETS for i in range(500)}
    assert len(rows) == result['n'] == 1000 and {(r['subset'],r['scene']) for r in rows} == expected
    assert result['strict_promotion'] is False
    for name in ('fp32-B-scenes.csv','fp32-B-result.json'):
        source = (scripts/name).read_bytes()
        if not install(HERE/name,source):
            assert (HERE/name).read_bytes() == source


def archive(stage):
    import numpy as np
    original = 'spatex-variable-fp32-b-1203'
    supplement = 'spatex-variable-ram-b-1203'
    def state(unit, prop):
        return subprocess.check_output(['systemctl','--user','show',unit,'-p',prop,'--value'],text=True).strip()
    while True:
        done = state(supplement,'ActiveState') not in ('active','activating','reloading')
        if not done and state(original,'FreezerState') == 'running' and state(original,'ActiveState') == 'active':
            # Only the supplemental reader stops. Preserve every completed RAM scene.
            subprocess.run(['systemctl','--user','stop',supplement],check=True)
            done = True
        if shutil.disk_usage(OUT).free < FLOOR + 2**20:
            time.sleep(20)
            continue
        count = 0
        for subset,n in SUBSETS.items():
            for receipt in sorted((stage/'waves'/subset).glob('*.json')):
                if receipt.is_symlink():
                    continue
                if shutil.disk_usage(OUT).free < FLOOR + 2**20:
                    break
                result = read(receipt)
                raw = receipt.with_suffix('.npy')
                target = OUT/subset/raw.name
                actual = read(stage/'scripts/storage-binding.json')
                assert result['storage_adapter_sha256'] == actual['changed_source_sha256']
                assert result['identity'] == read(OUT/subset/'000000.json')['identity']
                assert result['scene'] == receipt.stem and result['subset'] == subset
                a = np.load(raw,mmap_mode='r',allow_pickle=False)
                assert a.shape == (16000,n) and hashlib.sha256(a.tobytes()).hexdigest() == result['wave_sha256']
                if not target.exists():
                    install(target,raw.read_bytes())
                assert target.read_bytes() == raw.read_bytes()
                dest = target.with_suffix('.json')
                if not install(dest,receipt.read_bytes()):
                    stored = read(dest)
                    assert all(stored[k] == v for k,v in result.items() if k not in ('seconds','storage_adapter_sha256'))
                count += 1
        if done and count == sum(1 for p in (stage/'waves').glob('*/*.json') if not p.is_symlink()):
            return
        time.sleep(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',type=Path)
    parser.add_argument('--verified',action='store_true')
    args = parser.parse_args()
    assert args.stage.parent == Path('/dev/shm') and args.stage.stat().st_uid == os.getuid()
    if args.verified:
        persist_scores(args.stage)
    else:
        archive(args.stage)
