"""Fill missing members of the registered optimizer epoch using the existing content-verified transport."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from baselines.spatialnet.verified_source import VerifiedSpeech
from evaluation.io import digest
from experiments.spatialnet_epoch_inputs import CACHE, DATA, OUT, room
from scripts.serial_experiments import save


def main():
    plan = json.loads((OUT/'plan.json').read_text())
    if digest(OUT/'files.json') != plan['files_sha256']:
        raise ValueError('Epoch sampler plan changed')
    wanted = json.loads((OUT/'files.json').read_text())
    original = json.loads((DATA/'librispeech_inventory.json').read_text())
    target = DATA/'audio_cache/train'
    rows = [r for r in original['rows'] if r['id'] in wanted and not (target/(r['id']+'.flac')).is_file()]
    if any(r['role'] != 'train' for r in rows):
        raise ValueError('Non-training source requested')
    hashes = {k:(v['sha256'],v['bytes']) for k,v in wanted.items()}
    source = VerifiedSpeech(rows, original['repository'], original['revision'], hashes)
    def fill(i):
        k = rows[i]['id']
        if not room():
            raise RuntimeError('Insufficient volatile working space')
        data = source.fetch(i)
        if (hashlib.sha256(data).hexdigest(),len(data)) != hashes[k]:
            raise ValueError(k)
        local = CACHE/(k+'.flac')
        tmp = local.with_suffix('.prefetch')
        tmp.write_bytes(data)
        tmp.replace(local)
        link = target/local.name
        if not link.exists():
            if link.is_symlink():
                raise ValueError(f'Conflicting cache link {link}')
            link.symlink_to(local)
        if digest(link) != hashes[k][0]:
            raise ValueError(k)
        return k
    with ThreadPoolExecutor(3) as pool:
        for i,k in enumerate(pool.map(fill,range(len(rows))),1):
            if i % 20 == 0:
                print(i,len(rows),k,flush=True)
    # Validate the entire plan including bytes staged before this continuation.
    for k,(sha,n) in hashes.items():
        path=target/(k+'.flac')
        if path.stat().st_size != n or digest(path) != sha:
            raise ValueError(k)
    save(OUT/'verified_members.json',dict(files=len(wanted),bytes=sum(n for sha,n in hashes.values()),
        plan_sha256=digest(OUT/'plan.json'),manifest_sha256=digest(OUT/'files.json'),code_sha256=digest(__file__),
        scope='Each FLAC selected by the existing first-epoch sampler matches the registered original OpenSLR member bytes.'))

if __name__=='__main__':
    main()
