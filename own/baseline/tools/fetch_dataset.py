"""Materialize selected, pinned evaluation files, checking Git/LFS before use."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
from urllib.parse import quote

import requests
from fetch_hub import BASE, verify


def acquire(item):
    name = item['rfilename']
    entry = dict(bytes=item['size'], blob=item['blobId'])
    if 'lfs' in item:
        entry['sha256'] = item['lfs']['sha256']
    dest = args.output / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        digest = verify(dest, entry)
    elif args.local and (args.local/name).is_file():
        src = (args.local/name).resolve()
        digest = verify(src, entry)
        dest.symlink_to(src)
    else:
        temp = dest.with_suffix(dest.suffix+'.partial')
        url = f"https://huggingface.co/datasets/{release['id']}/resolve/{release['sha']}/{quote(name)}"
        with requests.get(url, stream=True, timeout=(15,120)) as response:
            response.raise_for_status()
            with temp.open('wb') as out:
                for chunk in response.iter_content(1 << 20):
                    out.write(chunk)
        digest = verify(temp, entry)
        temp.replace(dest)
    print(digest, name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('lock',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--local',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    release=json.loads(args.lock.read_text())
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(acquire,release['files']))
