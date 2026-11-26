"""Materialize selected, pinned evaluation files, checking Git/LFS before use."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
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
        url = f"https://huggingface.co/datasets/{release['id']}/resolve/{release['sha']}/{quote(name)}"
        with requests.get(url, stream=True, timeout=(15,120)) as response:
            response.raise_for_status()
            with NamedTemporaryFile(dir=dest.parent, prefix=dest.name+'.', suffix='.partial', delete=False) as out:
                temp = Path(out.name)
                try:
                    for chunk in response.iter_content(1 << 20):
                        out.write(chunk)
                    out.flush()
                    digest = verify(temp, entry)
                    temp.replace(dest)
                finally:
                    temp.unlink(missing_ok=True)
    print(digest, name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('lock',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--local',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--only',action='append',help='Restore a named member from the same pinned release.')
    args = parser.parse_args()
    release=json.loads(args.lock.read_text())
    members=release['files']
    if args.only:
        members=[item for item in members if item['rfilename'] in args.only]
        if {item['rfilename'] for item in members}!=set(args.only):
            parser.error('Unknown member in --only')
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(acquire,members))
