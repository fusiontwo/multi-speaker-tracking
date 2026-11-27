"""Materialize selected, pinned evaluation files, checking Git/LFS before use."""
import argparse
import concurrent.futures
import fcntl
import json
from pathlib import Path
import time
from urllib.parse import quote

import requests
from fetch_hub import verify


def transfer(dest,url,entry):
    partial=dest.with_suffix(dest.suffix+'.partial')
    for attempt in range(8):
        if partial.is_file() and partial.stat().st_size>=entry['bytes']:
            try:
                digest=verify(partial,entry)
            except ValueError:
                partial.rename(partial.with_name(partial.name+f'.invalid-{time.time_ns()}'))
            else:
                partial.replace(dest)
                return digest
        offset=partial.stat().st_size if partial.is_file() else 0
        headers={'Accept-Encoding':'identity'}
        if offset:
            headers['Range']=f'bytes={offset}-'
        try:
            with requests.get(url,headers=headers,params={'download':'true','offset':offset},
                              stream=True,timeout=(15,90)) as response:
                response.raise_for_status()
                if response.status_code==206:
                    if response.headers.get('Content-Range')!=f"bytes {offset}-{entry['bytes']-1}/{entry['bytes']}":
                        raise ValueError('Unexpected partial response')
                elif response.status_code!=200:
                    raise ValueError('Unexpected response')
                with partial.open('ab' if response.status_code==206 else 'wb') as out:
                    for chunk in response.iter_content(1<<16):
                        out.write(chunk)
            if partial.stat().st_size!=entry['bytes']:
                raise OSError('Incomplete transfer')
            digest=verify(partial,entry)
            partial.replace(dest)
            return digest
        except (requests.RequestException,OSError,ValueError) as error:
            print(dest.name,'attempt',attempt+1,type(error).__name__,'retained',
                  partial.stat().st_size if partial.exists() else 0,flush=True)
            if isinstance(error,requests.HTTPError) and error.response is not None and error.response.status_code in (401,404):
                raise RuntimeError(f'{dest.name} HTTP {error.response.status_code}') from None
            if attempt==7:
                raise RuntimeError(f'{dest.name} transfer or verification failed') from None
            time.sleep(min(30,2**attempt))


def acquire(item):
    name = item['rfilename']
    entry = dict(bytes=item['size'], blob=item['blobId'])
    if 'lfs' in item:
        entry['sha256'] = item['lfs']['sha256']
    source_name=Path(name).relative_to(args.local_strip_prefix) if args.local_strip_prefix else Path(name)
    dest = args.output / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(dest.suffix+'.transfer.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if dest.exists():
            digest = verify(dest, entry)
        elif args.local and (args.local/source_name).is_file():
            src = (args.local/source_name).resolve()
            digest = verify(src, entry)
            dest.symlink_to(src)
        else:
            url = f"https://huggingface.co/datasets/{release['id']}/resolve/{release['sha']}/{quote(name)}"
            digest=transfer(dest,url,entry)
    print(digest, name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('lock',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--local',type=Path)
    parser.add_argument('--local-strip-prefix',help='Remove this directory prefix only when locating a raw input in the local source.')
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
