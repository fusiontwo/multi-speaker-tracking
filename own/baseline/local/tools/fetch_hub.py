"""Fetch a pinned Hub release. Verify each Git object or LFS digest before publication."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import requests

BASE = Path(__file__).resolve().parents[1]
LOCK = json.loads((BASE / 'locks/hub.json').read_text())


def verify(path, entry):
    if path.stat().st_size != entry['bytes']:
        raise ValueError('wrong size')
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {entry['bytes']}\0".encode())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            sha.update(block)
            if 'sha256' not in entry:
                blob.update(block)
    if 'sha256' in entry:
        ok = sha.hexdigest() == entry['sha256']
    else:
        ok = blob.hexdigest() == entry['blob']
    if not ok:
        raise ValueError('digest mismatch')
    return sha.hexdigest()


def fetch(root, model, name, token):
    spec = LOCK[model]
    entry = spec['files'][name]
    path = root / model / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return verify(path, entry)
    url = f"https://huggingface.co/{spec['id']}/resolve/{spec['revision']}/{quote(name)}"
    headers = {'Authorization': 'Bearer ' + token} if token else {}
    temp = path.with_name(path.name + '.partial')
    for attempt in range(4):
        try:
            offset = temp.stat().st_size if temp.exists() else 0
            if offset >= entry['bytes']:
                temp.unlink()
                offset = 0
            request_headers = {**headers, **({'Range': f'bytes={offset}-'} if offset else {})}
            with requests.get(url, headers=request_headers, params={'download':'true','offset':offset},
                              stream=True, timeout=(15, 90)) as response:
                if not response.ok:
                    raise RuntimeError(f'HTTP {response.status_code}')
                if response.status_code == 206:
                    expected = f"bytes {offset}-{entry['bytes']-1}/{entry['bytes']}"
                    if response.headers.get('Content-Range') != expected:
                        raise ValueError('unexpected range')
                with temp.open('ab' if offset and response.status_code == 206 else 'wb') as out:
                    for block in response.iter_content(1 << 20):
                        out.write(block)
            digest = verify(temp, entry)
            temp.replace(path)
            return digest
        except (OSError, ValueError, RuntimeError, requests.RequestException) as e:
            # Signed storage URLs may carry credentials. Only log the exception type.
            print(model, name, 'attempt', attempt + 1, type(e).__name__, flush=True)
            if attempt == 3:
                raise RuntimeError(f'{model}/{name} download or verification failed') from None
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('models', nargs='+', choices=LOCK)
    parser.add_argument('--root', type=Path, default=BASE / '.artifacts/models')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    token_file = Path(os.getenv('HF_HOME', Path.home() / '.cache/huggingface')) / 'token'
    token = os.getenv('HF_TOKEN') or (token_file.read_text().strip() if token_file.is_file() else '')
    failed = False
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        work = {pool.submit(fetch, args.root, m, n, token): (m,n) for m in args.models for n in LOCK[m]['files']}
        for job in concurrent.futures.as_completed(work):
            try:
                print(*work[job], job.result(), flush=True)
            except RuntimeError as error:
                failed = True
                print(error, flush=True)
    raise SystemExit(int(failed))


if __name__ == '__main__':
    main()
