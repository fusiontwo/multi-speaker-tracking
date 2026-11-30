"""Parallel range download of the holdout members listed in .artifacts/outputs/phasecoder-research-20261130/inventory.json
(official LOCATA eval.zip on Zenodo). Helper of recipes/phasecoder_research_20261130.py: the runner's own `fetch` reads one
member per HTTP request and Zenodo serves about 0.3 MB/s per connection, so this helper fetches the same members with
several connections, checks each against the CRC-32 of the zip directory, and writes them to the same place. The runner's
`fetch` (run afterwards) finds the files present and writes fetched.json with their SHA-256. Read-only HTTP GETs only.
  python -I -B recipes/phasecoder_research_fetch.py [workers]
"""
import binascii
import concurrent.futures as cf
import json
from pathlib import Path
import struct
import sys
import time
import urllib.request
import zlib

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
OUT = (PKG / '.artifacts').resolve() / 'outputs/phasecoder-research-20261130'
URL = 'https://zenodo.org/records/3630471/files/eval.zip'
UA = 'research-client (read-only)'


def get(start, length, attempts=10):
    """One range; an interrupted transfer (IncompleteRead, reset, timeout, HTTP 429) is retried from the start after a
    growing pause (15 s, 30 s, ... up to 120 s), up to 10 times."""
    for i in range(attempts):
        try:
            req = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{start + length - 1}', 'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=600) as r:
                assert r.status == 206
                data = r.read()
            assert len(data) == length
            return data
        except Exception as e:  # noqa: BLE001
            print('retry', start, length, i, repr(e)[:120], flush=True)
            time.sleep(min(120, 15 * (i + 1)))
    raise RuntimeError(f'range {start}+{length} failed {attempts} times')


def fetch(m):
    dest = OUT / 'locata-eval-holdout' / m['name']
    if dest.exists():
        return m['name'], 'present'
    head = get(m['offset'], 30)
    sig, _, _, method, _, _, _, _, _, nlen, xlen = struct.unpack('<IHHHHHIIIHH', head)
    assert sig == 0x04034b50
    data = get(m['offset'] + 30 + nlen + xlen, m['compressed'])
    if method == 8:
        data = zlib.decompress(data, -15)
    else:
        assert method == 0
    assert len(data) == m['size'] and f'{binascii.crc32(data) & 0xffffffff:08x}' == m['crc32'], m['name']
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + '.part')
    tmp.write_bytes(data)
    tmp.rename(dest)
    return m['name'], len(data)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    inv = json.loads((OUT / 'inventory.json').read_text())
    members = sorted(inv['members'], key=lambda m: -m['compressed'])
    with cf.ThreadPoolExecutor(workers) as ex:
        for fut in cf.as_completed([ex.submit(fetch, m) for m in members]):
            name, res = fut.result()
            print(name, res, flush=True)


if __name__ == '__main__':
    main()
