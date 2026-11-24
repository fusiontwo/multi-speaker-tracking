"""Read official ZIP central directories over HTTP and fetch only NAO tasks 1/2.

Original archive members are copied without changing samples or metadata. Each
member's ZIP CRC and local SHA256 are verified; partial downloads cannot verify
the MD5 of the complete Zenodo archive. Nothing in the four user datasets is edited.
"""
from __future__ import annotations
import argparse, hashlib, io, json, re, time, zipfile
from pathlib import Path, PurePosixPath
import requests
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]


class RangeReader(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self.session = requests.Session()
        self.cache = []
        self.requests = []

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos if whence == 1 else self.size) + offset
        if self.pos < 0: raise ValueError('negative seek')
        return self.pos

    def fetch(self, start, stop):
        if not 0 <= start < stop <= self.size: raise ValueError((start, stop))
        # Zenodo occasionally closes large partial responses mid-transfer.
        block_size = 2 * 1024 * 1024
        if stop - start > block_size:
            return b''.join(self.fetch(i, min(i+block_size,stop)) for i in range(start,stop,block_size))
        for attempt in range(5):
            begin = time.perf_counter()
            # Distinct query keys avoid intermediary caches reusing another Range.
            separator = '&' if '?' in self.url else '?'
            try:
                response = self.session.get(self.url + separator + f'byte_range={start}-{stop-1}',
                    headers={'Range': f'bytes={start}-{stop-1}', 'Accept-Encoding': 'identity'}, timeout=120)
            except requests.RequestException:
                if attempt == 4: raise
                time.sleep(2**attempt)
                continue
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(30, 2 ** (attempt + 1))); continue
            response.raise_for_status()
            expected = f'bytes {start}-{stop-1}/{self.size}'
            if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                raise RuntimeError(f'Incorrect range response: {response.status_code}, {response.headers}')
            if len(response.content) != stop - start: raise IOError('truncated range')
            self.requests.append(dict(start=start, stop=stop, bytes=len(response.content),
                seconds=time.perf_counter()-begin, status=206))
            return response.content
        raise IOError(f'HTTP request failed after retries: {start}:{stop}')

    def preload(self, start, stop):
        self.cache = [(start, self.fetch(start, stop))]

    def read(self, size=-1):
        if size < 0: size = self.size - self.pos
        if size == 0 or self.pos >= self.size: return b''
        stop = min(self.size, self.pos + size)
        for begin, data in self.cache:
            if begin <= self.pos and stop <= begin + len(data):
                result = data[self.pos-begin:stop-begin]; self.pos = stop; return result
        # Small header reads share one bounded prefetch; large members preload below.
        end = min(self.size, max(stop, self.pos + 65536))
        self.preload(self.pos, end)
        return self.read(size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data_external/locata')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--splits', choices=('dev', 'eval'), nargs='+', default=['dev','eval'])
    parser.add_argument('--tasks', type=int, choices=range(1,7), nargs='+', default=[1,2])
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ROOT/'docs/sources/phasecoder_localization/3630471.json').read_text())
    audit = []
    for split in args.splits:
        entry = next(x for x in meta['files'] if x['key'] == split + '.zip')
        url = f'https://zenodo.org/records/3630471/files/{split}.zip?download=1'
        reader = RangeReader(url, entry['size'])
        with zipfile.ZipFile(reader) as archive:
            members = archive.infolist()
            selected = [x for x in members if not x.is_dir() and
                any(f'/task{t}/' in '/'+x.filename for t in args.tasks) and '/benchmark2/' in x.filename]
            listing = [dict(name=x.filename, bytes=x.file_size, compressed_bytes=x.compress_size,
                crc32=f'{x.CRC:08x}', header_offset=x.header_offset) for x in members]
            (out/f'{split}_archive_listing.json').write_text(json.dumps(listing, indent=2))
            print(json.dumps(dict(split=split, selected=len(selected),
                compressed_bytes=sum(x.compress_size for x in selected),
                uncompressed_bytes=sum(x.file_size for x in selected),
                examples=[x.filename for x in selected[:8]])), flush=True)
            downloaded = []
            if args.download:
                group_ranges = {}
                for item in selected:
                    key = str(PurePosixPath(item.filename).parent)
                    start, stop = group_ranges.get(key, (reader.size, 0))
                    group_ranges[key] = (min(start, item.header_offset),
                        max(stop, item.header_offset + item.compress_size + 131102))
                current_group = None
                def fetch_group(bounds):
                    remote = RangeReader(url, entry['size'])
                    start, stop = bounds
                    if stop - start > 256 * 1024**2: raise ValueError('unexpectedly large group range')
                    content = remote.fetch(start, min(remote.size, stop))
                    return start, content, remote.requests
                # Four independent HTTP requests at most; each archive's selected
                # compressed payload is <256 MiB. Extraction remains sequential.
                pool = ThreadPoolExecutor(max_workers=4)
                futures = {key:pool.submit(fetch_group,bounds) for key,bounds in group_ranges.items()
                    if any(str(PurePosixPath(x.filename).parent)==key and not out.joinpath(*PurePosixPath(x.filename).parts).exists()
                        for x in selected)}
                for member in selected:
                    relative = PurePosixPath(member.filename)
                    if relative.is_absolute() or '..' in relative.parts: raise ValueError('unsafe ZIP path')
                    target = out.joinpath(*relative.parts)
                    if target.exists():
                        content = target.read_bytes()
                        import zlib
                        if len(content) != member.file_size or zlib.crc32(content) != member.CRC:
                            raise IOError(f'existing file integrity error: {target}')
                    else:
                        # Entries of each recording/array are contiguous in these official
                        # archives. One request per recording avoids hundreds of RTTs.
                        group = str(relative.parent)
                        if group != current_group:
                            start, data, requests_log = futures.pop(group).result()
                            reader.cache = [(start,data)]; reader.requests.extend(requests_log); current_group = group
                        content = archive.read(member)  # zipfile checks decompressed CRC
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(content)
                    downloaded.append(dict(path=str(target), archive_member=member.filename,
                        bytes=len(content), crc32=f'{member.CRC:08x}', sha256=hashlib.sha256(content).hexdigest()))
                    print(f'{split}: {len(downloaded)}/{len(selected)} {member.filename}', flush=True)
                pool.shutdown(wait=True)
            audit.append(dict(split=split, url=url, zenodo_record=3630471,
                archive_size=entry['size'], published_archive_checksum=entry['checksum'],
                full_archive_checksum_verified=False, integrity='selected members ZIP CRC32 + local SHA256',
                members=downloaded, requests=reader.requests))
            (out/'acquisition.json').write_text(json.dumps(audit, indent=2))


if __name__ == '__main__': main()
