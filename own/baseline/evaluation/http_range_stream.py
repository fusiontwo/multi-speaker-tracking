"""Bounded parallel HTTP range retrieval exposed as an ordered read stream."""
from concurrent.futures import ThreadPoolExecutor
import re
import time
import requests
from urllib3.exceptions import HTTPError as TransportError


class RangeStream:
    def __init__(self, url, connections=8, chunk_bytes=8*1024**2, attempts=5):
        if attempts < 1:
            raise ValueError("At least one request attempt is required")
        self.attempts = attempts
        self.url, self.chunk_bytes, self.connections = url, chunk_bytes, connections
        with requests.get(url, headers={'Range':'bytes=0-0', 'Accept-Encoding':'identity'},
                          stream=True, timeout=(30, 90)) as probe:
            probe.raise_for_status()
            match = re.fullmatch(r'bytes 0-0/(\d+)', probe.headers.get('Content-Range', ''))
            if probe.status_code != 206 or match is None or len(probe.raw.read(2)) != 1:
                raise ValueError('Server must support validated HTTP byte ranges')
            tag = probe.headers.get('ETag', '')
            self.etag = tag if tag.startswith('"') and tag.endswith('"') else None
        self.length = int(match.group(1)); self.position = 0
        self.count = (self.length+chunk_bytes-1)//chunk_bytes
        self.pool = ThreadPoolExecutor(connections)
        self.pending = {}; self.current = b''; self.offset = 0; self.chunk = 0
        for index in range(min(connections,self.count)):
            self.pending[index] = self.pool.submit(self.fetch, index)

    def fetch(self, index):
        first = index*self.chunk_bytes; last = min(self.length, first+self.chunk_bytes)-1
        expected = f'bytes {first}-{last}/{self.length}'
        for attempt in range(self.attempts):
            try:
                headers = {'Range':f'bytes={first}-{last}', 'Accept-Encoding':'identity'}
                if self.etag:
                    headers['If-Match'] = self.etag
                with requests.get(self.url, headers=headers, stream=True, timeout=(30, 90)) as response:
                    response.raise_for_status()
                    if (response.status_code != 206 or response.headers.get('Content-Range') != expected
                            or (self.etag and response.headers.get('ETag', self.etag) != self.etag)):
                        raise ValueError('Unexpected range or object version; refusing corrupt or full-file response')
                    data = response.raw.read(last-first+2)
                if len(data) != last-first+1:
                    raise ValueError('Truncated range')
                return data
            except (requests.RequestException, TransportError, OSError, ValueError):
                if attempt + 1 == self.attempts: raise
                time.sleep(min(2**attempt, 30))

    def read(self, n):
        if n < 0: raise ValueError('Bounded reads required')
        parts = []; remaining = min(n, self.length-self.position)
        while remaining:
            if self.offset == len(self.current):
                self.current = self.pending.pop(self.chunk).result(); self.offset = 0
                next_chunk = self.chunk+self.connections
                if next_chunk < self.count: self.pending[next_chunk] = self.pool.submit(self.fetch, next_chunk)
                self.chunk += 1
            take = min(remaining,len(self.current)-self.offset)
            parts.append(self.current[self.offset:self.offset+take])
            self.offset += take; self.position += take; remaining -= take
        return b''.join(parts)

    def __enter__(self): return self
    def __exit__(self, *args): self.pool.shutdown(wait=True, cancel_futures=True)
