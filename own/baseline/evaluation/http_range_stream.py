"""Bounded parallel HTTP range retrieval exposed as an ordered read stream."""
from concurrent.futures import ThreadPoolExecutor
import re
import time
import requests


class RangeStream:
    def __init__(self, url, connections=8, chunk_bytes=8*1024**2):
        self.url, self.chunk_bytes, self.connections = url, chunk_bytes, connections
        probe = requests.get(url, headers={'Range':'bytes=0-0'}, timeout=(30, 90))
        probe.raise_for_status()
        match = re.fullmatch(r'bytes 0-0/(\d+)', probe.headers.get('Content-Range', ''))
        if probe.status_code != 206 or match is None or len(probe.content) != 1:
            raise ValueError('Server must support validated HTTP byte ranges')
        self.length = int(match.group(1)); self.position = 0
        self.count = (self.length+chunk_bytes-1)//chunk_bytes
        self.pool = ThreadPoolExecutor(connections)
        self.pending = {}; self.current = b''; self.offset = 0; self.chunk = 0
        for index in range(min(connections,self.count)):
            self.pending[index] = self.pool.submit(self.fetch, index)

    def fetch(self, index):
        first = index*self.chunk_bytes; last = min(self.length, first+self.chunk_bytes)-1
        expected = f'bytes {first}-{last}/{self.length}'
        for attempt in range(5):
            try:
                response = requests.get(self.url, headers={'Range':f'bytes={first}-{last}'}, timeout=(30, 90))
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError('Unexpected range; refusing corrupt or full-file response')
                if len(response.content) != last-first+1:
                    raise ValueError('Truncated range')
                return response.content
            except (requests.RequestException, ValueError):
                if attempt == 4: raise
                time.sleep(min(2**attempt, 8))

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
