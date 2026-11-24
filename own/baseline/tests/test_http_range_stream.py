import hashlib
import io
import re
import pytest
from evaluation.http_range_stream import RangeStream


class Response:
    def __init__(self, content, header, status=206):
        self.raw = io.BytesIO(content); self.headers = {'Content-Range':header}; self.status_code = status
    def raise_for_status(self): pass
    def __enter__(self): return self
    def __exit__(self,*args): self.raw.close()


def test_parallel_ranges_reconstruct_exact_order_and_final_partial(monkeypatch):
    original = bytes(range(251))*41
    requests = []
    def get(url, headers, timeout, stream):
        assert stream
        first, last = map(int, re.fullmatch(r'bytes=(\d+)-(\d+)', headers['Range']).groups())
        requests.append((first,last))
        return Response(original[first:last+1], f'bytes {first}-{last}/{len(original)}')
    monkeypatch.setattr('evaluation.http_range_stream.requests.get', get)
    with RangeStream('https://example.invalid/archive', connections=3, chunk_bytes=257) as stream:
        chunks = []
        while part := stream.read(503): chunks.append(part)
        assert stream.read(1) == b''
        assert stream.position == len(original)
    observed = b''.join(chunks)
    assert hashlib.sha256(observed).digest() == hashlib.sha256(original).digest()
    assert len(requests) == 1+(len(original)+256)//257


def test_refuses_ignored_range_before_unbounded_download(monkeypatch):
    monkeypatch.setattr('evaluation.http_range_stream.requests.get',
        lambda *a,**k:Response(b'abc', '', 200))
    with pytest.raises(ValueError, match='validated HTTP'):
        RangeStream('https://example.invalid/archive')


def test_refuses_wrong_range_or_truncated_content(monkeypatch):
    calls = 0
    def get(*args, **kwargs):
        nonlocal calls
        calls += 1
        return Response(b'a', 'bytes 0-0/10') if calls == 1 else Response(b'abc', 'bytes 0-4/10')
    monkeypatch.setattr('evaluation.http_range_stream.requests.get', get)
    monkeypatch.setattr('evaluation.http_range_stream.time.sleep', lambda _:None)
    with RangeStream('https://example.invalid/archive', connections=1, chunk_bytes=5) as stream:
        with pytest.raises(ValueError, match='Truncated'):
            stream.read(2)


def test_transient_failure_retries_the_same_chunk(monkeypatch):
    import requests
    attempts = []
    def get(url, headers, timeout, stream):
        item = headers['Range']; attempts.append(item)
        if item == 'bytes=0-0': return Response(b'a', 'bytes 0-0/4')
        if len(attempts) == 2: raise requests.Timeout('temporary')
        return Response(b'abcd', 'bytes 0-3/4')
    monkeypatch.setattr('evaluation.http_range_stream.requests.get', get)
    monkeypatch.setattr('evaluation.http_range_stream.time.sleep', lambda _:None)
    with RangeStream('https://example.invalid/archive', connections=1, chunk_bytes=4) as stream:
        assert stream.read(4) == b'abcd'
    assert attempts[1:] == ['bytes=0-3', 'bytes=0-3']
