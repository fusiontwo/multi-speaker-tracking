"""Verify that recovery identifies truncated and same-length damaged wheel files."""
import base64
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from moss_serving_runtime import inventory, pending


def check():
    with TemporaryDirectory() as work:
        dest = Path(work)
        dist = dest/'corpus_probe-1.0.dist-info'
        dist.mkdir()
        (dist/'METADATA').write_text('Metadata-Version: 2.1\nName: corpus-probe\nVersion: 1.0\n')
        (dist/'WHEEL').write_text('Wheel-Version: 1.0\n')
        payload = dest/'corpus_probe.py'
        payload.write_bytes(b'locked')
        signature = base64.urlsafe_b64encode(hashlib.sha256(payload.read_bytes()).digest()).rstrip(b'=').decode()
        (dist/'RECORD').write_text(f'corpus_probe.py,sha256={signature},6\n')
        expected = inventory(dest)
        target = ['corpus-probe==1.0']
        assert pending(dest,expected) == []
        payload.write_bytes(b'broken')
        assert pending(dest,expected) == target
        payload.write_bytes(b'b')
        assert pending(dest,expected) == target
        payload.unlink()
        assert pending(dest,expected) == target
        (dist/'METADATA').write_text('Metadata-Version: 2.1\nName: corpus-probe\nVersion: 2.0\n')
        try:
            pending(dest,expected)
        except ValueError:
            pass
        else:
            raise AssertionError('Unexpected distribution metadata accepted')


if __name__=='__main__':
    check()
    print('Complete, same-length corruption, truncation, missing payload and changed version checked.')
