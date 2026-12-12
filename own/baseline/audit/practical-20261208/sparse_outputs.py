"""Release allocated zero pages in closed diagnostic tensors without changing file bytes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
out = here.parents[1] / '.artifacts/outputs'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    for pattern in ('nemo-managed-smoke-cu*/*.pt', 'nemo-first-divergence-*/*/calls.pt'):
        for path in sorted(out.glob(pattern)):
            if path.is_symlink():
                continue
            before = path.stat()
            sha = digest(path)
            subprocess.run(['fallocate', '--dig-holes', path], check=True)
            after = path.stat()
            assert sha == digest(path) and after.st_size == before.st_size
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            print(json.dumps(dict(path=str(path.relative_to(out)), sha256=sha,
                                  reclaimed=(before.st_blocks-after.st_blocks)*512)), flush=True)
