"""Reversible, hash-verified storage for completed derived Kaldi caches only."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def uncompressed_sha(path):
    with gzip.open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def archive_file(path, allowed_root, staging_root=None):
    path, root = Path(path), Path(allowed_root).resolve()
    if path.is_symlink() or not path.resolve().is_relative_to(root) or path.suffix != '.ark':
        raise ValueError('Only regular derived ARKs inside the declared root are allowed')
    archive = path.with_suffix('.ark.gz')
    receipt = path.with_suffix('.ark.archive.json')
    if receipt.exists():
        row = json.loads(receipt.read_text())
        if row['original'] != str(path) or row['archive'] != str(archive):
            raise ValueError('Archive receipt path mismatch')
        if sha(archive) != row['archive_sha256'] or uncompressed_sha(archive) != row['original_sha256']:
            raise ValueError('Archive corruption')
        if path.exists():
            if sha(path) != row['original_sha256']:
                raise ValueError('Original changed since archival')
            path.unlink()
        return row
    if not path.is_file() or archive.exists():
        raise ValueError('Missing source or unreceipted archive; inspect without overwriting')
    size, original = path.stat().st_size, sha(path)
    temporary = archive.with_suffix('.gz.partial')
    if staging_root is not None:
        Path(staging_root).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='nsd_archive_', dir=staging_root) as stage:
        staged = Path(stage)/'cache.gz'
        with path.open('rb') as source, staged.open('xb') as sink:
            with gzip.GzipFile(filename='', fileobj=sink, mode='wb', compresslevel=6, mtime=0) as packed:
                shutil.copyfileobj(source, packed, 4 * 1024**2)
        if uncompressed_sha(staged) != original or sha(path) != original:
            raise ValueError('Archive roundtrip failed or source changed')
        if shutil.disk_usage(path.parent).free < staged.stat().st_size + 4 * 1024**2:
            raise OSError('Insufficient free space for the verified compressed archive')
        with staged.open('rb') as source, temporary.open('xb') as sink:
            shutil.copyfileobj(source, sink, 4 * 1024**2)
            sink.flush()
            os.fsync(sink.fileno())
        if sha(temporary) != sha(staged):
            raise ValueError('Durable archive copy failed')
    temporary.replace(archive)
    row = dict(original=str(path), archive=str(archive), original_bytes=size,
        archive_bytes=archive.stat().st_size, original_sha256=original,
        archive_sha256=sha(archive), byte_exact_roundtrip=True)
    atomic_json(receipt, row)
    path.unlink()  # Exact reconstructed bytes and durable receipt already verified.
    return row


def restore_file(receipt, allowed_root):
    row = json.loads(Path(receipt).read_text())
    target, archive = Path(row['original']), Path(row['archive'])
    root = Path(allowed_root).resolve()
    if (target.is_symlink() or archive.is_symlink() or not target.resolve().is_relative_to(root)
            or archive != target.with_suffix('.ark.gz')):
        raise ValueError('Unsafe restore destination')
    if sha(archive) != row['archive_sha256']:
        raise ValueError('Archive corruption')
    if target.exists():
        if sha(target) != row['original_sha256']:
            raise ValueError('Refusing to replace changed file')
        return target
    temporary = target.with_suffix('.ark.restoring')
    with gzip.open(archive, 'rb') as source, temporary.open('xb') as sink:
        shutil.copyfileobj(source, sink, 4 * 1024**2)
        sink.flush()
        os.fsync(sink.fileno())
    if sha(temporary) != row['original_sha256']:
        raise ValueError('Restored hash mismatch')
    temporary.replace(target)
    return target
