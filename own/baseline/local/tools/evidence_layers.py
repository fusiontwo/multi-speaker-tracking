"""Append only changed execution evidence and publish complete indexes by atomic replacement."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    with NamedTemporaryFile('w', dir=path.parent, prefix=path.name+'.', delete=False) as out:
        tmp=Path(out.name)
        try:
            json.dump(value, out, indent=2)
            out.write('\n')
            out.flush()
            os.fsync(out.fileno())
            os.fchmod(out.fileno(), (path.stat().st_mode & 0o777) if path.exists() else 0o644)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)
    sync_directory(path.parent)


def append_changes(destination, previous, members, redact):
    index={row['member']:row for row in previous}
    assert len(index)==len(previous)
    changed=[]
    pending=destination/'execution-layer.tar.gz.partial'
    seen=set()
    try:
        with pending.open('wb') as out:
            with gzip.GzipFile(fileobj=out, mode='wb', filename='', mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode='w|') as archive:
                    for name, path, filter_log in sorted(members):
                        if name in seen:
                            raise ValueError(f'Duplicate live evidence member {name}')
                        seen.add(name)
                        raw=path.read_bytes()
                        raw_hash=hashlib.sha256(raw).hexdigest()
                        old=index.get(name)
                        saved=redact(raw) if filter_log else raw
                        saved_hash=hashlib.sha256(saved).hexdigest() if filter_log else raw_hash
                        if old and old['archived_sha256']==saved_hash:
                            index[name]=dict(old,raw_sha256=raw_hash)
                            continue
                        info=tarfile.TarInfo(name)
                        info.size=len(saved)
                        archive.addfile(info,io.BytesIO(saved))
                        index[name]=dict(member=name,raw_sha256=raw_hash,archived_sha256=saved_hash)
                        changed.append(name)
            out.flush()
            os.fsync(out.fileno())
        if changed:
            layer='execution-layer-'+sha256(pending)+'.tar.gz'
            target=destination/layer
            if target.exists():
                if sha256(target)!=sha256(pending):
                    raise ValueError(f'Checksum mismatch for existing layer {layer}')
            else:
                pending.rename(target)
                sync_directory(destination)
            for name in changed:
                index[name]['archive']=layer
        return sorted(index.values(),key=lambda row:row['member']),len(changed)
    finally:
        pending.unlink(missing_ok=True)
