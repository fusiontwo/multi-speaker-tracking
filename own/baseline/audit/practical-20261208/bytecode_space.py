"""Reclaim only local single-link interpreter caches reproducible from installed Python source."""
import hashlib
import importlib.util
import json
import marshal
import os
from pathlib import Path
import sys
import warnings

here = Path(__file__).resolve().parent
envs = (here.parents[1]/'.artifacts/env').resolve()


def main():
    total = count = 0
    revisions = hashlib.sha256()
    for folder, _, files in os.walk(envs, followlinks=False):
        if not folder.endswith('/__pycache__'):
            continue
        for name in files:
            if not name.endswith(f'.{sys.implementation.cache_tag}.pyc'):
                continue
            p = Path(folder,name)
            stat = p.lstat()
            if p.is_symlink() or stat.st_nlink!=1:
                continue
            src = Path(importlib.util.source_from_cache(str(p)))
            if not src.is_file():
                continue
            raw = p.read_bytes()
            if raw[:4]!=importlib.util.MAGIC_NUMBER:
                continue
            try:
                code = marshal.loads(raw[16:])
                source = src.read_bytes()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    compiled = compile(source,code.co_filename,'exec',dont_inherit=True,optimize=0)
                if compiled!=code:
                    continue
            except (ValueError,EOFError,SyntaxError,AttributeError):
                continue
            current = p.lstat()
            if (current.st_ino,current.st_mtime_ns,current.st_nlink)!=(stat.st_ino,stat.st_mtime_ns,1):
                continue
            p.unlink()
            total += stat.st_blocks*512
            count += 1
            revisions.update(os.fsencode(src.relative_to(envs))+hashlib.sha256(source).digest())
    print(json.dumps(dict(cache_files=count,allocated_bytes_reclaimed=total,source_path_content_digest=revisions.hexdigest())))


if __name__=='__main__':
    main()
