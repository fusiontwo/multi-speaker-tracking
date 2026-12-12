"""Commit the two verified bounded diagnostic endpoints when the recording reserve permits."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

HERE = Path(__file__).resolve().parent
result = json.loads((HERE/'result.json').read_bytes())
stage = Path((HERE/'scratch.path').read_text().strip())
assert stage.parent == Path('/dev/shm') and stage.stat().st_uid == os.getuid()
for row in result['arms'].values():
    name = row['checkpoint_file']
    assert Path(name).name == name and name.endswith('.npz')
    source, target = stage/name, HERE/name
    with (target if target.exists() else source).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == row['checkpoint_sha256']
    if target.exists():
        continue
    while shutil.disk_usage(HERE).free < 43_073_741_824 + source.stat().st_size:
        time.sleep(30)
    with tempfile.NamedTemporaryFile(dir=HERE) as dest, source.open('rb') as f:
        shutil.copyfileobj(f,dest)
        dest.flush()
        os.fsync(dest.fileno())
        dest.seek(0)
        assert hashlib.file_digest(dest,'sha256').hexdigest() == row['checkpoint_sha256']
        try:
            os.link(dest.name,target)
        except FileExistsError:
            with target.open('rb') as existing:
                assert hashlib.file_digest(existing,'sha256').hexdigest() == row['checkpoint_sha256']
