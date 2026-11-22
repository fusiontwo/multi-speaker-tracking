"""Restore exactly the two deferred RAISE model caches; no paid inference API."""
import hashlib
import json
from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download


def main():
    receipt = json.loads(Path('results/logs/spatialnet_cache_reallocation.json').read_text())
    for row in receipt['files']:
        if 'repo' not in row: continue  # Extracted ASR assets were never evicted.
        path = Path(row['path'])
        if not path.exists():
            if shutil.disk_usage(path.parent).free < row['bytes']+128*1024**2:
                raise OSError('Insufficient RAM cache space; finish/release training cache before restoration')
            hf_hub_download(row['repo'], filename=path.name, revision=row['revision'], local_dir=path.parent)
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != row['sha256']:
                raise ValueError('Pinned original weight hash mismatch')
        print('Restored verified original cache:', path, flush=True)


if __name__ == '__main__': main()
