"""Use shared NOTSOFAR headset WAVs only when their bytes match the pinned release."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('source',type=Path,help='Root of an extracted NOTSOFAR evaluation set containing MTG/')
args = parser.parse_args()
base = Path(__file__).resolve().parents[1]
dest = (base/'.artifacts').resolve()/'data/nsf-close'
release = json.loads((base/'locks/nsf-close.json').read_text())
count = 0
for entry in release['files']:
    name = Path(entry['rfilename'])
    path = args.source/name.relative_to('benchmark-datasets/eval_set/240629.1_eval_small_with_GT')
    if not path.is_file() or path.stat().st_size!=entry['size']:
        continue
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=entry['lfs']['sha256']:
            continue
    target = dest/name
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        target.symlink_to(path.resolve())
    else:
        with target.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==entry['lfs']['sha256']
    count += 1
print(count,'of',len(release['files']),'headset files matched release SHA-256',flush=True)
