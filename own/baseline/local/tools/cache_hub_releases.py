"""Make verified release files available to upstream code that requires a Hub model ID."""
import argparse
from pathlib import Path
from fetch_hub import BASE, LOCK, verify

parser = argparse.ArgumentParser()
parser.add_argument('models',nargs='+',choices=LOCK)
args = parser.parse_args()
root=(BASE/'.artifacts').resolve()
for model in args.models:
    release=LOCK[model]
    source=root/'models'/model
    for filename, entry in release['files'].items():
        verify(source/filename,entry)
    cache=root/'hub'/('models--'+release['id'].replace('/','--'))
    (cache/'snapshots').mkdir(parents=True, exist_ok=True)
    (cache/'refs').mkdir(exist_ok=True)
    snapshot=cache/'snapshots'/release['revision']
    if not snapshot.exists():
        snapshot.symlink_to(source, target_is_directory=True)
    if snapshot.resolve()!=source:
        raise ValueError(f'Unexpected snapshot {snapshot}')
    (cache/'refs/main').write_text(release['revision'])
