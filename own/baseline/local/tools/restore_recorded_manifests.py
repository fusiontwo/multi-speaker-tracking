"""Restore the small verified dataset manifests into this run's volatile caches after a reboot."""
import hashlib
import json
from pathlib import Path
import tarfile

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
evidence = base/'evidence'
names = ('ami-dev','voxconverse','rsl2019-origin','wham-test','ramc','msdwild','nsf-close','moss-google')
targets = set()
for name in names:
    link = root/'data'/name
    if not link.is_symlink():
        continue
    dest = link.readlink()
    assert dest.parent==Path('/dev/shm') and dest.name.startswith('official-')
    dest.mkdir(exist_ok=True,mode=0o700)
    targets.update(['data/'+name+'/manifest.json','data/'+name+'/origin.json'])
index = {row['member']:row for row in json.loads((evidence/'execution-members.json').read_text()) if row['member'] in targets}
pending = set(index)
for filename in {r.get('archive','execution.tar.gz') for r in index.values()}:
    with tarfile.open(evidence/filename,'r|gz') as archive:
        for member in archive:
            if member.name not in pending or index[member.name].get('archive','execution.tar.gz')!=filename:
                continue
            assert member.isfile()
            raw = archive.extractfile(member).read()
            row = index[member.name]
            assert hashlib.sha256(raw).hexdigest()==row['archived_sha256']==row['raw_sha256']
            dest = root/member.name
            if dest.is_file():
                assert dest.read_bytes()==raw
            else:
                dest.write_bytes(raw)
            pending.remove(member.name)
assert not pending
print('Verified manifests:',sorted(index),flush=True)
