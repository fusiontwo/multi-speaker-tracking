"""Restore canonical local file lookup after validating the downloaded immutable release."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = (HERE.parents[2] / '.artifacts').resolve()
source = json.loads((HERE / 'public-copy.json').read_bytes())
history = json.loads((HERE.parent / 'resources/public-weight-transfer.json').read_bytes())
assert source['revision'] == history['revision']
directory = Path(source['folder'])
pointers = ART / 'models/dixtral'
evidence = {}
for row in history['shards']:
    name = row['name']
    copy = directory / name
    link = pointers / name
    expected = row['sha256']
    assert source['weights'][name] == expected and copy.stat().st_size == row['bytes']
    with copy.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected
    assert link.is_symlink() and str(link.readlink()) in (row['destination'], str(copy))
    evidence[name] = dict(archive=row['destination'], local=str(copy), bytes=row['bytes'], sha256=expected)

for name, row in evidence.items():
    link = pointers / name
    if not link.exists():
        assert str(link.readlink()) == row['archive']
        pending = link.with_name('.' + name + '.verified-link')
        if pending.is_symlink():
            assert str(pending.readlink()) == row['local']
        else:
            pending.symlink_to(row['local'])
        os.replace(pending, link)
    with link.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == row['sha256']
    row['resolved'] = str(link.resolve(strict=True))
report = HERE / 'public-local.json'
pending = report.with_suffix('.pending')
pending.write_text(json.dumps(dict(revision=source['revision'], files=evidence), indent=1)+'\n')
os.replace(pending, report)
