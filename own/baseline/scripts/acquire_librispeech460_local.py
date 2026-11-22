"""Stream original OpenSLR archives into two local storage tiers with MD5 verification.

No archive is stored twice; original FLAC bytes are retained. RAM files are
explicitly volatile, with durable inventory/checksums and a repeatable command.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
import requests
from evaluation.http_range_stream import RangeStream

ROOT = Path('data_external/spatialnet_original')
RAM = Path('/dev/shm/multispeaker_librispeech460')
EXPECTED = {'100':('2a93770f6d5c6c964bc36631d331a522', 28539),
            '360':('c0e676e450a7ff2f54aeade5171606fa', 104014)}


class HashingReader:
    def __init__(self, raw):
        self.raw = raw; self.md5 = hashlib.md5(); self.sha = hashlib.sha256(); self.bytes = 0
    def read(self, n=-1):
        content = self.raw.read(n)
        self.md5.update(content); self.sha.update(content); self.bytes += len(content)
        return content


def acquire(subset):
    record = ROOT/f'librispeech_{subset}_local.json'
    if record.exists():
        saved = json.loads(record.read_text())
        complete = True
        for line in (ROOT/f'librispeech_{subset}_files.jsonl').read_text().splitlines():
            row = json.loads(line); path = Path(row['path'])
            if not path.is_file() or path.stat().st_size != row['bytes']:
                complete = False; break
        if complete:
            print(json.dumps(dict(subset=subset, status='already_extracted_verified_archive')), flush=True)
            return
        # RAM may have been lost. Keep the old receipt and reacquire the same bytes.
        record.rename(record.with_suffix(f'.previous_{time.time_ns()}.json'))
    url = f'https://www.openslr.org/resources/12/train-clean-{subset}.tar.gz'
    expected_md5, count = EXPECTED[subset]
    inventory = json.loads((ROOT/'librispeech_inventory.json').read_text())
    expected_ids = {r['id'] for r in inventory['rows'] if r['subset'] == f'train-clean-{subset}'}
    started = time.time(); rows = []; ids = set()
    ROOT.mkdir(parents=True, exist_ok=True); RAM.mkdir(parents=True, exist_ok=True)
    partial = ROOT/f'librispeech_{subset}_files.jsonl.partial'
    with RangeStream(url) as source, partial.open('w') as journal:
        reader = HashingReader(source)
        with tarfile.open(fileobj=reader, mode='r|gz', bufsize=1024**2) as archive:
            for member in archive:
                rel = PurePosixPath(member.name)
                if rel.is_absolute() or '..' in rel.parts or rel.parts[0] != 'LibriSpeech':
                    raise ValueError('Unsafe or unexpected original archive member')
                if not member.isfile(): continue
                content = archive.extractfile(member).read()
                sha = hashlib.sha256(content).hexdigest()
                target = ROOT/rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    with target.open('rb') as source:
                        actual = hashlib.file_digest(source, 'sha256').hexdigest()
                    if actual != sha: raise ValueError('Existing extracted source differs from official archive')
                else:
                    if target.is_symlink(): target.unlink()  # Broken RAM link from a prior reboot.
                    destination = target
                    if rel.suffix == '.flac' and shutil.disk_usage(RAM).free > len(content)+512*1024**2:
                        destination = RAM/rel
                    elif shutil.disk_usage(ROOT).free < len(content)+1024**3:
                        raise OSError('Insufficient local space; retain partial inventory, never reduce source corpus')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_suffix(destination.suffix+'.partial')
                    temporary.write_bytes(content); temporary.replace(destination)
                    if destination != target: target.symlink_to(destination)
                row = dict(path=str(target), physical_path=str(target.resolve()), bytes=len(content), sha256=sha)
                rows.append(row); journal.write(json.dumps(row)+'\n')
                if rel.suffix == '.flac':
                    if rel.stem not in expected_ids or rel.stem in ids: raise ValueError('Original source ID mismatch')
                    ids.add(rel.stem)
                    if len(ids) % 1000 == 0:
                        journal.flush()
                        print(json.dumps(dict(subset=subset, flac_files=len(ids), expected=count,
                            downloaded_bytes=reader.bytes, seconds=time.time()-started)), flush=True)
        while reader.read(1024**2): pass
        assert reader.md5.hexdigest() == expected_md5, 'Official archive MD5 mismatch'
        assert ids == expected_ids and len(ids) == count
    final = partial.with_suffix(''); partial.replace(final)
    result = dict(status='complete_original_archive_verified_and_locally_extracted', url=url,
        md5=reader.md5.hexdigest(), sha256=reader.sha.hexdigest(), archive_bytes=reader.bytes,
        flac_files=len(ids), extracted_bytes=sum(r['bytes'] for r in rows), seconds=time.time()-started,
        file_inventory=str(final), storage='Original FLAC bytes split between durable disk and volatile /dev/shm; '
        'common source tree contains symlinks, no source resampling or re-encoding',
        restore_command='.venv-gpu/bin/python -u -m scripts.acquire_librispeech460_local')
    record.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    for subset in ['100', '360']: acquire(subset)
