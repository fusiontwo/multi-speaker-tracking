"""Verify every extracted LibriSpeech test-clean file against the publisher's archive."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('archive',type=Path)
args = parser.parse_args()
directory = root/'data/libri-verified'
with args.archive.open('rb') as archive:
    md5 = hashlib.file_digest(archive,'md5').hexdigest()
    assert md5 == '32fa31d27d2e1cad72775fee3f4849a9'
    archive.seek(0)
    sha256 = hashlib.file_digest(archive,'sha256').hexdigest()
    archive.seek(0)
    files = {}
    with tarfile.open(fileobj=archive,mode='r|gz') as members:
        for member in members:
            if not member.isfile():
                continue
            path = directory/member.name
            assert path.resolve().is_relative_to(directory) and member.name not in files
            assert path.stat().st_size == member.size
            original = hashlib.sha256(members.extractfile(member).read()).hexdigest()
            with path.open('rb') as extracted:
                assert original == hashlib.file_digest(extracted,'sha256').hexdigest(), member.name
            files[member.name] = original
audio = {name for name in files if name.endswith('.flac')}
assert len(audio) == 2620 and audio == {str(f.relative_to(directory)) for f in directory.rglob('*.flac')}
report = dict(archive_url='https://www.openslr.org/resources/12/test-clean.tar.gz',
              publisher_checksums='https://www.openslr.org/resources/12/md5sum.txt',
              archive_md5=md5,archive_sha256=sha256,archive_bytes=args.archive.stat().st_size,
              verified_audio=len(audio),verified_files=len(files),files=files)
(base/'evidence/inputs/librispeech-test-clean.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='files'})
