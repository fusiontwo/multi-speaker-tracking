"""Read back archived evidence and verify the external model-output snapshot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
from cache_lseend_audio import cached_outputs


base = Path(__file__).resolve().parents[1]
root = (base/".artifacts").resolve()
evidence = base/"evidence"
parser = argparse.ArgumentParser()
parser.add_argument("--archive-only", action="store_true")
args = parser.parse_args()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


expected = json.loads((evidence/"execution-members.json").read_text())
assert len({entry['member'] for entry in expected}) == len(expected)
base_info = json.loads((evidence/'execution-base.json').read_text())
base_archive = base_info['archive']
updates = 'execution-updates.tar.gz'
assert all(entry.get('archive',base_archive) in (base_archive,updates) for entry in expected)
for name in (base_archive,updates):
    archive = evidence/name
    members = {entry['member']:entry['archived_sha256'] for entry in expected if entry.get('archive',base_archive)==name}
    file_hash = digest(archive)
    if name==base_archive:
        assert file_hash==base_info['sha256']
    count=0
    with tarfile.open(archive, mode='r|gz') as tar:
        for member in tar:
            count+=1
            if not member.isfile():
                raise ValueError(f'Unexpected archive member {member.name}')
            if name==base_archive and member.name not in members:
                continue
            with tar.extractfile(member) as source:
                actual=hashlib.file_digest(source,'sha256').hexdigest()
            if actual!=members.pop(member.name,None):
                raise ValueError(f'Checksum mismatch for {member.name}')
    assert not members, list(members)[:5]
    if name==base_archive:
        assert count==base_info['members']
    print(f'{name} {file_hash}',flush=True)
print(f'{len(expected)} archived members verified',flush=True)
if not args.archive_only:
    files = json.loads((evidence/"output-files.json").read_text())
    lseend_cache = cached_outputs()
    sox_cache = {}
    for manifest in (root / "staging/sox-residuals").glob("*/manifest.json"):
        for row in json.loads(manifest.read_text()).values():
            relative = Path(row["output"])
            assert relative.parts[:2] == ("outputs", manifest.parent.name)
            live = Path("/dev/shm") / f"official-sox-{os.getuid()}" / manifest.parent.name / relative.name
            sox_cache[str(relative)] = row, live
    ffmpeg_control = root / 'staging/aishell-ffmpeg-control.json'
    controls = {}
    if ffmpeg_control.is_file():
        for uid,row in json.loads(ffmpeg_control.read_text())['records'].items():
            relative = Path('outputs/diarizen-aishell4') / (uid + '.flac')
            controls[str(relative)] = row
    for item in files:
        path = root/item["file"]
        if item['file'] in lseend_cache and path.is_symlink():
            row, live = lseend_cache[item['file']]
            backing = root / row['flac']
            assert path.resolve()==live and row['sha256']==item['sha256'] and row['bytes']==item['bytes']
            assert backing.stat().st_size==row['flac_bytes'] and digest(backing)==row['flac_sha256']
            if not path.is_file():
                raise FileNotFoundError('Restore the input archives with tools/cache_lseend_audio.py ls-ami-main ls-ami-dev')
        elif item['file'] in controls and path.is_symlink():
            row = controls[item['file']]
            live = Path('/dev/shm') / f'speech-aishell-ffmpeg-control-{os.getuid()}' / path.name
            assert path.resolve() == live and item['sha256'] == row['control_sha256']
            assert digest(root/'data/aishell4'/row['source']) == row['source_sha256']
            if not path.is_file():
                raise FileNotFoundError('Restore the original control bytes with tools/restore_aishell_ffmpeg_control.py')
        elif not path.resolve().is_relative_to(root/"outputs"):
            if item["file"] not in sox_cache:
                raise ValueError(f"Unexpected output path {path}")
            row, live = sox_cache[item["file"]]
            assert path.is_symlink() and path.resolve() == live and item["sha256"] == row["sha256"]
            assert digest(root / row["packed"]) == row["packed_sha256"]
            assert digest(root / row["reference"]) == row["reference_sha256"]
            if not path.is_file():
                raise FileNotFoundError(f"Restore {live.parent.name} with tools/cache_sox_renders.py before verification")
        if path.is_file():
            assert path.stat().st_size == item["bytes"] and digest(path) == item["sha256"], path
            continue
        compressed = path.with_suffix(path.suffix+".zst")
        receipt = json.loads(path.with_suffix(path.suffix+".sha256.json").read_text())
        assert receipt["compressed_sha256"] == digest(compressed)
        assert receipt["original_bytes"] == item["bytes"]
        with subprocess.Popen(["zstd", "-dqc", "--", str(compressed)], stdout=subprocess.PIPE) as process:
            actual = hashlib.file_digest(process.stdout, "sha256").hexdigest()
            assert process.wait() == 0 and actual == receipt["original_sha256"] == item["sha256"], path
    print(f"{len(files)} external outputs verified", flush=True)
