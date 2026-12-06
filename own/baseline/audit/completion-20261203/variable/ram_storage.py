"""Prepare a private work area for the existing native evaluator on a separate tmpfs."""
import hashlib
import json
from pathlib import Path
import os
import shutil
import sys

HERE = Path(__file__).resolve().parent
OUT = (HERE.parents[2]/'.artifacts/outputs/spatex-ditd-fp32-b-20261203').resolve()
ORIGINAL = 'a5dfe69a0a328f0e31cbbafe89ed1cb221e8ebe1aa59c2f71a980872a972aa6c'


def prepare(stage):
    assert stage.parent == Path('/dev/shm') and stage.is_dir()
    assert stage.stat().st_uid == os.getuid() and stage.stat().st_mode & 0o777 == 0o700
    assert stage.stat().st_dev != OUT.stat().st_dev
    for name in ('scripts','waves','temp'):
        (stage/name).mkdir(exist_ok=True)
    original = (HERE/'fp32_b.py').read_bytes()
    assert hashlib.sha256(original).hexdigest() == ORIGINAL
    lines = original.decode().splitlines(keepends=True)
    old = '        while shutil.disk_usage(OUT).free<43_200_000_000:time.sleep(20)\n'
    assert lines.count(old) == 1
    # The model, loaders, logic, original script hash in its fingerprint and scorers
    # are unchanged. The only changed operation admits writes to the RAM volume.
    lines[lines.index(old)] = (
        '        assert os.statvfs(OUT).f_flag & os.ST_RDONLY == 0 and os.statvfs(score.DATA).f_flag & os.ST_RDONLY\n'
        '        assert OUT.stat().st_dev != score.DATA.stat().st_dev\n'
        '        while shutil.disk_usage(OUT).free < 1_000_000_000:time.sleep(20)\n'
    )
    text = ''.join(lines)
    # A sibling copy resolves the same relative paths. Bind its actual executable
    # hash separately and use the untouched source for the original numerical key.
    key = 'score.file_hash(Path(__file__))'
    assert text.count(key) == 1
    text = text.replace(key, "score.file_hash(HERE/'fp32_b.py')")
    item = 'put(receipt,dict(identity=key,subset=subset'
    assert text.count(item) == 1
    text = text.replace(item, 'put(receipt,dict(storage_adapter_sha256=score.file_hash(Path(__file__)),identity=key,subset=subset')
    scripts = stage/'scripts'
    (scripts/'fp32_b_ram.py').write_text(text)
    for script in HERE.glob('*.py'):
        dest = scripts/script.name
        if not dest.exists():
            shutil.copyfile(script,dest)
    for k in ('9ch_unmatch','10ch_unmatch'):
        target = stage/'waves'/k
        target.mkdir(exist_ok=True)
        for receipt in sorted((OUT/k).glob('*.json')):
            for name in (receipt.name,receipt.with_suffix('.npy').name):
                path = target/name
                if not path.exists() and not path.is_symlink():
                    path.symlink_to(Path('/tmp/fp32-b-original')/k/name)
    receipt = dict(original_sha256=ORIGINAL,changed_source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                   root_read_only=True,ram_free_floor_bytes=1_000_000_000)
    (scripts/'storage-binding.json').write_text(json.dumps(receipt)+'\n')


if __name__ == '__main__':
    prepare(Path(sys.argv[1]))
