"""Relocate the public Zenodo baseline archive while preserving its consumer path."""
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0,str(Path(__file__).resolve().parent))
from move_public_weights import HERE, MOUNT, ROOT, sha, sync_dir


def main():
    release = '4925958'
    api = 'https://zenodo.org/api/records/' + release
    with urlopen(api, timeout=30) as response:
        record = json.load(response)
    assert record['metadata']['access_right'] == 'open'
    published, = record['files']
    parent = (ROOT/'.artifacts/data/rsl2019-archive-20261202').resolve()
    expected = json.loads((parent/'verified.json').read_bytes())
    name = 'RSL2019.tar.gz'
    assert published['key'] == name and published['size'] == expected['bytes']
    assert published['checksum'] == 'md5:' + expected['md5']
    assert expected['url'] == f'https://zenodo.org/records/{release}/files/{name}'
    src = parent/name
    assert subprocess.check_output(['findmnt','-n','-o','TARGET,FSTYPE','-T',str(MOUNT)],text=True).split() == [str(MOUNT),'ntfs3']
    assert parent.stat().st_dev != MOUNT.stat().st_dev
    directory = MOUNT
    for part in ['baseline-public','zenodo',release]:
        directory = directory/part
        directory.mkdir(exist_ok=True,mode=0o700)
        assert not directory.is_symlink() and directory.is_dir() and directory.stat().st_uid == os.getuid()
    dest = directory/name
    temp = directory/(name+'.transfer')
    hashes = json.loads((ROOT/'evidence/inputs/directive-protected-20261202.json').read_bytes())['sha256']
    assert len(hashes)==100 and all((ROOT/key).resolve()!=src.resolve() and sha(ROOT/key)==value for key,value in hashes.items())
    before = shutil.disk_usage(parent).free
    if not dest.exists():
        assert src.is_file() and not src.is_symlink()
        if temp.exists():
            assert not temp.is_symlink() and temp.stat().st_uid==os.getuid()
            if temp.stat().st_size!=expected['bytes'] or sha(temp)!=expected['sha256']:
                temp.unlink()
        if not temp.exists():
            assert shutil.disk_usage(directory).free > expected['bytes']+2**30
            source_sha, source_md5 = hashlib.sha256(), hashlib.md5()
            with src.open('rb') as f, temp.open('xb') as out:
                while data := f.read(8<<20):
                    source_sha.update(data)
                    source_md5.update(data)
                    out.write(data)
                out.flush()
                os.fsync(out.fileno())
            assert source_sha.hexdigest()==expected['sha256'] and source_md5.hexdigest()==expected['md5']
        assert temp.stat().st_size==expected['bytes'] and sha(temp)==expected['sha256']
        temp.chmod(0o444)
        temp.rename(dest)
        sync_dir(directory)
    assert not dest.is_symlink() and dest.is_file() and dest.stat().st_size == expected['bytes'] and sha(dest)==expected['sha256']
    if not src.is_symlink():
        assert subprocess.run(['fuser',str(src)],capture_output=True).returncode==1
        st=src.stat()
        assert st.st_nlink==1 and st.st_size==expected['bytes']
        assert sha(src)==expected['sha256']
        with tempfile.TemporaryDirectory(dir=parent,prefix='.relocate-') as t:
            link=Path(t)/name
            link.symlink_to(dest)
            assert link.samefile(dest) and src.stat()==st
            os.replace(link,src)
        sync_dir(parent)
    assert src.is_symlink() and src.samefile(dest) and sha(src)==expected['sha256']
    assert all(sha(ROOT/key)==value for key,value in hashes.items())
    receipt = HERE/'rsl-archive-transfer.json'
    if not receipt.exists():
        item=dict(at=datetime.now().astimezone().isoformat(),catalogue=api,access='open',source=str(src),
                  destination=str(dest),verified_manifest=expected,root_free_before=before,
                  root_free_after=shutil.disk_usage(parent).free,protected_sha256_matches=len(hashes))
        with tempfile.NamedTemporaryFile(dir=HERE,mode='w',delete=False) as tmp:
            json.dump(item,tmp,indent=2)
            tmp.write('\n')
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name,receipt)
        sync_dir(HERE)
    print(receipt,flush=True)


if __name__=='__main__':
    with (HERE/'public-transfer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
