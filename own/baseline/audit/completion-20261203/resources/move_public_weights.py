"""Relocate the two approved public Dixtral_QA shards without changing caller paths."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import tempfile
from datetime import datetime

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SOURCE=(ROOT/'.artifacts/models/dixtral').resolve()
MOUNT=Path('/media/yereum/1897C4D00B061E53')
REV='83d1ee5649097e4b6c0bd711080aa0cabadd96db'
TARGET=MOUNT/'baseline-public'/'BUT-FIT'/'Dixtral_QA'/REV


def sync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def header(path):
    with path.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0]
        assert 0<length<100000000
        return set(json.loads(f.read(length)))-{'__metadata__'}


def main():
    fs=subprocess.check_output(['findmnt','-n','-o','TARGET,FSTYPE','-T',str(MOUNT)],text=True).split()
    assert fs==[str(MOUNT),'ntfs3'] and MOUNT.stat().st_dev!=SOURCE.stat().st_dev
    public=json.loads((ROOT/'official_protocol_manifest.json').read_bytes())['models']['dixtral']['checkpoint_variants'][REV]['files']
    assert len(public)==2 and all(r['source']=='BUT-FIT/Dixtral_QA' and r['revision']==REV for r in public)
    protected=json.loads((ROOT/'evidence/inputs/directive-protected-20261202.json').read_bytes())['sha256']
    assert len(protected)==100 and all(sha(ROOT/k)==v for k,v in protected.items())
    original={str((ROOT/k).resolve()) for k in protected}
    index=json.loads((SOURCE/'model.safetensors.index.json').read_bytes())['weight_map']
    assert {r['file'] for r in public}==set(index.values())
    path=MOUNT
    for part in TARGET.relative_to(MOUNT).parts:
        path=path/part
        if not path.exists():
            path.mkdir(mode=0o700)
        assert path.is_dir() and not path.is_symlink() and path.stat().st_uid==os.getuid()
    before=shutil.disk_usage(ROOT).free
    bindings=[]
    for r in public:
        src,dst=SOURCE/r['file'],TARGET/r['file']
        assert str(src) not in original and str(src.resolve()) not in original
        assert src.stat().st_size==r['bytes']
        pending=dst.with_suffix('.safetensors.transfer')
        if not dst.exists():
            assert src.is_file() and not src.is_symlink()
            if pending.exists():
                assert not pending.is_symlink() and pending.stat().st_uid==os.getuid()
                if pending.stat().st_size!=r['bytes'] or sha(pending)!=r['sha256']:
                    pending.unlink()
            if not pending.exists():
                assert shutil.disk_usage(TARGET).free>r['bytes']+2**30
                digest=hashlib.sha256()
                with src.open('rb') as f,pending.open('xb') as g:
                    while block:=f.read(8<<20):
                        digest.update(block)
                        g.write(block)
                    g.flush();os.fsync(g.fileno())
                assert digest.hexdigest()==r['sha256'],src
            assert not dst.exists() and sha(pending)==r['sha256'] and pending.stat().st_size==r['bytes']
            pending.chmod(0o444)
            pending.rename(dst)
            sync_dir(TARGET)
        assert dst.is_file() and not dst.is_symlink() and dst.stat().st_size==r['bytes'] and sha(dst)==r['sha256']
        assert sha(src)==r['sha256'] and header(src)==header(dst)=={k for k,v in index.items() if v==r['file']}
        bindings.append(dict(name=r['file'],bytes=r['bytes'],sha256=r['sha256'],destination=str(dst),tensor_keys=len(header(dst))))
    for r in bindings:
        src,dst=SOURCE/r['name'],Path(r['destination'])
        if not src.is_symlink():
            st=src.lstat()
            assert stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_size==r['bytes']
            with tempfile.TemporaryDirectory(prefix='.relocate-',dir=SOURCE) as tmp:
                link=Path(tmp)/src.name
                link.symlink_to(dst)
                assert link.samefile(dst)
                assert sha(src)==r['sha256'] and src.lstat()==st
                os.replace(link,src)
            sync_dir(SOURCE)
        assert src.is_symlink() and src.samefile(dst) and sha(src)==r['sha256']
    assert all(sha(ROOT/k)==v for k,v in protected.items())
    receipt=dict(at=datetime.now().astimezone().isoformat(),source='https://huggingface.co/BUT-FIT/Dixtral_QA/tree/'+REV,
        revision=REV,volume=str(MOUNT),shards=bindings,protected_sha256_matches=100,root_free_before=before,
        root_free_after=shutil.disk_usage(ROOT).free)
    target=HERE/'public-weight-transfer.json'
    if not target.exists():
        pending=target.with_suffix('.pending')
        pending.write_text(json.dumps(receipt,indent=2)+'\n')
        pending.replace(target)
    else:
        assert json.loads(target.read_bytes())['shards']==bindings
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    with (HERE/'public-transfer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
