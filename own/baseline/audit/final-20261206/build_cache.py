"""Losslessly archive derived compiler objects with sources or a native cache-miss path."""
import hashlib
import io
import json
import os
import re
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
from importlib.util import source_from_cache
D=Path(__file__).resolve().parent
root=(D.parents[1]/'.artifacts').resolve()
directory=root/'staging/build-cache-20261206'
directory.mkdir(exist_ok=True)
native=Path.home()/'.nv/ComputeCache'
groups=[('cmake',root/'staging/dixtral-rapidfuzz-cp312/regenerated'),('cuda-compiler',native)]
groups.extend(('python-'+v,root/v) for v in ('env','src','staging'))
def select(group,p):
    if p.is_symlink() or not p.is_file():return False
    v=p.stat()
    if v.st_uid!=os.getuid() or v.st_nlink!=1:return False
    if group=='cmake':return p.suffix in ('.o','.a') and 'cmake-build' in p.parts
    if group=='cuda-compiler':
        return re.fullmatch('[a-f0-9]{12,32}',p.name) is not None and 1795550000<v.st_mtime<1796420000
    if p.parent.name!='__pycache__' or p.suffix!='.pyc':return False
    try:return Path(source_from_cache(str(p))).is_file()
    except ValueError:return False
def main():
    for group,base in groups:
        dest=directory/(group+'.tar.zst')
        if dest.exists():continue
        pre={}
        with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='baseline-build-cache-') as tmp:
            packed=Path(tmp)/'archive'
            with packed.open('wb') as stream,subprocess.Popen(['/usr/bin/zstd','-q','-9','-T1','-c'],stdin=subprocess.PIPE,stdout=stream) as command:
                with tarfile.open(fileobj=command.stdin,mode='w|') as tar:
                    for folder,dirs,files in os.walk(base):
                        if group.startswith('python') and Path(folder).name!='__pycache__':continue
                        for fname in files:
                            p=Path(folder)/fname
                            if not select(group,p):continue
                            before=p.stat();key=str(p.relative_to(base));data=p.read_bytes()
                            pre[key]=(before.st_ino,before.st_size,before.st_mtime_ns,hashlib.sha256(data).hexdigest(),before.st_blocks*512)
                            member=tar.gettarinfo(str(p),arcname=key)
                            tar.addfile(member,io.BytesIO(data))
                command.stdin.close();assert command.wait()==0
            with subprocess.Popen(['/usr/bin/zstd','-qdc',packed],stdout=subprocess.PIPE) as dec,tarfile.open(fileobj=dec.stdout,mode='r|') as tar:
                verified=set()
                for m in tar:
                    assert hashlib.file_digest(tar.extractfile(m),'sha256').hexdigest()==pre[m.name][3]
                    verified.add(m.name)
                dec.stdout.read()
                assert dec.wait()==0 and verified==set(pre)
            if not pre:continue
            if os.statvfs(directory).f_bavail*os.statvfs(directory).f_frsize-packed.stat().st_size<43_502_000_000:return
            read=packed.read_bytes()
            with dest.open('xb') as f:f.write(read);f.flush();os.fsync(f.fileno())
            assert dest.read_bytes()==read
            (directory/(group+'.json')).write_text(json.dumps(dict(root=str(base),files=pre)))
            for k,(ino,size,mtime,_,reserved) in pre.items():
                p=base/k
                if not p.is_file() or p.is_symlink():continue
                v=p.stat()
                if (v.st_ino,v.st_size,v.st_mtime_ns,v.st_nlink)==(ino,size,mtime,1):p.unlink()
            with (D/'build-cache.jsonl').open('a') as f:print(json.dumps(dict(at=time.time(),group=group,source=str(base),archive=str(dest),count=len(pre),original_allocated=sum(v[4] for v in pre.values()),archive_bytes=len(read))),file=f)
if __name__=='__main__':main()
