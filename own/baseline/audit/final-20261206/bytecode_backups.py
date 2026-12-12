"""Repack previously archived installer bytecode, with byte-exact recovery of each original tar.zst."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

D=Path(__file__).resolve().parent
F=(D.parents[1]/'.artifacts/staging/bytecode-20261205').resolve()
Z=Path.home()/'miniconda3/bin/zstd'
records=D/'bytecode-storage.jsonl'
groups={
    'nemotron':['nemotron-independent','nemotron-official-cu12','nemotron-official-cu13'],
    'dicow':['dicow-independent','dicow-paper','dicow-official-torch270','dicow-official-torch270-b','community','community-independent','dixtral','dixtral-gpu','dixtral-independent','moss'],
    'diarizen':['diarizen-gpu','diarizen-independent','diarizen-official-torch211'],
    'arraydps-gpu':['arraydps-independent','spatex-gpu','spatex-train-gpu'],
    'lseend':['lseend-independent','lseend-copyinstall-20261130'],
    'phasecoder':['phasecoder-independent','phasecoder-gpu'],
    'spatex':['arraydps','community-september-2025','data-alignment','moss-independent']
}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copyout(cmd,p):
    with p.open('xb') as f:subprocess.run(cmd,stdout=f,check=True);f.flush();os.fsync(f.fileno())
def encode(tar,p):
    with tar.open('rb') as stream,p.open('xb') as f:
        subprocess.run([Z,'-q','-8','-T1','-c'],stdin=stream,stdout=f,check=True)
        f.flush();os.fsync(f.fileno())
def ram():
    return int(next(v.split()[1] for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:')))*1024
def main():
    dry=len(sys.argv)>1 and sys.argv[1]=='restore'
    for ref,others in groups.items():
        base=F/(ref+'.tar.zst')
        with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='baseline-bytecode-') as temp:
            tmp=Path(temp);reference=tmp/'base'
            for name in others:
                old=F/(name+'.tar.zst');delta=old.with_suffix('.zst.zpatch')
                if dry and (len(sys.argv)<3 or name!=sys.argv[2] or old.exists() or not delta.exists()):continue
                if not dry and (not old.is_file() or delta.exists()):continue
                if not dry and (ram()<38*2**30 or shutil.disk_usage(F).free<43_506_000_000):return
                if not reference.exists():copyout([Z,'-qdc',base],reference)
                target=tmp/'target';restored=tmp/'recovered';verified=tmp/'exact'
                if not dry:
                    copyout([Z,'-qdc',old],target)
                    candidate=tmp/'delta'
                    copyout([Z,'-q','-7','-T1','--long=27','--patch-from='+str(reference),'-c',target],candidate)
                    target.unlink()
                    if old.stat().st_size-candidate.stat().st_size<500000:
                        candidate.unlink();continue
                else:candidate=delta
                copyout([Z,'-qdc','--long=29','--patch-from='+str(reference),candidate],restored)
                encode(restored,verified);restored.unlink()
                if dry:
                    row=next(r for r in map(json.loads,records.read_text().splitlines()) if r['name']==name)
                    assert sha(verified)==row['sha256']
                    if shutil.disk_usage(F).free-verified.stat().st_size<43_500_000_000:raise SystemExit('insufficient restoration space')
                    shutil.copyfile(verified,old)
                    return
                s=old.stat();digest=sha(old)
                assert sha(verified)==digest and sha(base) and s.st_nlink==1
                verified.unlink()
                if shutil.disk_usage(F).free-candidate.stat().st_size<43_502_000_000:return
                with delta.open('xb') as out,candidate.open('rb') as inc:
                    shutil.copyfileobj(inc,out);out.flush();os.fsync(out.fileno())
                assert sha(candidate)==sha(delta)
                row=dict(time=time.time(),name=name,base=str(base),delta=str(delta),old=str(old),sha256=digest,
                         original_bytes=s.st_size,patch_bytes=delta.stat().st_size)
                with records.open('a') as f:print(json.dumps(row),file=f,flush=True);os.fsync(f.fileno())
                assert (s.st_ino,s.st_mtime_ns,s.st_size)==tuple(getattr(old.stat(),k) for k in ('st_ino','st_mtime_ns','st_size'))
                old.unlink();candidate.unlink()
                print(name,s.st_size-delta.stat().st_size,flush=True)
if __name__=='__main__':main()
