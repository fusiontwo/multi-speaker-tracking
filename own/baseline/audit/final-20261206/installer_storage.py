"""Pack this baseline's local installer-only cache, keeping verified original bytes at their paths."""
import hashlib,json,os,shutil,sys,tarfile,tempfile,time,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
root=(d.parents[1]/'.artifacts').resolve()
cache=root/'env/dicow-official-torch270/.uv-cache'
base=root/'staging/build-cache-20261206'
mem=Path('/dev/shm/baseline-dicow-install-cache')
groups=[('numpy','archive-v0/EvfQ8KccvGlI7WQB'),('source-downloads','sdists-v11/pypi'),('index','simple-v28/pypi')]
groups.extend([('failed-lseend-index',str(root/'staging/lseend-independent-index-failed')),
               ('dixtral-build-sources',str(root/'staging/dixtral-rapidfuzz-cp312/regenerated')),
               ('bytecode-manifests',str(root/'staging/bytecode-20261205')),
               ('first-bytecode-manifest',str(root/'staging'))])
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hydrate(name,sub,packed):
    directory=mem/name
    directory.mkdir(parents=True,exist_ok=True)
    subprocess.run(['tar','--zstd','-xf',packed,'-C',directory],check=True)
    return directory
def run():
    restore=len(sys.argv)>1 and sys.argv[1]=='hydrate'
    base.mkdir(exist_ok=True);mem.mkdir(mode=0o700,exist_ok=True)
    for name,sub in groups:
        packed=base/('installer-'+name+'.tar.zst')
        manifest=base/('installer-'+name+'.json')
        if restore:
            if manifest.exists():hydrate(name,sub,packed)
            continue
        if time.time()>=1796583911:break
        available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
        psi=float(Path('/proc/pressure/memory').read_text().split('full avg10=')[1].split()[0])
        if available<38*2**20 or psi>=.1:break
        origin=cache/sub
        if manifest.exists() or not origin.is_dir():continue
        candidates=origin.glob('*.tar.json') if name=='bytecode-manifests' else [origin/'env-bytecode-20261126T0316.tar.json'] if name=='first-bytecode-manifest' else origin.rglob('*')
        paths=[p for p in candidates if p.is_file() and not p.is_symlink() and p.stat().st_nlink==1 and p.stat().st_uid==os.getuid()]
        if not paths:continue
        with tempfile.TemporaryDirectory(dir=mem) as tmp:
            archive=Path(tmp)/'archive.tar.zst'
            payload=Path(tmp)/'names'
            payload.write_bytes(b''.join(os.fsencode(str(p.relative_to(origin)))+b'\0' for p in paths))
            info={str(p.relative_to(origin)):[p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_blocks*512] for p in paths}
            subprocess.run(['tar','--zstd','-cf',archive,'-C',origin,'--null','--verbatim-files-from','-T',payload],check=True)
            if shutil.disk_usage(d).free-archive.stat().st_size<43_505_000_000:continue
            subprocess.run(['tar','--zstd','--compare','-f',archive,'-C',origin],check=True)
            with archive.open('rb') as inp,packed.open('xb') as out:
                shutil.copyfileobj(inp,out);out.flush();os.fsync(out.fileno())
            assert digest(packed)==digest(archive)
            decoded=hydrate(name,sub,packed)
            for p in paths:assert digest(p)==digest(decoded/p.relative_to(origin))
            manifest.write_text(json.dumps(dict(original_directory=str(origin),archive=str(packed),ram= str(decoded),files=info)))
            freed=0
            for p in paths:
                k=str(p.relative_to(origin));stat=p.stat()
                if [stat.st_ino,stat.st_size,stat.st_mtime_ns]!=info[k][:3] or stat.st_nlink!=1:continue
                link=p.with_name(p.name+'.storage-link');link.symlink_to(decoded/k);os.replace(link,p)
                freed+=info[k][3]
            with (d/'installer-storage.jsonl').open('a') as out:print(json.dumps(dict(at=time.time(),name=name,
                original=freed,archive=packed.stat().st_size,retained=len(paths),manifest=str(manifest))),file=out)
if __name__=='__main__':run()
