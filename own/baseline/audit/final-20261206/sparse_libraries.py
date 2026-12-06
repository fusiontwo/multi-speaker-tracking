"""Preserve the contents and independent inodes of installed ELF files while reclaiming zero extents."""
import json,os,shutil,subprocess,time
from pathlib import Path
d=Path(__file__).resolve().parent
root=(d.parents[1]/'.artifacts').resolve()
bases=[root/'staging/shm-relocated/dixtral-torch210-1000',root/'staging/shm-relocated/dixtral-torch210-1000-independent',root/'env/arraydps',root/'env/dicow-official-torch270',root/'env/dicow-official-torch270-b',root/'env/nemotron-official-cu12']
all_envs=root/'env'
bases.extend(sorted(v for v in all_envs.iterdir() if v.is_dir() and v not in bases))
seen=set()
receipt=d/'sparse-libraries.jsonl'
if receipt.is_file():
    for line in receipt.read_text().splitlines():
        previous=json.loads(line)
        path=Path(previous['path'])
        if previous['rc']==0 and path.is_file():seen.add(path.stat().st_ino)
limit=1796541311+12*3600-600
for base in bases:
    for p in base.rglob('*.so*'):
        if p.is_symlink() or not p.is_file():continue
        st=p.stat()
        if st.st_ino in seen or st.st_size<8_000_000 or st.st_uid!=os.getuid():continue
        seen.add(st.st_ino)
        if time.time()>limit or shutil.disk_usage(d).free>44_150_000_000:break
        avail=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))
        pressure=float(Path('/proc/pressure/memory').read_text().split('full avg10=')[1].split()[0])
        if avail<37*2**20 or pressure>=.1:continue
        with p.open('rb') as f:
            if f.read(4)!=b'\x7fELF':continue
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_SEQUENTIAL)
        r=subprocess.run(['fallocate','--dig-holes',p],capture_output=True)
        after=p.stat()
        assert st.st_size==after.st_size and st.st_ino==after.st_ino
        with (d/'sparse-libraries.jsonl').open('a') as f:print(json.dumps(dict(time=time.time(),path=str(p),released=(st.st_blocks-after.st_blocks)*512,rc=r.returncode)),file=f)
