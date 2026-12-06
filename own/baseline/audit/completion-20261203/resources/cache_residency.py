"""Measure public audio tmpfs residency without faulting in or modifying audio pages."""
import ctypes
import json
import os
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
DATA=(HERE.parents[2]/'.artifacts/data').resolve()
lib=ctypes.CDLL(None,use_errno=True)
lib.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
lib.mmap.restype=ctypes.c_void_p
lib.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p]
lib.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
page=os.sysconf('SC_PAGE_SIZE')

def residency(folder,pattern):
    totals=dict(files=0,logical_bytes=0,allocated_bytes=0,pages_in_ram=0,pages_out_of_ram=0,already_linked=0)
    for p in folder.glob(pattern):
        if p.is_symlink():
            totals['already_linked']+=1
            continue
        st=p.stat()
        length=st.st_size
        if length==0 or not p.is_file():
            continue
        with p.open('rb') as f:
            addr=lib.mmap(None,length,0,2,f.fileno(),0)
            if addr==ctypes.c_void_p(-1).value:raise OSError(ctypes.get_errno(),'mmap failed')
            pages=(length+page-1)//page
            info=(ctypes.c_ubyte*pages)()
            try:
                if lib.mincore(addr,length,info):raise OSError(ctypes.get_errno(),'mincore failed')
            finally:
                if lib.munmap(addr,length):raise OSError(ctypes.get_errno(),'munmap failed')
        present=sum(v&1 for v in info)
        totals['files']+=1
        totals['logical_bytes']+=length
        totals['allocated_bytes']+=st.st_blocks*512
        totals['pages_in_ram']+=present
        totals['pages_out_of_ram']+=pages-present
    return totals

if __name__=='__main__':
    quantities={}
    for key,folder,pattern in [('NSF160',Path(os.environ['XDG_RUNTIME_DIR'])/'speech-official-audio-cache','*'),
                               ('RAMC43',DATA/'ramc/audio','*.flac'),('NSF80',DATA/'nsf-close/mixed','*.flac'),
                               ('WHAM',DATA/'wham-test','*')]:
        quantities[key]=residency(folder,pattern)
    group=next(Path('/sys/fs/cgroup/user.slice').glob('user-*.slice/user@*.service/app.slice/app-official*speech.slice'))
    snap=dict(at=time.time(),page_bytes=page,inputs=quantities,swap_in_public_cache_cgroup=int((group/'memory.swap.current').read_text()),
              memory={k:int(v.split()[0])*1024 for k,v in (l.split(':') for l in Path('/proc/meminfo').read_text().splitlines()) if k in ('SwapTotal','SwapFree','MemAvailable')})
    with (HERE/'cache-residency.jsonl').open('a') as f:f.write(json.dumps(snap)+'\n')
    print({k:(v['files'],round(v['pages_out_of_ram']*page/2**30,3)) for k,v in quantities.items()})
