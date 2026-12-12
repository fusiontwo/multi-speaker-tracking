"""Store completed sides of newly evaluated meetings losslessly; leave their native views available in RAM."""
from collections import defaultdict
from pathlib import Path
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np

D=Path(__file__).resolve().parent
ROOT=D.parent/'diarizen-v2-followup/full-meeting'
BASE=D/'diarizen-storage'
MEM=Path('/dev/shm/baseline-final-diarizen-20261206')
START=1796541311
Z='/usr/bin/zstd'
def transform(data,width,inverse=False):
    aligned=len(data)//width*width
    matrix=np.frombuffer(data[:aligned],dtype=np.uint8)
    flat=(matrix.reshape(width,-1).T if inverse else matrix.reshape(-1,width).T).tobytes()
    return flat+data[aligned:]
def temporal(data,inverse=False):
    stream=io.BytesIO(data)
    if np.lib.format.read_magic(stream)!=(1,0):return None
    shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
    if fortran or dtype!=np.dtype('<f4') or len(shape)!=3:return None
    prefix=stream.tell()
    if inverse:
        packed=np.frombuffer(data,dtype=np.uint8,offset=prefix).reshape(4,shape[2],shape[0],shape[1])
        bits=packed.transpose(2,3,1,0).copy().view('<u4').reshape(shape)
        coded=bits[:,1:]
        bits[:,1:]=(coded>>1)^(np.uint32(0)-(coded&1))
        return data[:prefix]+np.cumsum(bits,axis=1,dtype='<u4').tobytes()
    values=np.frombuffer(data,dtype='<u4',offset=prefix).reshape(shape)
    bits=values.copy()
    differences=(values[:,1:]-values[:,:-1]).view('<i4')
    bits[:,1:]=((differences<<1)^(differences>>31)).view('<u4')
    return data[:prefix]+bits.view(np.uint8).reshape(*shape,4).transpose(3,2,0,1).tobytes()

def xor(a,b):
    return np.bitwise_xor(np.frombuffer(a,dtype=np.uint8),np.frombuffer(b,dtype=np.uint8)).tobytes()
def compressed(data):
    return subprocess.run([Z,'-q','-6','-T1','-c'],input=data,capture_output=True,check=True).stdout
def digest(data):
    return hashlib.sha256(data).hexdigest()
def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.pending')
    with tmp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def prior_for(side,uid,paths):
    if side!='comparison':return None
    release=ROOT/uid/'release'
    mark=release/'inference.json'
    if not mark.exists():return None
    attempt=json.loads(mark.read_bytes())['attempt']
    for v in paths:
        candidate=(release/'batch-cache' if v.parent.name=='batch-cache' else release/attempt)/v.name
        if candidate.is_file() and candidate.stat().st_size==v.stat().st_size:return candidate
    return None
def decode(meta):
    r=json.loads(meta.read_bytes())
    enc=subprocess.check_output([Z,'-qdc',meta.parent/r['blob']])
    data=temporal(enc,True) if r.get('encoding')=='temporal-zigzag' else transform(enc,r['width'],True)
    if r['base']:data=xor(data,(ROOT/r['base']).read_bytes())
    assert len(data)==r['bytes'] and digest(data)==r['sha256']
    return data
def link_current_batches():
    # Newly emitted captures and the native resumable batch are the same NPY.
    # Link as each pair finishes to avoid a second copy while the CPU side runs.
    for progress in ROOT.glob('*/*/attempt-*/progress.json'):
        if progress.stat().st_mtime<START or (progress.parent.parent/'score.json').exists():continue
        for p in progress.parent.glob('powerset-*.npy'):
            if p.is_symlink() or p.stat().st_mtime<START:continue
            batch=progress.parent.parent/'batch-cache'/p.name.replace('powerset-','seg-')
            proof=batch.with_suffix('.json')
            if not proof.is_file() or not batch.is_file() or p.samefile(batch):continue
            recorded=json.loads(proof.read_bytes())
            if p.stat().st_size!=batch.stat().st_size or digest(p.read_bytes())!=recorded['sha256']:continue
            tmp=p.with_suffix('.storage-hardlink')
            os.link(batch,tmp);os.replace(tmp,p)
def process(uid,side,partial=False):
    folder=ROOT/uid/side
    ready=folder/'score.json'
    if not partial and (not ready.exists() or ready.stat().st_mtime<START):return
    completed_inodes=set()
    if partial:
        for cache in (folder/'batch-cache').glob('*.npy'):
            if cache.is_symlink() or not cache.with_suffix('.json').is_file():continue
            status=cache.stat()
            if status.st_mtime>=START:completed_inodes.add((status.st_dev,status.st_ino))
        for attempt in folder.glob('attempt-*'):
            for name in ('hard_activity.npy','filtered_activity.npy'):
                capture=attempt/name
                if not capture.is_file() or capture.is_symlink():continue
                st=capture.stat()
                if not START<=st.st_mtime<time.time()-3:continue
                try:
                    matrix=np.load(capture,mmap_mode='r',allow_pickle=False)
                    complete=matrix.offset+matrix.nbytes==st.st_size
                    del matrix
                except (EOFError,OSError,ValueError):
                    continue
                if complete:completed_inodes.add((st.st_dev,st.st_ino))
        if not completed_inodes:return
    groups=defaultdict(list)
    for p in folder.rglob('*.npy'):
        if p.is_symlink() or p.stat().st_mtime<START:continue
        st=p.stat()
        inode=(st.st_dev,st.st_ino)
        if partial and inode not in completed_inodes:continue
        groups[inode].append(p)
    for group in groups.values():
        p=group[0]
        if not available_for_storage():return
        raw=p.read_bytes()
        if partial and any(q.parent.name=='batch-cache' for q in group):
            receipt=next(q.with_suffix('.json') for q in group if q.parent.name=='batch-cache')
            if digest(raw)!=json.loads(receipt.read_bytes())['sha256']:continue
        ref=prior_for(side,uid,group)
        width=4 if len(raw)%4==0 else 1
        best=compressed(transform(raw,width))
        base=None
        encoding='byte-shuffle'
        if not ref and any(q.name.startswith(('seg-','powerset-')) for q in group):
            encoded=temporal(raw)
            if encoded is not None:
                candidate=compressed(encoded)
                if len(candidate)<len(best):best=candidate;encoding='temporal-zigzag'
        if ref:
            other=compressed(transform(xor(raw,ref.read_bytes()),width))
            if len(other)<len(best):best=other;base=str(ref.relative_to(ROOT))
        h=digest(raw)
        out=BASE/uid/side
        meta=out/(h+'.json')
        previous=json.loads(meta.read_bytes()) if meta.exists() else None
        blob=out/(previous['blob'] if previous else h+('.t.zst' if encoding=='temporal-zigzag' else '.zst'))
        # Write the independent compressed representation before releasing any disk blocks.
        if shutil.disk_usage(ROOT).free-len(best)<43_500_000_000:return
        if not blob.exists():atomic(blob,best)
        names=[str(q.relative_to(ROOT)) for q in group]
        if previous:names=list(dict.fromkeys(previous['files']+names))
        row=dict(files=names,bytes=len(raw),sha256=h,width=width,encoding=encoding,base=base,blob=blob.name,stored=blob.stat().st_size)
        if previous:row=dict(previous,files=names)
        atomic(meta,json.dumps(row).encode())
        assert decode(meta)==raw
        target=MEM/uid/side/(h+'.npy')
        if not target.exists():atomic(target,raw)
        for q in group:
            loc=q.with_suffix('.storage-link')
            loc.symlink_to(target)
            os.replace(loc,q)
def hydrate():
    # Rebuild each stage from its permanent archive after reboot, following release before comparison.
    for uid in sorted(BASE.iterdir()) if BASE.is_dir() else []:
        for side in ('release','comparison'):
            for meta in (uid/side).glob('*.json'):
                r=json.loads(meta.read_bytes())
                target=MEM/uid.name/side/(r['sha256']+'.npy')
                if not target.is_file():atomic(target,decode(meta))
                for name in r['files']:
                    p=ROOT/name
                    if p.is_symlink() and p.resolve()==target and p.exists():continue
                    if p.is_symlink() or not p.exists():
                        tmp=p.with_suffix('.storage-link')
                        tmp.symlink_to(target);os.replace(tmp,p)
def available_for_storage():
    available=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024
    pressure=next(v for v in Path('/proc/pressure/memory').read_text().splitlines() if v.startswith('full '))
    psi=float(pressure.split()[1].split('=')[1])
    return available>=37*2**30 and psi<.1 and time.time()<START+12*3600-600

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='hydrate':
        hydrate()
    else:
        if not available_for_storage():sys.exit(0)
        # Keep compression off C1's physical cores 0–3 while the serial GPU queue is idle.
        # An admitted GPU job keeps its existing CPU reservation.
        services=Path('/sys/fs/cgroup/user.slice')/f'user-{os.getuid()}.slice'/f'user@{os.getuid()}.service/app.slice'
        gpu_jobs=('spx6','spgate6','phase6','pfix6','pgate6','prot6','gemma6','tail6','nemo6','stft6','dix6')
        if services.is_dir() and not any((services/f'baseline-dec05-{name}.service/cgroup.procs').is_file() for name in gpu_jobs):
            os.sched_setaffinity(0,{7})
        link_current_batches()
        for side in ('release','comparison'):
            for marker in sorted(ROOT.glob('*/'+side+'/score.json')):
                if marker.stat().st_mtime>=START:process(marker.parent.parent.name,side)

            for cache in ROOT.glob('*/'+side+'/batch-cache'):
                if not (cache.parent/'score.json').exists() and cache.stat().st_mtime>=START:
                    process(cache.parent.parent.name,side,partial=True)
