"""Expose the exact embedded MMAU WAV files from the pinned local Parquet archive."""
import argparse
import errno
import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from evaluation.io import digest, read_jsonl
from scripts.fetch_mmau import SHA, SIZE
from scripts.serial_experiments import save

BASE=Path('data_external/mmau')
ARCHIVE=BASE/'test_mini.parquet'
ROOT=Path('results/mmau_audio_view')
MOUNT=ROOT/'audio'
UNIT='multispeaker-mmau-audio.service'


def native_roster():
    source=json.loads((BASE/'provenance.json').read_text())
    if digest(BASE/'audio_manifest.jsonl')!=source['audio_manifest_sha256'] or ARCHIVE.stat().st_size!=SIZE or digest(ARCHIVE)!=SHA:
        raise ValueError('Original MMAU source or manifest changed')
    entries={r['id']+'.wav':r for r in read_jsonl(BASE/'audio_manifest.jsonl')}
    archive=pq.ParquetFile(ARCHIVE,pre_buffer=False)
    index={}
    for i in range(archive.num_row_groups):
        attrs=archive.read_row_group(i,columns=['other_attributes'],use_threads=False)[0].to_pylist()
        for row,metadata in enumerate(attrs):
            name=json.loads(metadata)['id']+'.wav'
            if name in index or name not in entries:raise ValueError('Conflicting native audio identity')
            index[name]=(i,row)
    if set(index)!=set(entries) or len(entries)!=1000:raise ValueError('MMAU roster mismatch')
    return archive,entries,index


def serve():
    dependency=sorted(Path('.runtime/archive_access/lib').glob('python*/site-packages/mfusepy.py'))
    if len(dependency)!=1:raise ValueError('Expected installed pure Python FUSE binding')
    spec=importlib.util.spec_from_file_location('mfusepy',dependency[0])
    fu=importlib.util.module_from_spec(spec);spec.loader.exec_module(fu)
    pa.set_memory_pool(pa.system_memory_pool())
    archive,entries,index=native_roster()
    original_mtime=ARCHIVE.stat().st_mtime

    class Audio(fu.Operations):
        def __init__(self):
            self.group=None;self.batches=None;self.column=None;self.first=0
            self.data=None;self.name=None

        def getattr(self,path,fh=None):
            mode=stat.S_IFDIR|0o555 if path=='/' else stat.S_IFREG|0o444
            if path!='/' and path[1:] not in entries:raise fu.FuseOSError(errno.ENOENT)
            return dict(st_mode=mode,st_nlink=2 if path=='/' else 1,st_size=0 if path=='/' else entries[path[1:]]['bytes'],
                        st_uid=os.getuid(),st_gid=os.getgid(),st_mtime=original_mtime)

        def readdir(self,path,fh):
            return ['.','..',*index]

        def open(self,path,flags):
            if flags&os.O_ACCMODE:raise fu.FuseOSError(errno.EROFS)
            if path[1:] not in entries:raise fu.FuseOSError(errno.ENOENT)
            return 0

        def read(self,path,size,offset,fh):
            name=path[1:]
            if self.name!=name:
                i,row=index[name]
                self.data=None
                if self.group!=i or row<self.first:
                    self.column=None;self.batches=None;self.first=0;self.group=i
                    self.batches=archive.iter_batches(row_groups=[i],columns=['context.bytes'],batch_size=2,use_threads=False)
                while self.column is None or row>=self.first+len(self.column):
                    if self.column is not None:self.first+=len(self.column)
                    self.column=None
                    self.column=next(self.batches)[0]
                data=self.column[row-self.first]['bytes'].as_py()
                if len(data)!=entries[name]['bytes'] or hashlib.sha256(data).hexdigest()!=entries[name]['sha256']:
                    raise fu.FuseOSError(errno.EIO)
                self.name=name;self.data=data
            return self.data[offset:offset+size]
    fu.FUSE(Audio(),str(MOUNT.resolve()),foreground=True,ro=True,nothreads=True,fsname='MMAU-original-parquet')


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['serve','ready','place','restore'])
    mode=p.parse_args().command
    if mode=='serve':serve();return
    if mode=='ready':
        for _ in range(200):
            if os.path.ismount(MOUNT):return
            time.sleep(.1)
        raise RuntimeError('Read-only view did not mount')
    ROOT.mkdir(exist_ok=True,parents=True);MOUNT.mkdir(exist_ok=True)
    archive,entries,index=native_roster()
    if mode=='restore':
        # Read Parquet directly even if the mount is unavailable after a restart.
        for i in range(archive.num_row_groups):
            for batch in archive.iter_batches(row_groups=[i],columns=['other_attributes','context'],batch_size=4,use_threads=False):
                for r in batch.to_pylist():
                    name=json.loads(r['other_attributes'])['id']+'.wav';dest=Path(entries[name]['audio_path'])
                    if not dest.is_symlink() and dest.exists():
                        if digest(dest)!=entries[name]['sha256']:raise ValueError('Existing derived file differs')
                        continue
                    data=r['context']['bytes']
                    if hashlib.sha256(data).hexdigest()!=entries[name]['sha256']:raise ValueError('Archive changed')
                    temp=dest.with_suffix('.restoring');temp.write_bytes(data);temp.replace(dest)
        return
    subprocess.run(['systemctl','--user','enable','--now',str(Path('configs/systemd',UNIT).resolve())],check=True)
    if not os.path.ismount(MOUNT):raise ValueError('Offline view unavailable')
    # Validate every source and every mounted destination before replacing any derived copy.
    for n in index:
        r=entries[n]
        if digest(r['audio_path'])!=r['sha256'] or digest(MOUNT/n)!=r['sha256']:raise ValueError('MMAU byte identity failure')
    for n in index:
        dest=Path(entries[n]['audio_path']);target=(MOUNT/n).resolve()
        if dest.is_symlink():
            if dest.resolve()!=target:raise ValueError('Unexpected audio symlink')
        else:
            tmp=dest.with_suffix('.relocating');tmp.symlink_to(os.path.relpath(target,dest.parent));tmp.replace(dest)
    for n in index:
        if digest(entries[n]['audio_path'])!=entries[n]['sha256']:raise ValueError('Placed path differs')
    save(ROOT/'placement.json',dict(files=len(index),native_audio_bytes=sum(v['bytes'] for v in entries.values()),
         parquet_sha256=SHA,parquet_bytes=SIZE,manifest_sha256=digest(BASE/'audio_manifest.jsonl'),
         original_paths_verified=True,mounted_every_byte_verified=True,reader_sha256=digest(__file__),
         restore='.venv/bin/python -m scripts.mmau_audio_view restore',
         scope='Only this workspace-generated extracted audio cache. The original local Parquet archive and four user-supplied datasets are untouched.'))


if __name__=='__main__':
    main()
