"""Store repeated native NSD windows losslessly while preserving their exact NPZ byte stream."""
import argparse
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import time
import zipfile

from evaluation.io import digest
from scripts.serial_experiments import save

BASE=Path(__file__).resolve().parents[1]
ORIGINAL=BASE/'results/metrics/nsd_full_cohort'
ROOT=BASE/'results/nsd_window_archive'
VIEW=ROOT/'view'
MANIFEST=ROOT/'manifest.json'
UNIT='multispeaker-nsd-windows.service'
ZSTD='/usr/bin/zstd'


def rebuild(entry,output):
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True) as restored:
        for name,h in entry['members'].items():
            source=ROOT/entry['key']/(name+'.zst')
            if digest(source)!=h:raise IOError('Archived NSD window array changed')
            with subprocess.Popen([ZSTD,'-q','-d','-c',str(source)],stdout=subprocess.PIPE) as decoder:
                with restored.open(name,'w',force_zip64=True) as dest:
                    shutil.copyfileobj(decoder.stdout,dest,1024*1024)
                if decoder.wait():raise IOError('Could not restore archived native NPY')
    output.seek(0)
    h=hashlib.file_digest(output,'sha256').hexdigest()
    if h!=entry['sha256']:raise IOError('Restored native NPZ differs from the original inference input')
    output.seek(0)


def archive():
    ROOT.mkdir(exist_ok=True);VIEW.mkdir(exist_ok=True)
    roster=sorted(p for split in ('dev','test') for p in (ORIGINAL/split).glob('[0-9][0-9][0-9]/nsd/windows.npz'))
    if len(roster)!=60:raise ValueError('Expected all 60 completed primary NSD frontends')
    entries={}
    for p in roster:
        name='_'.join(p.relative_to(ORIGINAL).parts[:2])
        folder=ROOT/name;folder.mkdir(exist_ok=True)
        native=p.with_name('probabilities.npz.json')
        expected=json.loads(native.read_text())['input_sha256']
        receipt=folder/'receipt.json'
        if not receipt.exists():
            if p.is_symlink() or digest(p)!=expected:raise ValueError('Unverified original NSD model input')
            members={};size=0
            with zipfile.ZipFile(p) as original:
                for member in original.namelist():
                    if Path(member).name!=member or not member.endswith('.npy'):raise ValueError('Unexpected original NPZ member')
                    target=folder/(member+'.zst');tmp=target.with_suffix('.part')
                    with original.open(member) as inp,tmp.open('wb') as out:
                        with subprocess.Popen([ZSTD,'-q','-6','-T1','-c'],stdin=subprocess.PIPE,stdout=out) as compressor:
                            shutil.copyfileobj(inp,compressor.stdin,1024*1024)
                            compressor.stdin.close()
                            if compressor.wait():raise OSError('NSD window compression failed')
                        out.flush();os.fsync(out.fileno())
                    tmp.replace(target);members[member]=digest(target);size+=target.stat().st_size
            d=dict(key=name,original=str(p.relative_to(BASE)),sha256=expected,bytes=p.stat().st_size,
                   compressed_bytes=size,members=members,inference_receipt_sha256=digest(native))
            with tempfile.TemporaryFile(dir='/dev/shm') as f:rebuild(d,f)
            save(receipt,d)
        d=json.loads(receipt.read_text())
        if d['sha256']!=expected or d['inference_receipt_sha256']!=digest(native):raise ValueError('Changed native receipt')
        entries[name+'.npz']=d
        if len(entries)%10==0:print('Verified',len(entries),'original inputs',flush=True)
    save(MANIFEST,dict(files=entries,original_bytes=sum(r['bytes'] for r in entries.values()),
                       compressed_bytes=sum(r['compressed_bytes'] for r in entries.values()),zstd=ZSTD))


def serve():
    dependency=list((BASE/'.runtime/archive_access/lib').glob('python*/site-packages/mfusepy.py'))
    if len(dependency)!=1:raise ValueError('Missing project FUSE dependency')
    spec=importlib.util.spec_from_file_location('mfusepy',dependency[0])
    fu=importlib.util.module_from_spec(spec);spec.loader.exec_module(fu)
    entries=json.loads(MANIFEST.read_text())['files']
    mtime=MANIFEST.stat().st_mtime

    class Windows(fu.Operations):
        def __init__(self):
            self.cached=None;self.buffer=None

        def getattr(self,path,fh=None):
            folder=path=='/'
            if not folder and path[1:] not in entries:raise fu.FuseOSError(errno.ENOENT)
            return dict(st_mode=stat.S_IFDIR|0o555 if folder else stat.S_IFREG|0o444,st_nlink=2 if folder else 1,
                        st_size=0 if folder else entries[path[1:]]['bytes'],st_uid=os.getuid(),st_gid=os.getgid(),st_mtime=mtime)

        def readdir(self,path,fh):
            return ['.','..',*entries]

        def open(self,path,flags):
            if flags&os.O_ACCMODE:raise fu.FuseOSError(errno.EROFS)
            if path[1:] not in entries:raise fu.FuseOSError(errno.ENOENT)
            return 0

        def read(self,path,size,offset,fh):
            name=path[1:]
            if self.cached!=name:
                if self.buffer:self.buffer.close()
                self.cached=None;self.buffer=tempfile.TemporaryFile(dir='/dev/shm')
                rebuild(entries[name],self.buffer);self.cached=name
            self.buffer.seek(offset)
            return self.buffer.read(size)

        def destroy(self,path):
            if self.buffer:self.buffer.close()

    fu.FUSE(Windows(),str(VIEW),foreground=True,ro=True,nothreads=True,fsname='verified-nsd-windows')


def place(restore=False):
    manifest=json.loads(MANIFEST.read_text())
    if not restore:
        subprocess.run(['systemctl','--user','enable','--now',str(BASE/'configs/systemd'/UNIT)],check=True)
        if not os.path.ismount(VIEW):raise ValueError('Offline NSD window view unavailable')
    for name,r in manifest['files'].items():
        p=BASE/r['original'];tmp=p.with_suffix('.placing')
        if restore:
            if p.is_symlink():
                with tmp.open('w+b') as f:rebuild(r,f);f.flush();os.fsync(f.fileno())
                tmp.replace(p)
        else:
            if digest(VIEW/name)!=r['sha256']:raise IOError('Mounted NPZ verification failed')
            if p.is_symlink():
                if p.resolve()!=VIEW/name:raise ValueError('Unexpected existing link')
            else:
                if digest(p)!=r['sha256']:raise IOError('Original NPZ verification failed')
                if tmp.is_symlink():tmp.unlink()
                tmp.symlink_to(os.path.relpath(VIEW/name,p.parent));tmp.replace(p)
        if digest(p)!=r['sha256']:raise IOError('Changed placed NPZ')
    save(ROOT/('restored.json' if restore else 'placement.json'),dict(files=len(manifest['files']),
        original_bytes=manifest['original_bytes'],archive_bytes=manifest['compressed_bytes'],
        manifest_sha256=digest(MANIFEST),driver_sha256=digest(__file__),
        scope='Only completed NSD inference input arrays from 60 original recordings. All 60 original model-input checksums must match the visible path. Ordinary files can be restored independently from the local zstd members.'))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['archive','serve','ready','place','restore']);mode=p.parse_args().command
    if mode=='archive':archive()
    elif mode=='serve':serve()
    elif mode=='ready':
        for _ in range(150):
            if os.path.ismount(VIEW):return
            time.sleep(.1)
        raise OSError('NSD view did not mount')
    else:place(mode=='restore')


if __name__=='__main__':
    main()
