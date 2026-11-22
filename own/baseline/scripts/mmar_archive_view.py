"""Expose independently verified MMAR waveform bytes from the durable local author archive."""
import argparse
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import fcntl

from evaluation.io import digest, read_jsonl

ROOT = Path('data_external/mmar')
MOUNT = ROOT/'archive_view'
RECEIPT = ROOT/'archive_view.json'
TOOL = Path('.runtime/archive_access/bin/ratarmount')
ARCHIVE = ROOT/'mmar-audio.tar.gz'


def ensure_mount():
    try:
        MOUNT.stat()
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno != errno.ENOTCONN:
            raise
        # A dead read-only FUSE daemon leaves its mountpoint inaccessible.
        # Only detach the project process's own archive mount.
        location = str(MOUNT.absolute())
        owned = any(
            fields[0] == 'FuseMount' and fields[1] == location and fields[2] == 'fuse'
            and 'ro' in fields[3].split(',') and f'user_id={os.getuid()}' in fields[3].split(',')
            for fields in (line.split() for line in Path('/proc/self/mounts').read_text().splitlines())
        )
        if not owned:
            raise
        subprocess.run(['fusermount3', '-u', location], check=True)
    if os.path.ismount(MOUNT) and (MOUNT/'audio').is_dir():
        return
    MOUNT.mkdir(exist_ok=True)
    if not TOOL.exists():
        raise RuntimeError('Install ratarmount==1.3.0 and indexed_gzip in .runtime/archive_access or use --restore')
    subprocess.run([str(TOOL),'--index-file',str(ROOT/'seek_index.sqlite'),'-gs','16','-o','ro',
                    str(ARCHIVE),str(MOUNT)],check=True)
    if not os.path.ismount(MOUNT) or not (MOUNT/'audio').is_dir():
        raise OSError('Verified offline archive mount unavailable')


def ensure_audio():
    if RECEIPT.exists():
        ensure_mount()


def paths(row):
    target=Path(row['audio_path'])
    if target.parent!=ROOT/'audio' or target.suffix!='.wav':
        raise ValueError('Only the acquired MMAR extraction cache may be placed in its archive')
    return target,MOUNT/'audio'/target.name


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['place','mount','restore'])
    args=p.parse_args()
    with (ROOT/'archive_view.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prov=json.loads((ROOT/'provenance.json').read_text())
        if digest(ARCHIVE)!=prov['archive_sha256']:
            raise ValueError('Original durable MMAR package hash differs')
        rows=read_jsonl(ROOT/'audio_manifest.jsonl')
        if len(rows)!=1000 or digest(ROOT/'audio_manifest.jsonl')!=prov['audio_manifest_sha256']:
            raise ValueError('MMAR original inventory mismatch')
        if args.mode=='restore':
            wanted={paths(row)[0].name:row for row in rows}
            with tarfile.open(ARCHIVE,'r|gz') as stream:
                for m in stream:
                    name=Path(m.name)
                    if name.parent!=Path('audio') or name.name not in wanted or not m.isfile():continue
                    row=wanted.pop(name.name)
                    target,_=paths(row)
                    if target.is_file() and not target.is_symlink() and digest(target)==row['sha256']:continue
                    if shutil.disk_usage(ROOT).free<row['bytes']+256*1024**2:raise OSError('Space needed to restore complete duplicate WAVs')
                    tmp=target.with_suffix('.restoring')
                    with tmp.open('wb') as f:shutil.copyfileobj(stream.extractfile(m),f)
                    if digest(tmp)!=row['sha256']:raise ValueError('Original WAV restoration mismatch')
                    tmp.replace(target)
            if wanted:raise ValueError('Incomplete MMAR archive')
            if RECEIPT.exists():RECEIPT.rename(ROOT/f'archive_view_restored_{time.time_ns()}.json')
            return
        ensure_mount()
        if args.mode=='mount':return
        rows=sorted(rows,key=lambda item:paths(item)[0].name)
        # Verify every original cache and every archive member before replacing a single directory entry.
        for row in rows:
            target,view=paths(row)
            if digest(target)!=row['sha256'] or digest(view)!=row['sha256']:
                raise ValueError(f'MMAR bytes differ at {target}')
        result=dict(original_archive_sha256=prov['archive_sha256'],member_manifest_sha256=prov['audio_manifest_sha256'],
             files=len(rows),source_bytes=sum(r['bytes'] for r in rows),place='Only redundant project-downloaded extraction cache. Unmodified original archive is durable and available offline.',
             mount='scripts.mmar_archive_view mount',restore='scripts.mmar_archive_view restore')
        RECEIPT.write_text(json.dumps(result,indent=2)+'\n')
        for row in rows:
            target,view=paths(row)
            if target.is_symlink() and target.resolve()==view.resolve():continue
            tmp=target.with_suffix('.link')
            tmp.symlink_to(os.path.relpath(view,target.parent));tmp.replace(target)
        if not all(paths(row)[0].stat().st_size==row['bytes'] for row in rows):raise ValueError('Placement verification failed')
        print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
