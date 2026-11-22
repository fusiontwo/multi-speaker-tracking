"""Keep completed native prediction text readable at its original paths in a verified offline ZIP."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import time
import zipfile

from scripts.serial_experiments import save

M=Path('results/metrics')
ROOT=Path('results/prediction_archive')
ZIP=ROOT/'predictions.zip'
VIEW=ROOT/'view'
UNIT='multispeaker-prediction-archive.service'


def read(p):return json.loads(p.read_text())


def entries():
    files={}
    for corpus in ('beyond_der_aishell4','beyond_der_alimeeting'):
        base=M/corpus
        for name,sha in read(base/'complete.json')['prediction_receipts'].items():files[base/'predictions'/name]=sha
    base=M/'beyond_der_ramc_repack'
    for sid,rr in read(base/'complete.json')['receipts'].items():files[base/sid/'predictions.json']=rr['predictions.json']
    base=M/'beyond_der_voxconverse'
    for p in sorted(base.glob('*/complete.json')):
        for r in read(p)['outputs']:files[p.parent/(r['profile']+'.json')]=r['prediction_metric_sha256']
    for p in sorted((M/'beyond_der_ami').glob('*/*/complete.json')):
        for r in read(p)['receipts']:
            run=p.parent/r['profile'];files[run/'prediction.json']=r['prediction_sha256'];files[run/'turns.jsonl']=r['turns_sha256']
    for p in sorted((M/'beyond_der_local').glob('*/*/completion.json')):
        r=read(p)
        for name in ('predictions','utterances'):
            if name+'_sha256' in r:files[p.parent/(name+'.jsonl')]=r[name+'_sha256']
    if len(files)<900:raise ValueError('Incomplete independent score receipts')
    return files


def hash_stream(f):return hashlib.file_digest(f,'sha256').hexdigest()


def digest(path):
    with path.open('rb') as stream:return hash_stream(stream)


def verify_archive(files):
    with zipfile.ZipFile(ZIP) as archive:
        if {str(p) for p in files}!=set(archive.namelist()):raise ValueError('Archive roster differs')
        for p,h in files.items():
            with archive.open(str(p)) as stream:
                if hash_stream(stream)!=h:raise ValueError('Archived native prediction mismatch: '+str(p))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['pack','restore','ready']);a=parser.parse_args()
    if a.mode=='ready':
        for _ in range(200):
            if os.path.ismount(VIEW) and (VIEW/M/'beyond_der_aishell4/predictions').is_dir():return
            time.sleep(.1)
        raise RuntimeError('Read-only ZIP is not mounted')
    ROOT.mkdir(exist_ok=True);VIEW.mkdir(exist_ok=True)
    with (ROOT/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);files=entries()
        if a.mode=='restore':
            verify_archive(files)
            with zipfile.ZipFile(ZIP) as archive:
                for p,h in files.items():
                    if not p.is_symlink() and p.exists():
                        if p.is_file() and digest(p)==h:continue
                        raise ValueError('Conflicting plain file at '+str(p))
                    if p.is_symlink() and os.readlink(p)!=os.path.relpath(VIEW/p,p.parent):raise ValueError('Unrelated link at '+str(p))
                    info=archive.getinfo(str(p))
                    if shutil.disk_usage(ROOT).free<info.file_size+3*1024**3:raise OSError('More durable disk capacity needed to restore these redundant plain-text files')
                    tmp=p.with_suffix(p.suffix+'.restoring')
                    with archive.open(info) as src,tmp.open('wb') as f:
                        shutil.copyfileobj(src,f,1024**2);f.flush();os.fsync(f.fileno())
                    if digest(tmp)!=h:raise ValueError('Restored file differs')
                    tmp.replace(p)
            save(ROOT/'restored.json',dict(files=len(files),archive_sha256=digest(ZIP)))
            return
        if not ZIP.exists():
            temp=ROOT/'predictions.zip.tmp'
            with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as archive:
                for p,h in files.items():
                    if p.is_symlink() or not stat.S_ISREG(p.stat().st_mode) or digest(p)!=h:raise ValueError('Original result changed: '+str(p))
                    archive.write(p,str(p))
            with temp.open('rb') as f:os.fsync(f.fileno())
            temp.replace(ZIP)
        verify_archive(files)
        subprocess.run(['systemctl','--user','enable','--now',str(Path('configs/systemd',UNIT).resolve())],check=True)
        if not os.path.ismount(VIEW):raise ValueError('Offline archive filesystem unavailable')
        # First prove EVERY native result is readable in the mounted copy, before any replacement.
        rows=[]
        for p,h in files.items():
            if digest(p)!=h or digest(VIEW/p)!=h:raise ValueError('Native SHA256 differs: '+str(p))
            rows.append(dict(path=str(p),sha256=h,bytes=p.stat().st_size))
        save(ROOT/'inventory.json',dict(files=rows,zip_sha256=digest(ZIP),member_bytes=sum(r['bytes'] for r in rows),
            native_sources='Previously completed diarization outputs and their original score receipts. All four supplied datasets are outside this archive.'))
        for p in files:
            link=os.path.relpath(VIEW/p,p.parent)
            if p.is_symlink():
                if os.readlink(p)!=link:raise ValueError('Unrelated link')
                continue
            tmp=p.with_suffix(p.suffix+'.archive-link');tmp.unlink(missing_ok=True);tmp.symlink_to(link);tmp.replace(p)
        if any(not p.is_file() or p.stat().st_size!=r['bytes'] for p,r in zip(files,rows,strict=True)):raise ValueError('Incomplete archive placement')
        save(ROOT/'placement.json',dict(files=len(rows),logical_bytes=sum(r['bytes'] for r in rows),
            archive_bytes=ZIP.stat().st_size,inventory_sha256=digest(ROOT/'inventory.json'),
            automatic_mount=UNIT,restore='python3 -m scripts.compact_diarization_predictions restore'))


if __name__=='__main__':main()
