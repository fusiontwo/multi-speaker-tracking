"""Keep verified, durable lossless copies of newly downloaded raw files while serving the original bytes from tmpfs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
DATA=ROOT/'data'
STORE=ROOT/'staging/raw-inputs'
LIVE=Path(os.environ['XDG_RUNTIME_DIR'])/'speech-official-audio-cache'
parser=argparse.ArgumentParser()
parser.add_argument('dataset',choices=('phase-locata-task3','nsf-audio','ava-avd'))
args=parser.parse_args()
STORE.mkdir(exist_ok=True)
LIVE.mkdir(exist_ok=True,mode=0o700)
receipt=STORE/(args.dataset+'.json')

def sha(stream):
    return hashlib.file_digest(stream,'sha256').hexdigest()

with (STORE/(args.dataset+'.lock')).open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    records=json.loads(receipt.read_text()) if receipt.exists() else {}
    if args.dataset=='phase-locata-task3':
        expected={row['file']:row['sha256'] for row in json.loads((DATA/args.dataset/'eval-recording4.json').read_text())}
        files=[DATA/args.dataset/rel for rel in expected]
    elif args.dataset=='ava-avd':
        lock=json.loads((Path(__file__).resolve().parents[1]/'locks/ava-avd.json').read_text())
        expected={'annotations.tar.gz':lock['annotation_sha256']}
        files=[DATA/args.dataset/'annotations.tar.gz']
    else:
        hub=json.loads((Path(__file__).resolve().parents[1]/'locks/nsf-audio.json').read_text())
        expected={r['rfilename']:r['lfs']['sha256'] for r in hub['files'] if r['rfilename'].endswith('.wav')}
        files=[DATA/args.dataset/rel for rel in expected]
        assert len(files)==160
    for path in sorted(files):
        rel=str(path.relative_to(DATA/args.dataset))
        digest=expected[rel]
        assert len(digest)==64 and path.parent.resolve().is_relative_to(DATA/args.dataset)
        packed=STORE/(digest+'.zst')
        live=LIVE/digest
        if path.is_symlink():
            assert path.readlink()==live and packed.is_file()
        else:
            assert path.is_file() and path.stat().st_nlink==1
            with path.open('rb') as f:
                assert sha(f)==digest
        if not packed.is_file():
            with tempfile.NamedTemporaryFile(dir=STORE) as tmp:
                subprocess.run(['zstd','-q','-5','-c',str(path)],stdout=tmp,check=True)
                tmp.flush()
                with subprocess.Popen(['zstd','-q','-d','-c',tmp.name],stdout=subprocess.PIPE) as verify:
                    assert sha(verify.stdout)==digest and verify.wait()==0
                os.link(tmp.name,packed)
        if not live.is_file():
            with tempfile.NamedTemporaryFile(dir=LIVE) as tmp:
                subprocess.run(['zstd','-q','-d','-c',str(packed)],stdout=tmp,check=True)
                tmp.flush()
                with open(tmp.name,'rb') as check:
                    assert sha(check)==digest
                os.link(tmp.name,live)
        if not path.is_symlink():
            link=path.with_name(path.name+'.cache-link')
            link.symlink_to(live)
            link.replace(path)
        records[rel]=dict(raw_sha256=digest,raw_bytes=live.stat().st_size,archive=str(packed.relative_to(ROOT)),archive_bytes=packed.stat().st_size)
        tmp=receipt.with_suffix('.partial')
        tmp.write_text(json.dumps(records,indent=2)+'\n')
        tmp.replace(receipt)
    print(args.dataset,len(records),sum(r['raw_bytes']-r['archive_bytes'] for r in records.values()),'durable bytes recovered',flush=True)
