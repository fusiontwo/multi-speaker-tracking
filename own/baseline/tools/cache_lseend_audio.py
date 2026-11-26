"""Keep byte-exact LS-EEND 8 kHz input archives available from lossless durable audio."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

ROOT=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
STORE=ROOT/'staging/lseend-audio'
SPLITS={'ls-ami-dev':18,'ls-ami-main':16}


def live_path(folder, filename):
    cache=Path('/dev/shm') if folder=='ls-ami-main' else Path(os.environ['XDG_RUNTIME_DIR'])
    return cache/f'official-lseend-audio-{os.getuid()}'/folder/filename


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def cached_outputs():
    rows={}
    for receipt in STORE.glob('*/*.wav.json'):
        folder=receipt.parent.name
        assert folder in SPLITS
        record=json.loads(receipt.read_text())
        wav=receipt.name.removesuffix('.json')
        output=Path('outputs')/folder/(wav+'.zst')
        flac=receipt.with_name(wav+'.flac')
        assert record['output']==str(output) and record['flac']==str(flac.relative_to(ROOT))
        rows[str(output)]=record,live_path(folder,output.name)
    return rows


def parts(wav):
    data=wav.read_bytes()
    assert data[:4]==b'RIFF' and data[8:12]==b'WAVE'
    offset=12
    while offset+8<=len(data):
        name,size=struct.unpack_from('<4sI',data,offset)
        begin=offset+8
        end=begin+size
        assert end<=len(data)
        if name==b'data':
            return data[:begin].hex(),data[end:].hex()
        offset=end+size%2
    raise ValueError(f'No WAV data chunk in {wav}')


def restore(flac, record, scratch):
    assert sha(flac)==record['flac_sha256']
    wav=scratch/'restored.wav'
    with wav.open('wb') as output:
        output.write(bytes.fromhex(record['header']))
        output.flush()
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',flac,'-f','s16le','-'],stdout=output,check=True)
        output.seek(0,os.SEEK_END)
        output.write(bytes.fromhex(record['suffix']))
    assert sha(wav)==record['wav_sha256']
    packed=scratch/'restored.wav.zst'
    subprocess.run(['zstd','-q','-7','-T1',wav,'-o',packed],check=True)
    assert packed.stat().st_size==record['bytes'] and sha(packed)==record['sha256']
    return packed


def cache(folder, receipt):
    meta=json.loads(receipt.read_text())
    packed=ROOT/'outputs'/folder/(meta['original']+'.zst')
    durable=STORE/folder
    durable.mkdir(parents=True,exist_ok=True)
    lockfile=durable/(meta['original']+'.json')
    flac=durable/(meta['original']+'.flac')
    live=live_path(folder,packed.name)
    live.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as scratch_dir:
        scratch=Path(scratch_dir)
        if lockfile.exists():
            record=json.loads(lockfile.read_text())
            assert record['sha256']==meta['compressed_sha256'] and record['wav_sha256']==meta['original_sha256']
            assert sha(flac)==record['flac_sha256']
        else:
            assert packed.is_file() and not packed.is_symlink() and sha(packed)==meta['compressed_sha256']
            original=scratch/'input.wav'
            subprocess.run(['zstd','-qd',packed,'-o',original],check=True)
            assert original.stat().st_size==meta['original_bytes'] and sha(original)==meta['original_sha256']
            header,suffix=parts(original)
            with tempfile.TemporaryDirectory(dir=durable) as d:
                new=Path(d)/'raw.flac'
                subprocess.run(['ffmpeg','-nostdin','-v','error','-i',original,'-c:a','flac','-compression_level','12',new],check=True)
                assert new.stat().st_size<packed.stat().st_size
                record=dict(output=str(packed.relative_to(ROOT)),bytes=packed.stat().st_size,sha256=meta['compressed_sha256'],
                            wav_sha256=meta['original_sha256'],flac=str(flac.relative_to(ROOT)),flac_sha256=sha(new),
                            flac_bytes=new.stat().st_size,header=header,suffix=suffix)
                restored=restore(new,record,scratch)
                new.replace(flac)
                temp=Path(d)/'receipt.json'
                temp.write_text(json.dumps(record,indent=2)+'\n')
                temp.replace(lockfile)
        if not live.is_file():
            restored=scratch/'restored.wav.zst'
            if not restored.is_file():
                restored=restore(flac,record,scratch)
            with tempfile.NamedTemporaryFile(dir=live.parent,delete=False) as handle:
                temp=Path(handle.name)
            try:
                shutil.copyfile(restored,temp)
                assert sha(temp)==record['sha256']
                temp.replace(live)
            finally:
                temp.unlink(missing_ok=True)
        assert live.is_file() and not live.is_symlink() and sha(live)==record['sha256']
        if packed.is_symlink():
            assert packed.resolve()==live
        else:
            assert sha(packed)==record['sha256']
            with tempfile.TemporaryDirectory(dir=packed.parent) as d:
                link=Path(d)/packed.name
                link.symlink_to(live)
                link.replace(packed)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('splits',nargs='+',choices=SPLITS)
    args=parser.parse_args()
    STORE.mkdir(exist_ok=True)
    with (STORE/'cache.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for folder in args.splits:
            receipts=sorted((ROOT/'outputs'/folder).glob('*.wav.sha256.json'))
            assert len(receipts)==SPLITS[folder] and (ROOT/'outputs'/folder/'score.json').is_file()
            for receipt in receipts:
                row=cache(folder,receipt)
                print(row['output'],row['bytes']-row['flac_bytes'],flush=True)
