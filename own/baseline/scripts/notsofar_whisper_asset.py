"""Stage only the native organizer ASR weight, checking the original Whisper release SHA."""
from pathlib import Path
import shutil
import requests
from evaluation.io import digest
from scripts.serial_experiments import save
from scripts.restore_inference_cache import link_verified_asset

CACHE=Path('/dev/shm/multispeaker_native_whisper')
HASH='e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb'
URL='https://openaipublic.azureedge.net/main/whisper/models/'+HASH+'/large-v3.pt'
BYTES=3087371615


def main():
    if URL not in Path('vendor/whisper/whisper/__init__.py').read_text():raise ValueError('Source release changed')
    CACHE.mkdir(exist_ok=True)
    file=CACHE/'large-v3.pt';part=file.with_suffix('.part')
    link_verified_asset(Path('checkpoints/native_whisper/large-v3.pt'), file, HASH)
    if not file.is_file():
        offset=part.stat().st_size if part.is_file() else 0
        need=BYTES-offset
        mem=int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])*1024
        if need<0 or shutil.disk_usage(CACHE).free<need+5*1024**3 or mem<need+16*1024**3:
            raise OSError('Insufficient safe capacity to stage the native ASR weight')
        if need:
            with requests.get(URL,headers={'Range':f'bytes={offset}-','Accept-Encoding':'identity'},stream=True,timeout=(15,90)) as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {offset}-{BYTES-1}/{BYTES}':raise ValueError('Publisher range mismatch')
                with part.open('ab') as f:
                    for block in r.iter_content(2**20):f.write(block)
        if part.stat().st_size!=BYTES or digest(part)!=HASH:raise ValueError('Native publisher weight failed verification')
        part.replace(file)
    if digest(file)!=HASH:raise ValueError('Previous download changed')
    save(CACHE/'ready.json',dict(weight_sha256=HASH,bytes=BYTES,release=URL,source_sha256=digest('vendor/whisper/whisper/__init__.py')))


if __name__=='__main__':main()
