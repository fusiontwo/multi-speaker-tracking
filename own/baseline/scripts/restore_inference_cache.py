"""Rehydrate only the frozen inference dependency requested, comparing all original SHA256s."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import requests
from evaluation.io import digest
from scripts.acquire_libricss_asr import Confirmation, URL
import zipfile


def verified_copy(url, destination, sha, session, google=False):
    if destination.is_file() and digest(destination) == sha:
        return
    with session.get(url, stream=True, timeout=(15,90)) as initial:
        initial.raise_for_status()
        response = initial
        if google and 'text/html' in initial.headers.get('Content-Type',''):
            parser = Confirmation()
            parser.feed(initial.text)
            if not (parser.action or '').startswith('https://drive.usercontent.google.com/'):
                raise ValueError('Missing official Drive confirmation')
            response = session.get(parser.action, params=parser.inputs, stream=True, timeout=(15,90))
        with response, destination.with_suffix('.partial').open('wb') as output:
            response.raise_for_status()
            for chunk in response.iter_content(2**20):
                output.write(chunk)
        partial = Path(output.name)
        if digest(partial) != sha:
            raise ValueError(f'Original hash mismatch for {destination.name}')
        partial.replace(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('asset', choices=['whisper','kaldi'])
    asset = parser.parse_args().asset
    if asset == 'whisper':
        receipt = json.loads(Path('results/logs/patse_whisper_cache.json').read_text())
        dest = Path(receipt['location'])
        cfg = json.loads(Path('configs/patse_asr.json').read_text())
        base = 'https://huggingface.co/{}/resolve/{}/'.format(cfg['repository'],cfg['revision'])
    else:
        receipt = json.loads(Path('results/logs/libricss_original_asr_acquisition.json').read_text())
        dest = Path(receipt['cache'])
    dest.mkdir(exist_ok=True, parents=True)
    with requests.Session() as session:
        if asset == 'whisper':
            for name, sha in receipt['files'].items():
                verified_copy(base+name,dest/name,sha,session)
        else:
            files = receipt['files']
            bad = [k for k,v in files.items() if not (dest/k).is_file() or digest(dest/k) != v['sha256']]
            if bad:
                if shutil.disk_usage(dest).free < receipt['bytes']+sum(files[k]['bytes'] for k in bad)+4*1024**3:
                    raise OSError('Insufficient staging capacity')
                archive=dest/'libri_AM.zip'
                verified_copy(URL,archive,receipt['sha256'],session,google=True)
                with zipfile.ZipFile(archive) as package:
                    for key in bad:
                        path = dest/key
                        if not path.resolve().is_relative_to(dest.resolve()):
                            raise ValueError('Invalid receipt path')
                        path.parent.mkdir(exist_ok=True, parents=True)
                        with package.open(key) as source, path.with_suffix('.partial').open('wb') as out:
                            shutil.copyfileobj(source,out)
                        if digest(out.name) != files[key]['sha256']:
                            raise ValueError(key)
                        Path(out.name).replace(path)
                archive.unlink()
    (dest/'verified_recovery.json').write_text(json.dumps(dict(asset=asset, verified_files=len(receipt['files']),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))+'\n')


if __name__ == '__main__':
    main()
