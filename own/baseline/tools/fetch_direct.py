"""Download the non-Hub releases from URLs in the authors' READMEs."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()


def get(record):
    name, url = record
    dest = ROOT / 'models' / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    part = dest.with_suffix('.partial')
    if not dest.exists():
        subprocess.run(['curl', '--fail', '--silent', '--show-error', '--location',
                        '--retry', '4', '--continue-at', '-', '--output', str(part), url], check=True)
        with zipfile.ZipFile(part) as archive:
            if archive.testzip() is not None:
                raise ValueError('archive CRC failure')
        part.replace(dest)
    with dest.open('rb') as src:
        digest = hashlib.file_digest(src, 'sha256').hexdigest()
    record = json.loads((BASE / 'locks/direct.json').read_text())[name]
    if (url, dest.stat().st_size, digest) != (record['url'], record['bytes'], record['sha256']):
        raise ValueError(f'Release changed: {name}')
    print(name, url, dest.stat().st_size, digest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['lseend', 'arraydps'])
    model = parser.parse_args().model
    if model == 'lseend':
        readme = (ROOT / 'src/lseend/LS-EEND/README.md').read_text()
        ids = dict(re.findall(r'\[([\w-]+\.ckpt)\]\(https://drive.google.com/file/d/([^/]+)/', readme))
        records = [(model + '/' + f, 'https://drive.usercontent.google.com/download?export=download&confirm=t&id=' + i) for f, i in ids.items()]
        if len(records) != 5:
            raise ValueError('unexpected LS-EEND release list')
    else:
        records = [(model + '/model_ckpt.pt',
                    'https://uofi.box.com/shared/static/eent06t4b4hdkjf0vgjzsqw8defa3xbn.pt')]
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(get, records))
