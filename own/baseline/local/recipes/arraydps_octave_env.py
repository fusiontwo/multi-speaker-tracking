"""Provision a private Octave runtime for MERL's original MATLAB data recipes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

import requests

ROOT = (Path(__file__).resolve().parents[1] / '.artifacts').resolve()
URL_BASE = 'https://archive.ubuntu.com/ubuntu/'


def main():
    runtime = ROOT / 'env/arraydps-merl-octave'
    if runtime.is_symlink():
        target=runtime.resolve()
        assert target.parent==Path(os.environ['XDG_RUNTIME_DIR']).resolve() and target.name.startswith('official-arraydps-octave-')
        target.mkdir(exist_ok=True)
    elif not runtime.exists():
        runtime.symlink_to(tempfile.mkdtemp(prefix='official-arraydps-octave-', dir=os.environ['XDG_RUNTIME_DIR']))
    cmd = ['apt-get', '-qq', '--print-uris', '--yes', '--no-install-recommends', 'install', 'octave', 'octave-signal']
    lines = subprocess.check_output(cmd, text=True).splitlines()
    lines += subprocess.check_output(['apt-get', '-qq', '--print-uris', 'download', 'octave-dev'], text=True).splitlines()
    jobs = [shlex.split(line) for line in lines if line.startswith("'")]

    package_names = sorted({job[1].split('_', 1)[0] for job in jobs})
    metadata = subprocess.check_output(['apt-cache', 'show', *package_names], text=True)
    sha_by_path = {}
    for paragraph in metadata.split('\n\n'):
        fields = dict(line.split(': ', 1) for line in paragraph.splitlines() if ': ' in line and not line.startswith(' '))
        if 'Filename' in fields and 'SHA256' in fields:
            sha_by_path[fields['Filename']] = fields['SHA256']
    receipts = runtime / 'verified-packages'
    receipts.mkdir(exist_ok=True)

    def download(job):
        url, name, length, digest = job
        filename = url.split('/pool/', 1)[1]
        from urllib.parse import unquote
        expected_sha = sha_by_path['pool/' + unquote(filename)]
        package, _, arch = name.removesuffix('.deb').split('_', 2)
        receipt = receipts / (name + '.json')
        if receipt.is_file():
            row = json.loads(receipt.read_text())
            assert row['sha256'] == expected_sha
            return None, row
        target = runtime / (name + '.tmp')
        mirrors = ['https://kr.archive.ubuntu.com/ubuntu/', URL_BASE, 'https://security.ubuntu.com/ubuntu/']
        source_url = url.replace('http://', 'https://', 1)
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected_sha:
            for attempt in range(6):
                source_url = mirrors[attempt % len(mirrors)] + 'pool/' + filename
                try:
                    response = requests.get(source_url, timeout=(20, 90))
                    response.raise_for_status()
                    content = response.content
                    if len(content) != int(length) or hashlib.sha256(content).hexdigest() != expected_sha:
                        raise ValueError('Mismatched package ' + name)
                    target.write_bytes(content)
                    break
                except (ValueError, requests.RequestException):
                    if attempt == 5:
                        raise
                    time.sleep(1 + attempt)
        return target, dict(package=package, filename=name, arch=arch, sha256=expected_sha, url=source_url)

    records = []
    with ThreadPoolExecutor(6) as pool:
        for target, record in pool.map(download, jobs):
            if target is not None:
                subprocess.run(['dpkg-deb', '-x', str(target), str(runtime)], check=True)
                (receipts / (record['filename'] + '.json')).write_text(json.dumps(record) + '\n')
                target.unlink()
            records.append(record)
            print(record['filename'], flush=True)
    (ROOT / 'docs/arraydps-octave-debs.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
