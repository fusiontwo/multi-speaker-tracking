"""Build and verify an isolated copy of the MeetEval version current at DiCoW publication."""
import base64
import csv
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

from packaging.version import Version
import requests

from dicow_runs import base, root


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    versions_url='https://pypi.org/pypi/meeteval/json'
    response=requests.get(versions_url,timeout=30)
    response.raise_for_status()
    releases=response.json()['releases']
    paper,=[r for r in json.loads((base/'evidence/paper-versions.json').read_bytes()) if r['model']=='dicow']
    date=datetime.fromisoformat(paper['compared_paper_submission'])
    available={v for v,fs in releases.items() if not Version(v).is_prerelease and any(not f['yanked'] and
               datetime.fromisoformat(f['upload_time_iso_8601'].replace('Z','+00:00'))<=date for f in fs)}
    assert max(available,key=Version)=='0.4.3'
    source,=[f for f in releases['0.4.3'] if f['packagetype']=='sdist']
    work=root/'staging/emma-meeteval-043'
    work.mkdir(exist_ok=True)
    archive=work/source['filename']
    if not archive.is_file():
        result=requests.get(source['url'],timeout=45)
        result.raise_for_status()
        assert sha(result.content)==source['digests']['sha256']
        archive.write_bytes(result.content)
    assert sha(archive.read_bytes())==source['digests']['sha256']
    python=root/'env/dicow-independent/bin/python'
    pip=[sys.executable,'-m','pip','--python',str(python)]
    build_command=pip+['wheel','--no-index','--no-cache-dir','--no-deps','--no-build-isolation','--wheel-dir',str(work),str(archive)]
    env=dict(os.environ,TMPDIR='/dev/shm',MAKEFLAGS='-j1',CFLAGS='-g0',CXXFLAGS='-g0')
    build_log=root/'logs/meeteval-043-build.log'
    if not list(work.glob('*.whl')):
        with build_log.open('w') as f:
            subprocess.run(build_command,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    wheel,=work.glob('*.whl')
    wheel_hash=sha(wheel.read_bytes())
    assert wheel_hash in build_log.read_text() and wheel.name in build_log.read_text()
    install=root/'env/emma-meeteval-043'
    install_command=pip+['install','--no-index','--no-cache-dir','--no-deps','--no-compile','--target',str(install),str(wheel)]
    if not install.exists():
        subprocess.run(install_command,env=env,check=True)
    files=[]
    with zipfile.ZipFile(wheel) as z, tarfile.open(archive) as ref:
        record,=[n for n in z.namelist() if n.endswith('.dist-info/RECORD')]
        for name,checksum,length in csv.reader(io.StringIO(z.read(record).decode())):
            if not name.startswith('meeteval/'):
                continue
            data=z.read(name)
            digest=hashlib.sha256(data).digest()
            assert checksum=='sha256='+base64.urlsafe_b64encode(digest).decode().rstrip('=') and len(data)==int(length)
            assert digest.hex()==sha((install/name).read_bytes())
            if name.endswith('.py'):
                assert data==ref.extractfile('meeteval-0.4.3/'+name).read()
            files.append(dict(path=name,sha256=digest.hex()))
    cfg=(root/'src/ts-asr/requirements.txt').read_bytes()
    assert b'meeteval==0.4.2' in cfg
    receipt=dict(package='meeteval',version='0.4.3',pypi_url=versions_url,as_of=paper['compared_paper_submission'],
                 published_before_submission=sorted(available,key=Version),source_url=source['url'],
                 sdist_sha256=source['digests']['sha256'],upload_time=source['upload_time_iso_8601'],wheel=wheel.name,
                 built_wheel_sha256=wheel_hash,build_log_sha256=sha(build_log.read_bytes()),build_command=build_command,
                 build_environment={k:env[k] for k in ('TMPDIR','MAKEFLAGS','CFLAGS','CXXFLAGS')},install_command=install_command,
                 installed_package_files=files,canonical_ts_asr_requirements_sha256=sha(cfg),
                 scope='Separate read-only scoring control. The archived public EMMA requirements did not pin MeetEval; the actual author installation is unknown.')
    dest=base/'evidence/inputs/meeteval-043-build.json'
    dest.write_text(json.dumps(receipt,indent=2)+'\n')
    print(wheel.name,len(files),wheel_hash)


if __name__=='__main__':
    main()
