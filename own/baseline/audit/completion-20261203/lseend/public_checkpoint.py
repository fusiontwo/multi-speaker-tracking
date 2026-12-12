"""Compare the author's live AMI release to the local, scored checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import urllib.request
from datetime import datetime

here=Path(__file__).resolve().parent
root=here.parents[2]
repo=root/'.artifacts/src/lseend'
def git(*args):
    return subprocess.check_output(['git','-C',repo,*args],text=True).strip()
readme=git('show','HEAD:README.md')
line=next(s for s in readme.splitlines() if '1Zbc-8fXr_9kydjYS5SAeIaYDr6O1Ik74' in s and 'ami' in s.lower())
links=re.findall(r'\[([^\]]+)\]\(https://drive.google.com/file/d/([^/]+)/[^)]+\)',line)
ami=[key for label,key in links if label=='ami.ckpt']
assert len(ami)==2 and ami[0]==ami[1]
id=ami[0]
assert id=='1Zbc-8fXr_9kydjYS5SAeIaYDr6O1Ik74'
url=f'https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t'
parser = argparse.ArgumentParser()
parser.add_argument('--metadata-only', action='store_true')
metadata_only = parser.parse_args().metadata_only
if metadata_only:
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=12) as response:
        assert response.headers.get_content_type() == 'application/octet-stream'
    result = json.loads((here/'public-checkpoint.json').read_bytes())
    assert result['url'] == url and result['matches'] and result['bytes'] == int(response.headers['Content-Length'])
else:
    with urllib.request.urlopen(url,timeout=45) as response:
        assert response.headers.get_content_type()=='application/octet-stream'
        assert 'ami' in response.headers['Content-Disposition'].lower()
        h=hashlib.sha256()
        n=0
        while data:=response.read(2**19):
            h.update(data)
            n+=len(data)
        assert n==int(response.headers['Content-Length'])
    local=root/'.artifacts/models/lseend/ami.ckpt'
    with local.open('rb') as f: disk=hashlib.file_digest(f,'sha256').hexdigest()
    result=dict(at=datetime.now().astimezone().isoformat(),source=git('remote','get-url','origin'),head=git('rev-parse','HEAD'),
                readme_ami_row=line,url=url,content_disposition=response.headers['Content-Disposition'],bytes=n,
                published_sha256=h.hexdigest(),local_sha256=disk,matches=h.hexdigest()==disk and n==local.stat().st_size,
                configs=[s for s in git('ls-tree','-r','--name-only','HEAD').splitlines() if 'ami' in s.lower() and s.endswith(('.yaml','.yml'))],
                measurement='34 existing replays; equality here only establishes identity of the presently distributed checkpoint')
assert git('rev-parse','--is-shallow-repository') == 'false'
first = git('log','--all','--reverse','--format=%H','-S',id,'--','*README*').splitlines()[0]
old_readme = git('show',first+'^:LS-EEND/README.md')
release_readme = git('show',first+':LS-EEND/README.md')
assert id not in old_readme and any('AMI Dev' in row and id in row for row in release_readme.splitlines())
result['chronology'] = dict(
    checked_at=datetime.now().astimezone().isoformat(), http_method='HEAD' if metadata_only else 'GET',
    last_modified=response.headers['Last-Modified'], size=int(response.headers['Content-Length']),
    first_public_link_commit=first, link_committed_at=git('show','-s','--format=%cI',first),
    git_source='https://github.com/Audio-WestlakeU/FS-EEND/commit/'+first,
    paper_v1='https://arxiv.org/html/2410.06670v1', paper_date='2024-10-09', table='VII',
    original_DER={'dev':20.97,'eval':20.76},
    conclusion='The object metadata and first explicit AMI link both postdate the first reported scores. Neither date establishes when these tensors were trained or whether the authors evaluated different weights.')
p=here/'public-checkpoint.pending'
p.write_text(json.dumps(result,indent=2)+'\n')
p.replace(here/'public-checkpoint.json')
print(result['matches'],result['bytes'],result['published_sha256'],result['chronology']['last_modified'])
