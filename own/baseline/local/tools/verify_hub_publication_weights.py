"""Compare the pinned model files with the publisher's public revisions at the benchmark dates."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import difflib
import hashlib
import json
import os
from pathlib import Path

import requests

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
models = json.loads((base/'locks/hub.json').read_text())
papers = {r['model']:r for r in json.loads((base/'evidence/paper-versions.json').read_text())}
credentials = Path(os.environ.get('HF_HOME',Path.home()/'.cache/huggingface'))/'token'


def examine(model):
    release = models[model]
    owner = release['id']
    url = 'https://huggingface.co/api/models/'+owner
    if model=='community':
        reference = 'Community-1 model card benchmark month, September 2025'
        instant = '2025-09-30T23:59:59+00:00'
    else:
        paper = papers['diarizen' if model in ('diarizen-v2','embedding') else model]
        reference,instant = paper['paper'],paper['compared_paper_submission']
    with requests.Session() as session:
        if model=='community':
            token = os.getenv('HF_TOKEN') or (credentials.read_text().strip() if credentials.is_file() else '')
            if token:
                session.headers['Authorization'] = 'Bearer '+token
        def get(url, **kwargs):
            response = session.get(url,timeout=30,**kwargs)
            response.raise_for_status()
            return response
        commits = get(url+'/commits/'+release['revision']).json()
        assert commits[0]['id']==release['revision']
        stamp = datetime.fromisoformat(instant)
        chosen = next(r for r in commits if datetime.fromisoformat(r['date'].replace('Z','+00:00'))<=stamp)
        revision = chosen['id']
        response = get(url+'/tree/'+revision,params={'recursive':'true'})
        entries = response.json()
        while 'next' in response.links:
            response = get(response.links['next']['url'])
            entries.extend(response.json())
        tree = {r['path']:r for r in entries if r['type']=='file'}
        changed = {}
        large_files = {}
        for name,current in release['files'].items():
            earlier = tree[name]
            if 'sha256' in current:
                assert earlier['lfs']['oid']==current['sha256'] and earlier['size']==current['bytes']
                large_files[name]=current['sha256']
            if earlier['oid']!=current['blob']:
                item = dict(publication_git_blob=earlier['oid'],pinned_git_blob=current['blob'])
                if name.endswith('.py'):
                    before = get(f'https://huggingface.co/{owner}/raw/{revision}/{name}').content
                    after = (root/'models'/model/name).read_bytes()
                    for data,blob in ((before,earlier['oid']),(after,current['blob'])):
                        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==blob
                    item['diff']=list(difflib.unified_diff(before.decode().splitlines(),after.decode().splitlines(),
                                                         fromfile=revision,tofile=release['revision'],lineterm=''))
                changed[name]=item
    assert large_files
    return model,dict(model=owner,reference=reference,as_of=instant,publication_revision=revision,
                      publication_revision_date=chosen['date'],pinned_revision=release['revision'],
                      checked_files=len(release['files']),lfs_sha256=large_files,changed_files=changed)


with ThreadPoolExecutor(max_workers=4) as pool:
    report=dict(pool.map(examine,models))
(base/'evidence/inputs/hub-publication-weights.json').write_text(json.dumps(report,indent=2)+'\n')
for model,r in report.items():
    print(model,len(r['lfs_sha256']),r['publication_revision'],list(r['changed_files']),flush=True)
