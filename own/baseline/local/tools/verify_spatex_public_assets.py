"""Inspect the public manuscript attachment, author project trees and dataset catalogs for the archived SPATEX scenes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

import requests

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
gitapi='https://api.github.com'
owner='Wenanzhi'
article='https://arxiv.org/src/2611.03119v1'
github=f'{gitapi}/repos/{owner}/SPATEX'
historic='9f9f2b5fe55ddbe15522a45d574526f368a05c48'


def fetch(url):
    response=requests.get(url,timeout=30,headers={'User-Agent':'official-baseline-reproduction'})
    response.raise_for_status()
    return response


def sha(data):
    return hashlib.sha256(data).hexdigest()


def author_project(repo):
    tree_url=f"{repo['url']}/git/trees/{repo['default_branch']}?recursive=1"
    tree=fetch(tree_url).json()
    assert not tree['truncated']
    names=[r['path'] for r in tree['tree'] if r['type']=='blob']
    hits=[n for n in names if re.search(r'spatex|(?:^|/)pact(?:/|_)|3_var_match|4_var_unmatch|1_4ch_fixed',n,re.I)]
    return dict(project=repo['full_name'],tree=tree['sha'],url=tree_url,files=len(names),related_paths=hits)


def main():
    urls=dict(article=article,owner=f'{gitapi}/users/{owner}/repos?per_page=100',issues=github+'/issues?state=all&per_page=100',
              artifacts=github+'/actions/artifacts?per_page=100',gists=f'{gitapi}/users/{owner}/gists?per_page=100',
              project=github,zenodo='https://zenodo.org/api/records?q=title%3A%22SPATEX%22&size=20',
              hf_data='https://huggingface.co/api/datasets?search=SPATEX&limit=100',
              hf_models='https://huggingface.co/api/models?search=SPATEX&limit=100',
              datacite='https://api.datacite.org/dois?query=titles.title%3ASPATEX&page%5Bsize%5D=100',
              demo='https://wenanzhi.github.io/SPATEX/demo/')
    with ThreadPoolExecutor(max_workers=4) as pool:
        replies=dict(zip(urls,pool.map(fetch,urls.values()),strict=True))
    for key in ('owner','issues','artifacts','gists'):
        assert 'next' not in replies[key].links
    files={}
    with tarfile.open(fileobj=io.BytesIO(replies['article'].content)) as tar:
        for member in tar:
            if member.isfile():
                raw=tar.extractfile(member).read()
                files[member.name]=dict(bytes=len(raw),sha256=sha(raw))
                if member.name=='main.tex':
                    article_urls=sorted(set(re.findall(r'https?://[^\s}\\]+',raw.decode())))
    owners=replies['owner'].json()
    with ThreadPoolExecutor(max_workers=3) as pool:
        projects=list(pool.map(author_project,owners))
    data=replies['datacite'].json()
    zen=replies['zenodo'].json()
    meta=replies['project'].json()
    path=root/'src/spatex'
    cfg='docs/REPRODUCIBILITY.md'
    document=subprocess.check_output(['git','-C',path,'show',historic+':'+cfg])
    assert b'saved two-second WAV sets were generated before later training random' in document
    demo_urls=sorted(set(re.findall(r'(?:src|href)=["\']([^"\']+)["\']',replies['demo'].text)))
    evidence=dict(urls=urls,arxiv_source_sha256=sha(replies['article'].content),manuscript_files=files,
        paper_urls=article_urls,owner_projects=projects,issues=[r['html_url'] for r in replies['issues'].json()],
        discussions_enabled=meta.get('has_discussions'),gist_files=[list(g['files']) for g in replies['gists'].json()],
        actions_artifacts=[r['name'] for r in replies['artifacts'].json()['artifacts']],demo_links=demo_urls,
        hf_datasets=[r['id'] for r in replies['hf_data'].json()],hf_models=[r['id'] for r in replies['hf_models'].json()],
        zenodo_total=zen['hits']['total'],zenodo_titles=[r['metadata']['title'] for r in zen['hits']['hits']],
        datacite_total=data['meta']['total'],datacite_records=[dict(doi=r['id'],url=r['attributes']['url'],
            titles=r['attributes']['titles'],type=r['attributes']['types'],related=r['attributes']['relatedIdentifiers'])
            for r in data['data']],
        archived_protocol_url=f'https://github.com/{owner}/SPATEX/blob/{historic}/{cfg}',archived_protocol_sha256=sha(document),
        remaining='Need original two-second mixture and target WAVs, or original per-scene inputs, geometry, RIR, offsets, RNG and matching generator revision; fixed-four also requires epoch 97 weights.',
        contact_request='Please provide the split archive or per-scene SHA-256 and generation inputs/commit for the 500 scenes in each Table 1 subset and fixed-4 epoch 97 checkpoint for Table 3.',
        scope='Catalogs were queried by project title, related author repository trees by file path. Unindexed or privately shared data may exist.')
    (base/'evidence/inputs/spatex-public-asset-search.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False)+'\n')
    print(len(files),len(projects),evidence['zenodo_total'],evidence['datacite_total'],evidence['hf_datasets'],evidence['hf_models'])


if __name__=='__main__':
    main()
