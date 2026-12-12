"""Record released code dates against each pinned paper revision using author repositories."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import re
import time
import requests
from bs4 import BeautifulSoup

base=Path(__file__).resolve().parents[1]
sources=json.loads((base/'locks/sources.json').read_text())
spec={'diarizen':'2506.18623v3','dicow':'2601.19194v1','nemotron':'2611.12246v1','lseend':'2410.06670v2',
      'moss':'2601.01554v7','spatex':'2611.03119v1','dixtral':'2606.18134v1','phasecoder':'2601.21124v2','arraydps':'2505.05657v3'}

def audit(item):
    key,revision=item
    url='https://arxiv.org/abs/'+revision
    resp=requests.get(url,timeout=40)
    resp.raise_for_status()
    history=' '.join(BeautifulSoup(resp.text,'html.parser').select_one('.submission-history').stripped_strings)
    dates={int(v):parsedate_to_datetime(stamp).astimezone(timezone.utc).isoformat() for v,stamp in
           re.findall(r'\[v(\d+)\]\s+([A-Z][a-z]{2},\s+\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\s+[\d:]+\s+UTC)',history)}
    version=int(revision.rsplit('v',1)[1])
    stamp=dates[version]
    primary='ts-asr' if key=='dicow' else key
    repo=sources[primary]
    slug=repo['url'].split('github.com/')[1].removesuffix('.git')
    url='https://api.github.com/repos/'+slug+'/commits'
    response=requests.get(url,params={'until':stamp,'per_page':1},timeout=40)
    result=dict(model=key,paper=revision,paper_url='https://arxiv.org/abs/'+revision,first_submission=dates[1],compared_paper_submission=stamp,
                runtime_repository=repo['url'],runtime_commit=repo['commit'],runtime_commit_date=repo['commit_date'],
                as_of_query=response.url,as_of_http_status=response.status_code)
    if response.ok:
        commits=response.json()
        result['public_default_branch_at_paper_submission']=commits[0]['sha'] if commits else None
        result['public_history_note']='Most recent commit returned for this default-branch history. The paper authors did not thereby attest to their training or benchmark commit.'
    print(key,stamp,response.status_code,result.get('public_default_branch_at_paper_submission'),flush=True)
    return result
with ThreadPoolExecutor(3) as pool:
    report=list(pool.map(audit,spec.items()))
(base/'evidence/paper-versions.json').write_text(json.dumps(report,indent=2)+'\n')
