"""One metadata pass across the requested public registries."""
from pathlib import Path
from urllib.parse import quote
import concurrent.futures, json, requests
from datetime import datetime, timezone

sources = {}
base = 'https://api.github.com/repos/'
repos = ['Wenanzhi/SPATEX', 'google-deepmind/phasecoder']

def fetch(url):
    try:
        r = requests.get(url, timeout=25, headers={'User-Agent': 'reproduction-public-metadata'})
        r.raise_for_status()
        if 'api.github.com' in url and '/git/trees/' in url:
            return {'truncated':r.json()['truncated'], 'paths':[p['path'] for p in r.json()['tree']]}
        if 'huggingface.co' in url:
            return [{'id':m['id'],'files':[f['rfilename'] for f in m.get('siblings',[])]} for m in r.json()]
        if '/forks?' in url:
            return [{k:f[k] for k in ('full_name','default_branch')} for f in r.json()]
        if '/branches?' in url or '/tags?' in url:
            return [{'name':b['name'],'sha':b['commit']['sha']} for b in r.json()]
        if 'zenodo' in url:
            return [{'title':m['metadata']['title'],'id':m['id'],'files':[f['key'] for f in m.get('files',[])]} for m in r.json()['hits']['hits']]
        return {'text':r.text[:20000]}
    except Exception as e:
        return {'error':str(e)}

def collect(urls):
    missing=sorted(set(urls)-sources.keys())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        sources.update(zip(missing,pool.map(fetch,missing)))

collect([base+r+'/'+suffix+'?per_page=100' for r in repos for suffix in ('branches','tags','forks')] +
        ['https://huggingface.co/api/'+kind+'?search='+model+'&full=true&limit=100' for kind in ('models','datasets') for model in ('phasecoder','spatex')] +
        ['https://zenodo.org/api/records?q='+quote('title:("PhaseCoder" OR "SPATEX")')+'&size=30'])
refs=[]
for r in repos:
    for kind in ('branches','tags','forks'):
        rows=sources[base+r+'/'+kind+'?per_page=100']
        if isinstance(rows,list):
            for row in rows:
                name=row.get('full_name',r)
                ref=row.get('sha') or row['default_branch']
                refs.append(base+name+'/git/trees/'+quote(ref,safe='')+'?recursive=1')
collect(refs)
Path('audit/run-20261205/public-assets.json').write_text(json.dumps({'time':datetime.now(timezone.utc).isoformat(),'responses':sources},indent=2))
