"""Record public registry results and author links without account credentials."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
from urllib.parse import quote

from bs4 import BeautifulSoup
import requests

OUT=Path('docs/sources/original_assets_20261122')
GH='https://api.github.com'
HF='https://huggingface.co/api'


def query(job):
    name,url,params=job
    try:
        r=requests.get(url,params=params,timeout=(10,25),headers={'User-Agent':'multi-speaker-reproduction-audit/1.0'})
        record=dict(name=name,url=r.url,http_status=r.status_code)
        if 'json' in r.headers.get('Content-Type','') and r.ok:
            data=r.json()
            if name.startswith('hf_'):
                record['matches']=[x.get('id') for x in data]
            elif name.startswith('releases_'):
                record['releases']=[dict(tag=x['tag_name'],urls=[a['browser_download_url'] for a in x['assets']]) for x in data]
            elif name.startswith('repos_'):
                record['matches']=[x['html_url'] for x in data['items']]
                record['total_count']=data['total_count']
            elif name.startswith('comments_'):
                record['comments']=[dict(url=x['html_url'],author=x['user']['login'],body=x['body']) for x in data]
            elif name.startswith('tree_'):
                record['revision']=data['sha']
                record['truncated']=data['truncated']
                record['matched_files']=[x['path'] for x in data['tree'] if any(
                    k in x['path'].lower() for k in ('.ckpt','.pth','.pt','.safetensors','checkpoint','rsl','pretrain','rtm','teacher','elevation','config','label'))][:200]
            else:
                record['source_description']=data.get('metadata',{}).get('description')
                record['files']=[dict(name=f['key'],bytes=f['size'],checksum=f['checksum']) for f in data.get('files',[])]
        elif r.ok:
            soup=BeautifulSoup(r.content,'html.parser')
            record['links']=[dict(label=a.get_text(' ',strip=True)[:140],href=a['href']) for a in soup.select('a[href]')
                if any(q in (a['href']+' '+a.get_text()).lower() for q in
                       ('github.com','zenodo','huggingface','checkpoint','download','teidan','raise','weights','sourceforge'))][:90]
        (OUT/(name+'.json')).write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
        return name,r.status_code
    except requests.RequestException as exc:
        (OUT/(name+'.json')).write_text(json.dumps(dict(name=name,url=url,error=type(exc).__name__),indent=2))
        return name,type(exc).__name__


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    jobs=[]
    for phrase in ['PATSE','LibriReplay-DOA','MCA-DCF-DS','NSD-MS2S','Beyond DER','EEND-TA','SpatialNet','RAISE audio','TEIDAN','SMS-WSJ','RSL2019','Spatialized WSJ']:
        for category in ['models','datasets']:
            jobs.append((f'hf_{category}_{phrase.replace(" ","_")}',f'{HF}/{category}',{'search':phrase,'limit':100}))
    for repo in ['rywang99/DCF-DS','Audio-WestlakeU/NBSS','google-deepmind/phasecoder','exp-demos/PATSE-audio-demo','BaekMS/GI-DOAEnet','ArrayDPS/ArrayDPS']:
        for kind,route in [('releases','releases'),('tree','git/trees/HEAD')]:
            jobs.append((kind+'_'+repo.replace('/','_'),f'{GH}/repos/{repo}/{route}',{'recursive':1} if kind=='tree' else {}))
    for phrase in ['"MCA-DCF-DS"','"Beyond DER" diarization','"LibriReplay-DOA"','"RAISE" "Auditory Imagination"','"EEND-TA"']:
        jobs.append(('repos_'+str(len(jobs)),GH+'/search/repositories',{'q':phrase,'per_page':50}))
    for number in (33,43,31):
        jobs.append((f'comments_nbss_{number}',f'{GH}/repos/Audio-WestlakeU/NBSS/issues/{number}/comments',{}))
    for name,url in dict(raise_author='https://yueqianlin.com/',patse_demo='https://exp-demos.github.io/PATSE-audio-demo/',
        spatialnet_author='https://audio.westlake.edu.cn/Research/SpatialNet.htm',fano='https://fano.ai/research-listing/',
        arraydps_author='https://arraydps.github.io/ArrayDPSDemo/',rsl2019='https://zenodo.org/api/records/4925958',
        teidan='https://arxiv.org/html/2609.00802v1',rsl_author='https://bidishasharma.github.io/RSL2019/').items():
        jobs.append((name,url,{}))
    with ThreadPoolExecutor(max_workers=4) as workers:
        results=dict(workers.map(query,jobs))
    summary=dict(completed_utc=datetime.now(timezone.utc).isoformat(),checks=results,
                 scope='Public responses only. HTTP errors and empty matches do not establish nonexistence.')
    (OUT/'index.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
