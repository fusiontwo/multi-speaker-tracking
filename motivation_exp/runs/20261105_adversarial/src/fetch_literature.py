import json,concurrent.futures,urllib.request,hashlib,time
from pathlib import Path
from bs4 import BeautifulSoup
R=Path(__file__).resolve().parents[1];D=R/'results/literature'
ids=['2012.00403','2303.03849','2212.05271','2410.13411','2510.15437','2606.29497','2506.14973','2601.21124','2606.18134','2401.03506','2601.15676','2611.04480','2603.16411','2606.04680','2505.16168','2609.27315','2603.10921','2404.14860','2011.07348','2606.24137','2607.12529','2505.24111','2506.18623','2607.12703']
def fetch(i):
 url='https://arxiv.org/abs/'+i
 try:
  raw=urllib.request.urlopen(url,timeout=30).read();soup=BeautifulSoup(raw,'html.parser');meta={}
  for m in soup.find_all('meta'):
   if m.get('name','').startswith('citation_'):meta.setdefault(m['name'],[]).append(m.get('content'))
  abstract=soup.find('blockquote',class_='abstract');links=[a.get('href') for a in soup.find_all('a') if any(k in a.get('href','') for k in ['github.com','huggingface.co'])]
  (D/(i+'.html')).write_bytes(raw)
  return dict(id=i,url=url,metadata=meta,abstract=abstract.get_text(' ',strip=True) if abstract else None,links=links,sha256=hashlib.sha256(raw).hexdigest(),retrieved_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
 except Exception as e:return dict(id=i,url=url,error=str(e))
with concurrent.futures.ThreadPoolExecutor(4) as ex:results=list(ex.map(fetch,ids))
(D/'primary_metadata.json').write_text(json.dumps(results,indent=2))
for x in results:print(x['id'],x.get('metadata',{}).get('citation_title',x.get('error')),x.get('metadata',{}).get('citation_conference_title',''))
