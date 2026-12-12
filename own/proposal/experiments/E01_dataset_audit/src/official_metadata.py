"""Resolve small source JSONs using the pinned inventory. Never request audio or model weights."""
import concurrent.futures,csv,hashlib,json,os,time,urllib.parse,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parents[3];rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
dst=Path(__file__).resolve().parents[1]/'results'/rid;cache=dst/'source_metadata_cache';cache.mkdir(exist_ok=True)
revision='ba8fd0f034ce185fe4d24f47e53b4b8194795f07';inventory={r['path']:r for r in map(json.loads,(root/'data/inventory.jsonl').read_text().splitlines())}
with (dst/'meeting_inventory.csv').open() as f:meetings=list(csv.DictReader(f))
requests=[];resolved=[]
for m in meetings:
    for name in ['gt_meeting_metadata.json','devices.json']:
        rel=Path(m['split'])/m['version']/'MTG'/m['meeting_id']/name
        upstream='benchmark-datasets/'+rel.as_posix();item=inventory.get(upstream)
        sites=[root/'data/local'/rel,root/'data/supplement'/rel,root.parent/'data/notsofar/raw'/upstream,cache/rel]
        chosen=next((p for p in sites if p.is_file()),None)
        if chosen:resolved.append(dict(meeting=m['meeting_id'],kind=name,path=str(chosen),origin='local' if cache not in chosen.parents else 'pinned metadata cache'))
        elif item:requests.append((m['meeting_id'],name,rel,item))
# Existing source inventory lists the exact bytes and blob OID for these JSON documents.
print('metadata objects and total listed bytes',len(requests),sum(r[-1]['size'] for r in requests),flush=True)
def fetch(job):
    mid,name,rel,item=job;size=item['size']
    url='https://huggingface.co/datasets/microsoft/NOTSOFAR/resolve/'+revision+'/'+urllib.parse.quote(item['path'])
    error=''
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=20) as f:payload=f.read(size+1)
            assert len(payload)==size and hashlib.sha1(b'blob '+str(size).encode()+b'\0'+payload).hexdigest()==item['oid']
            json.loads(payload);p=cache/rel;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial');tmp.write_bytes(payload);tmp.replace(p)
            return dict(meeting=mid,kind=name,path=str(p),origin=url)
        except Exception as exc:error=type(exc).__name__+' '+str(exc);time.sleep(attempt+1)
    return dict(meeting=mid,kind=name,path='',origin=error)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as workers:resolved.extend(workers.map(fetch,requests))
p=dst/'official_metadata_resolver.json';tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(resolved,indent=2)+'\n');tmp.replace(p)
print('resolved',sum(bool(r['path']) for r in resolved),'of',len(meetings)*2)
