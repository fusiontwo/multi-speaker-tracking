"""Balanced public-data sample; use the already approved subscription-only runner."""
import concurrent.futures,datetime,hashlib,json,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root/'llm-only/frontier'))
from run import infer,write_json
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
base=Path(__file__).resolve().parents[1]/'results'/rid
folder=base/'astra_context';folder.mkdir(exist_ok=True)
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
pack=json.loads((base/'blind_requests.json').read_text());system=json.loads((base/'design.json').read_text())['system']
mids=sorted({x['meeting_id'] for x in pack},key=lambda m:sha('Astra panel 20261203'+m));plans=[]
for m in mids:
    r=min((x for x in pack if x['meeting_id']==m),key=lambda x:sha('20261203'+m+x['utterance_id']))
    for label,n in [('ctx0',0),('ctx3',3),('base10',10),('ctx20',20),('ctx30',30),('full',len(r['history']))]:
        payload=dict(enrollment=r['profile'],previous_utterances=r['history'][-n:] if n else [],current_utterance=r['text'])
        content=json.dumps(payload,ensure_ascii=False);k=dict(meeting_id=m,utterance_id=r['utterance_id']); h=sha(content)
        plans.append(dict(condition=label,key=k,payload=content,hash=h,roster=sorted(r['profile'])))
cutoff=datetime.datetime.fromisoformat(os.environ.get("OVERNIGHT_DEADLINE") or json.loads((root/'runs'/rid/'configs/plan.json').read_text())['deadline']).timestamp()
def work(row):
    import time
    if time.time()>cutoff:raise TimeoutError('Research deadline')
    k=row['key'];filename=folder/(k['meeting_id']+'_'+row['condition']+'.json')
    if filename.exists():
        assert json.loads(filename.read_text())['content_sha256']==row['hash'];return
    try:
        value=infer((k,row['payload'],row['roster'],row['hash']),system)
    except RuntimeError as exc:
        if 'Subscription allowance guard' in str(exc):
            write_json(root/'runs'/rid/'checkpoints/astra_quota_blocked.json',dict(time=datetime.datetime.now().astimezone().isoformat(),completed=len(list(folder.glob('*.json'))),reason=str(exc)))
        raise
    value['condition']=row['condition'];write_json(filename,value)
# One included-subscription request by default. Stop dispatch on a guard or service error.
with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("OVERNIGHT_ASTRA_WORKERS","1"))) as pool:
    it=iter(plans);futures={}
    def fill():
        while len(futures)<int(os.environ.get("OVERNIGHT_ASTRA_WORKERS","1")):
            row=next(it,None)
            if row is None:return
            futures[pool.submit(work,row)]=row
    fill()
    while futures:
        done,_=concurrent.futures.wait(futures,return_when=concurrent.futures.FIRST_COMPLETED)
        for f in done:
            r=futures.pop(f);f.result();print(r['key'],r['condition'],flush=True)
        fill()
