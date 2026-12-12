"""Run frozen NOTSOFAR requests through the existing isolated, included-subscription classifier."""
import argparse,datetime,json,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'llm-only/frontier'))
from run import infer,write_json
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST');run=root/'runs'/rid
parser=argparse.ArgumentParser();parser.add_argument('--panel',choices=['selection','enrollment'],default='selection');panel=parser.parse_args().panel
dst=next((root/'experiments').glob(('E11*/results/'+rid+'/selective_astra') if panel=='selection' else ('E02*/results/'+rid+'/astra_dose')))
prior=next((root/'experiments').glob('E03*/results/'+rid+'/astra_context'))
system=json.loads((dst/'design.json').read_text())['system']
assert system==json.loads(next((root/'experiments').glob('E03*/results/'+rid+'/design.json')).read_text())['system']
guard=run/'checkpoints/astra_quota_blocked.json'
if guard.exists():raise SystemExit('Included allowance guard already reached')
end=datetime.datetime.fromisoformat(os.environ.get('OVERNIGHT_DEADLINE') or json.loads((run/'configs/plan.json').read_text())['deadline'])
cache={}
for p in sorted(prior.glob('*.json')):
    v=json.loads(p.read_text())
    if v['model']=='gpt-6.2-astra' and v['effort']=='max':cache[(v['meeting_id'],v['utterance_id'],v['content_sha256'])]=(v,p)
folder=dst/'responses';folder.mkdir(exist_ok=True)
jobs=json.loads((dst/'blind_requests.json').read_text())
for r in jobs:
    if datetime.datetime.now().astimezone()>=end:break
    m,u=r['meeting_id'],r['utterance_id'];path=folder/(r['condition']+'_'+m+'_'+u+'.json')
    if path.exists():
        assert json.loads(path.read_text())['content_sha256']==r['hash'];continue
    key=(m,u,r['hash'])
    if key in cache:
        source,original=cache[key];v=source.copy();v['reused_from']=str(original)
    else:
        try:v=infer((dict(meeting_id=m,utterance_id=u),r['content'],r['roster'],r['hash']),system)
        except RuntimeError as e:
            if 'Subscription allowance guard' in str(e):
                write_json(guard,dict(time=datetime.datetime.now().astimezone().isoformat(),component=panel,reason=str(e)))
            raise
    v['condition']=r['condition'];write_json(path,v);cache[key]=(v,path)
    print(r['condition'],m,u,flush=True)
complete=len(list(folder.glob('*.json')))
if complete==len(jobs):write_json(dst/'calls_complete.json',dict(completed=complete,planned=len(jobs)))
