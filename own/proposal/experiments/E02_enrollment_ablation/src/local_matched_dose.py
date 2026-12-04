"""Run the exact Astra enrollment payloads through the local Qwen checkpoint with fresh slots."""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import sqlite3
import time
from pathlib import Path
root=Path(__file__).resolve().parents[3]
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
dst=Path(__file__).resolve().parents[1]/'results'/rid/'astra_dose'
e3=next((root/'experiments').glob('E03*/src/infer.py'))
spec=importlib.util.spec_from_file_location('study_qwen',e3)
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
cli=argparse.ArgumentParser();cli.add_argument('--model',default='4b-control',choices=['4b-control','30b']);args=cli.parse_args()
config=json.loads((engine.BASE/'config.json').read_text())
system=json.loads((engine.DEST/'design.json').read_text())['system']
requests=json.loads((dst/'blind_requests.json').read_text())
pack={(r['meeting_id'],r['utterance_id']):r for r in json.loads((engine.DEST/'blind_requests.json').read_text())}
for f in (engine.DEST/'astra_context').glob('*_base10.json'):
    row=json.loads(f.read_text());m,u=row['meeting_id'],row['utterance_id'];q=pack[m,u]
    content=json.dumps(dict(enrollment=q['profile'],previous_utterances=q['history'][-10:],current_utterance=q['text']),ensure_ascii=False)
    requests.append(dict(meeting_id=m,utterance_id=u,condition='count3',content=content,hash=row['content_sha256'],roster=list(q['profile'])))
assert len(requests)==141
by_key={}
for job in requests:
    key=(job['meeting_id'],job['utterance_id']);by_key.setdefault(key,[]).append(job)
assert len(by_key)==47 and all(len(jobs)==3 for jobs in by_key.values())
order=lambda v:hashlib.sha256(('dose sequence 20261203 '+str(v)).encode()).digest()
jobs=[j for key in sorted(by_key,key=order) for j in sorted(by_key[key],key=lambda s:order((key,s['condition'])))]
cutoff=datetime.datetime.fromisoformat(os.environ.get('OVERNIGHT_DEADLINE') or json.loads((root/'runs'/rid/'configs/plan.json').read_text())['deadline']).timestamp()
journal=sqlite3.connect(dst/('local_'+args.model+'.sqlite'))
journal.execute('create table if not exists responses(meeting text,id text,condition text,hash text,response text,primary key(meeting,id,condition))')
def remaining():
    return len(jobs)-journal.execute('select count(*) from responses').fetchone()[0]
if remaining():
    with engine.server(args.model,config,2,16384) as url:
        for row in jobs:
            if time.time()>=cutoff:break
            key=(row['meeting_id'],row['utterance_id'],row['condition'])
            assert engine.sha(row['content'])==row['hash']
            hit=journal.execute('select hash from responses where meeting=? and id=? and condition=?',key).fetchone()
            if hit:
                assert hit[0]==row['hash']
                continue
            prompt=engine.encode(system,json.loads(row['content']))
            ids=engine.post(url,'/tokenize',dict(content=prompt,add_special=False,parse_special=True))['tokens']
            assert len(ids)+8<=16384
            options=config['sampling']|dict(cache_prompt=False)
            resp=engine.post(url,'/completion',dict(prompt=ids,**options))
            assert resp['stop'] and not resp['truncated']
            answer=resp['content'].strip()
            record=dict(answer=answer,status='ok' if answer in row['roster'] else 'invalid_output',
                        raw=resp['content'],tokens=len(ids),output_tokens=resp['tokens'],
                        prompt_sha256=engine.sha(prompt),timings=resp.get('timings'),cache_prompt=False)
            journal.execute('insert into responses values(?,?,?,?,?)',(*key,row['hash'],json.dumps(record)));journal.commit()
if remaining()==0:
    p=dst/('local_'+args.model+'_complete.json');temp=p.with_suffix('.partial')
    temp.write_text(json.dumps(dict(n=141,targets=47,model=args.model,sampling=config['sampling']|dict(cache_prompt=False),context=16384,threads=2))+'\n');temp.replace(p)
