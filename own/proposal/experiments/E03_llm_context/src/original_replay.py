"""Replay original 30B flags, tokenizer, row order and sampler into a separate journal."""
import argparse, datetime, fcntl, json, os, sqlite3, time
from pathlib import Path
from tokenizers import Tokenizer
import infer

p=argparse.ArgumentParser()
p.add_argument('--limit',type=int,default=64)
args=p.parse_args()
dst=infer.DEST;cfg=json.loads((infer.BASE/'config.json').read_text())
source=list(map(json.loads,(infer.BASE/'results/30b/details.jsonl').read_text().splitlines()))
pack={(r['meeting_id'],r['utterance_id']):r for r in json.loads((dst/'blind_requests.json').read_text())}
system=json.loads((dst/'design.json').read_text())['system']
tok=Tokenizer.from_file(str(infer.ROOT/'llm-only/checkpoint/tokenizer.json'))
cutoff=datetime.datetime.fromisoformat(os.environ.get('OVERNIGHT_DEADLINE') or json.loads((infer.ROOT/'runs'/infer.RID/'configs/plan.json').read_text())['deadline']).timestamp()
lock=(dst/'original_replay.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
con=sqlite3.connect(dst/'original_replay.sqlite')
con.execute('create table if not exists records(idx integer primary key,meeting text,id text,prompt_hash text,tokens int,response text,generated_tokens text,elapsed real,nominal_threads int,start_of_session int,predecessor_reloaded int)')
count=con.execute('select count(*) from records').fetchone()[0]
if count:
    assert con.execute('select min(idx),max(idx) from records').fetchone()==(0,count-1)
marker=dst/'original_command_complete.json'
def completed():
    t=marker.with_suffix('.partial');t.write_text(json.dumps(dict(record_count=len(source)))+'\n');t.replace(marker)
if count==len(source):
    completed();raise SystemExit(0)
with infer.server('30b',cfg,cfg['threads'],cfg['context_tokens'],warmup=False) as url:
    # Restore the one preceding prompt across bounded server restarts.
    # Every restart and prefill is explicitly retained in the journal.
    for i in range(max(0,count-1),min(count+args.limit,len(source))):
        if time.time()>=cutoff:break
        s=source[i];m,u=s['meeting_id'],s['utterance_id']
        prompt,roster=infer.make('base10',pack[m,u],system,[])
        fingerprint=infer.sha(prompt);assert fingerprint==s['prompt_sha256']
        ids=tok.encode(prompt,add_special_tokens=False).ids
        assert len(ids)==s['prompt_length'] and len(ids)+cfg['sampling']['n_predict']<=cfg['context_tokens']
        if i in (max(0,count-1),count):
            assert ids==infer.post(url,'/tokenize',dict(content=prompt,add_special=False,parse_special=True))['tokens']
        start=time.monotonic()
        result=infer.post(url,'/completion',dict(prompt=ids,**cfg['sampling']))
        elapsed=time.monotonic()-start
        assert result['stop'] and not result.get('truncated')
        if i<count:continue
        con.execute('insert into records values(?,?,?,?,?,?,?,?,?,?,?)',(i,m,u,fingerprint,len(ids),result['content'],json.dumps(result['tokens']),elapsed,cfg['threads'],i==count,int(i==count and count>0)))
        con.commit()
        if (i+1)%16==0:print('exact replay',i+1,len(source),flush=True)

if con.execute('select count(*) from records').fetchone()[0]==len(source):completed()
