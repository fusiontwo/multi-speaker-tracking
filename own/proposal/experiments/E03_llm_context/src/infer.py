"""Local GGUF inference with a resumable per-request SQLite journal."""
import argparse,collections,csv,datetime,fcntl,hashlib,json,os,socket,sqlite3,subprocess,time,urllib.request
from pathlib import Path
from contextlib import contextmanager,nullcontext
ROOT=Path(__file__).resolve().parents[3]
RID=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
DEST=Path(__file__).resolve().parents[1]/'results'/RID
BASE=ROOT/'llm-only/comparison-30b'
def sha(text):return hashlib.sha256(text.encode()).hexdigest()
def encode(system,payload):
    return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+json.dumps(payload,ensure_ascii=False)+'<|im_end|>\n<|im_start|>assistant\n'
def post(url,path,payload,timeout=360):
    req=urllib.request.Request(url+path,json.dumps(payload).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as f:return json.load(f)
@contextmanager
def server(model,cfg,threads,ctx,warmup=True):
    runtime=BASE/'.runtime'/('llama-'+cfg['runtime_release'])/'llama-server'
    f=cfg['models'][model];weights=BASE/'checkpoint'/f['subdir']/f['filename']
    import sys
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    from common.utils.weight_startup import prepare, paced_load
    startup_log=ROOT/'runs'/RID/'logs/weight_startup.jsonl'
    cg=prepare(weights,startup_log)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    cmd=[str(runtime),'-m',str(weights),'--host','127.0.0.1','--port',str(port),'-ngl','0','-np','1','-c',str(ctx),'-t',str(threads),'-tb',str(threads),'-b','512','-ub','256','--threads-http','2','--no-webui','--cache-ram','0']
    if not warmup:cmd.append('--no-warmup')
    with (ROOT/'runs'/RID/'logs'/('llama_'+model+'.log')).open('a') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        try:
            paced_load(proc,cg,startup_log,url)
            deadline=time.monotonic()+300
            while time.monotonic()<deadline:
                if proc.poll() is not None:raise RuntimeError('Server exited during startup')
                try:
                    with urllib.request.urlopen(url+'/health',timeout=2) as resp:
                        if json.load(resp)['status']=='ok':break
                except OSError:time.sleep(.5)
            else:raise TimeoutError('Startup timed out')
            yield url
        finally:
            proc.terminate()
            try:proc.wait(20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
def jobs(pack,model):
    grouped=collections.defaultdict(list)
    for r in pack:grouped[r['meeting_id']].append(r)
    order=sorted(grouped,key=lambda x:sha('20261203'+x))
    shuffled={m:sorted(items,key=lambda x:sha('20261203'+m+x['utterance_id'])) for m,items in grouped.items()}
    timeline={m:sorted(items,key=lambda r:r['start_time']) for m,items in grouped.items()}
    cond=['base10','ctx0','ctx3','ctx20','ctx30','full','description','topics','sv_top2','constrained','sequential']
    # Finish one target in every meeting for comparison with the completed Astra panel,
    # then the three prespecified development targets, retaining the
    # same within-meeting order (including independent chronological predictions).
    # Only the official split is read by the scheduler; no outcome enters a prompt.
    inventory=next((ROOT/'experiments').glob('E01*/results/'+RID+'/meeting_inventory.csv'))
    with inventory.open() as f:
        development={r['meeting_id'] for r in csv.DictReader(f) if r['split']=='dev_set'}
    rounds=[(rank,mid) for rank in range(max(map(len,grouped.values()))) for mid in order if rank<len(grouped[mid])]
    rounds.sort(key=lambda row:0 if row[0]==0 else 1 if row[0]<3 and row[1] in development else 2)
    for rank,mid in rounds:
        for condition in cond:
            yield condition,(timeline if condition=='sequential' else shuffled)[mid][rank]
def make(condition,r,system,previous):
    prof=r['profile'];hist=r['history'];n={'ctx0':0,'ctx3':3,'ctx20':20,'ctx30':30,'full':len(hist)}.get(condition,10)
    history=hist[-n:] if n else []
    payload=dict(enrollment=prof,previous_utterances=history,current_utterance=r['text'])
    if condition=='description':
        payload['candidate_descriptions']={s:'Registered speaker '+s+'; own utterances are listed under this ID.' for s in prof}
    if condition=='topics':payload['candidate_topics']={s:v['frequent_terms'] for s,v in r['topics'].items()}
    if condition=='sv_top2':payload['allowed_candidates']=r['sv_candidates'];system+=' Choose only an ID in allowed_candidates.'
    if condition=='sequential':payload['previous_attributions']=previous[-10:]
    return encode(system,payload),r['sv_candidates'] if condition=='sv_top2' else list(prof)
def token_scores(response, roster):
    """Candidate probabilities from the unmodified first-step softmax."""
    steps=response.get('completion_probabilities') or response.get('probs') or []
    if not steps:return {'complete':False,'reason':'no token probability response'}
    options=steps[0].get('top_logprobs',[])
    # Canonical bare speaker letters are single tokens for these checkpoints.
    import math
    choices={a['token']:math.exp(a['logprob']) for a in options if a.get('token') in roster}
    return {'complete':len(choices)==len(roster),'probabilities':choices,'top_values_returned':len(options),
            'first_token':steps[0].get('token'),'roster':roster,'response':response.get('content','')}

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--model',default='30b');cli.add_argument('--threads',type=int,default=4);cli.add_argument('--limit',type=int);cli.add_argument('--astra-targets-only',action='store_true');cli.add_argument('--url')
    args=cli.parse_args();cfg=json.loads((BASE/'config.json').read_text()); design=json.loads((DEST/'design.json').read_text())
    pack=json.loads((DEST/'blind_requests.json').read_text()); db=sqlite3.connect(DEST/(args.model+'.sqlite'),timeout=30)
    db.execute('create table if not exists records (condition text, meeting_id text, utterance_id text, prompt_hash text, result text, primary key(condition,meeting_id,utterance_id))')
    db.execute("create table if not exists token_scores(meeting text,id text,prompt_hash text,result text,primary key(meeting,id))")
    baseline={(v['meeting_id'],v['utterance_id']):v for v in map(json.loads,(BASE/'results'/args.model/'details.jsonl').read_text().splitlines())}
    previous=collections.defaultdict(list)
    cutoff=datetime.datetime.fromisoformat(os.environ.get("OVERNIGHT_DEADLINE") or json.loads((ROOT/'runs'/RID/'configs/plan.json').read_text())['deadline']).timestamp()
    locking=(DEST/(args.model+'.lock')).open('w');fcntl.flock(locking,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ctx=16384
    selected=set()
    if args.astra_targets_only:
        for f in (DEST/'astra_context').glob('*_base10.json'):
            r=json.loads(f.read_text());selected.add((r['meeting_id'],r['utterance_id']))
        assert len(selected)==47
        wanted={'ctx0','ctx3','base10','ctx20','ctx30','full'}
        already={((m,u),c) for m,u,c in db.execute('select meeting_id,utterance_id,condition from records')}
        if all((key,c) in already for c in wanted for key in selected):return
    completed=0
    with (nullcontext(args.url) if args.url else server(args.model,cfg,args.threads,ctx)) as url:
        if args.url:
            with urllib.request.urlopen(url+'/props',timeout=10) as resp:
                assert cfg['models'][args.model]['filename'] in str(json.load(resp))
        for cond,r in jobs(pack,args.model):
            if time.time()>=cutoff or (args.limit and completed>=args.limit):break
            mid,u=r['meeting_id'],r['utterance_id'];key=(cond,mid,u)
            if args.astra_targets_only and ((mid,u) not in selected or cond not in wanted):continue
            prompt,roster=make(cond,r,design['system'],previous[mid])
            fingerprint=sha(prompt)
            row=db.execute('select prompt_hash,result from records where condition=? and meeting_id=? and utterance_id=?',key).fetchone()
            if row:
                assert row[0]==fingerprint,key
                rec=json.loads(row[1])
                if cond=='base10' and not db.execute('select 1 from token_scores where meeting=? and id=?',(mid,u)).fetchone():
                    ids=post(url,'/tokenize',dict(content=prompt,add_special=False,parse_special=True))['tokens']
                    values=post(url,'/completion',dict(prompt=ids,**cfg['sampling'],n_probs=80,post_sampling_probs=False))
                    assert not values.get('truncated') and values.get('stop')
                    db.execute('insert into token_scores values(?,?,?,?)',(mid,u,fingerprint,json.dumps(token_scores(values,roster))));db.commit()
            else:
                ids=post(url,'/tokenize',dict(content=prompt,add_special=False,parse_special=True))['tokens']
                options=dict(cfg['sampling'])
                if cond=='base10':options.update(n_probs=80,post_sampling_probs=False)
                if cond=='constrained': options['grammar']='root ::= '+ ' | '.join(json.dumps(s) for s in sorted(roster))
                if cond=='base10':assert fingerprint==baseline[(mid,u)]['prompt_sha256']
                start=time.monotonic()
                if len(ids)+8>ctx: rec=dict(status='context_overflow',prediction='',elapsed=0)
                else:
                    val=post(url,'/completion',dict(prompt=ids,**options))
                    assert not val.get('truncated') and val.get('stop'),key
                    if cond=='base10':
                        db.execute('insert into token_scores values(?,?,?,?)',(mid,u,fingerprint,json.dumps(token_scores(val,roster))))
                    pred=val['content'].strip();rec=dict(status='ok' if pred in roster else 'invalid_output',prediction=pred,response=val['content'],elapsed=time.monotonic()-start,timings=val.get('timings'))
                rec.update(tokens=len(ids),candidates=roster)
                db.execute('insert into records values(?,?,?,?,?)',(*key,fingerprint,json.dumps(rec)));db.commit()
                completed+=1
                if completed%25==0: print(datetime.datetime.now(),args.model,completed,key,flush=True)
            if cond=='sequential':previous[mid].append({'text':r['text'],'predicted_id':rec['prediction']})
if __name__=='__main__':main()
