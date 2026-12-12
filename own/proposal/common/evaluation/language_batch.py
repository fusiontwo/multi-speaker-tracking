"""Serve multiple frozen ablation panels from one resident local GGUF checkpoint."""
import argparse,datetime,hashlib,importlib.util,itertools,json,os,re,sqlite3,time,urllib.request
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RID=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST');run=ROOT/'runs'/RID
def dest(i):return next((ROOT/'experiments').glob(f'E{i:02}_*'))/'results'/RID
spec=importlib.util.spec_from_file_location('study_gguf',next((ROOT/'experiments').glob('E03*/src/infer.py')))
gguf=importlib.util.module_from_spec(spec);spec.loader.exec_module(gguf)
def hashed(*xs):return hashlib.sha256(json.dumps(xs,sort_keys=True).encode()).hexdigest()
def enroll():
    profiles=json.loads((dest(2)/'profiles.json').read_text());refs=json.loads((dest(2)/'blind_reference_requests.json').read_text())
    targets=defaultdict(list)
    for r in json.loads((dest(3)/'blind_requests.json').read_text()):targets[r['meeting_id']].append(r)
    # Pre-specified two targets per meeting, independent of all predictions and errors.
    jobs=[]
    for p in profiles:
        mid=p['meeting_id'];profile={k:[refs[u]['text'] for u in us] for k,us in sorted(p['profile'].items())}
        for r in sorted(targets[mid],key=lambda r:hashed(20261203,r['meeting_id'],r['utterance_id']))[:2]:
            condition=f"{p['axis']}-{p['dose']}-seed{p['seed']}"
            jobs.append((condition,mid,r['utterance_id'],profile,r['history'][-10:],r['text']))
    return paired_order(jobs, external=False)

def paired_order(jobs, external):
    """Dispatch complete same-target comparisons before moving on to the next target."""
    grouped=defaultdict(dict)
    for job in jobs:
        condition,meeting,utterance=job[:3]
        grouped[meeting,utterance][condition]=job
    meetings=sorted({m for m,u in grouped},key=lambda m:hashed(20261203,m))
    keys={m:sorted((u for mid,u in grouped if mid==m),key=lambda u:hashed(20261203,m,u)) for m in meetings}
    targets=[(m,u) for round_ in itertools.zip_longest(*(keys[m] for m in meetings)) for m,u in zip(meetings,round_) if u is not None]
    seeds=[7,19,31]
    panels=[]
    for index,key in enumerate(targets):
        block=[]
        for offset in range(len(seeds)):
            seed=seeds[(index+offset)%len(seeds)]
            if external:
                axes=[('external-count',['1','3','10','5','2','all'])]
            else:
                axes=[('count',['1','3','all','2']),('seconds',['1','3','5','10','20'])]
                if index%2:axes.reverse()
            for axis,doses in axes:
                block.append([grouped[key][cond] for dose in doses if (cond:=f'{axis}-{dose}-seed{seed}') in grouped[key]])
        panels.append(block)
    ordered=[job for phase in zip(*panels) for panel in phase for job in panel]
    assert len(ordered)==len(jobs)
    return ordered
def cross():
    rs=json.loads((dest(8)/'language_requests.json').read_text())
    groups=defaultdict(list)
    for r in rs:groups[r['meeting_id']].append(r)
    arrays=json.loads((dest(8)/'recordings.json').read_text())
    for g in groups.values():g.sort(key=lambda r:hashed(20261203,r['utterance_id']))
    # Complete the available geometry-verified L/S/V corpus, then rotate across partial-input meetings.
    result=[]
    for has_array in [True,False]:
        mids=sorted((m for m in groups if arrays[m]['array']==has_array),key=hashed)
        for rank in range(max((len(groups[m]) for m in mids),default=0)):
            for mid in mids:
                for r in groups[mid][rank:rank+1]:
                    result.append(('base10',mid,r['utterance_id'],r['profile'],r['history'],r['text']))
    physical=dest(8)/'earnings16/language_requests.json'
    if physical.exists():
        replay=[(r['condition'],r['meeting_id'],r['utterance_id'],r['profile'],r['history'],r['text'])
                for r in json.loads(physical.read_text())]
        # Prioritize the small role-structured panel while finishing the physical AMI array.
        replay.sort(key=lambda row:(-len(row[3]),hashed(row[2])))
        return [r for batch in itertools.zip_longest(result,replay) for r in batch if r is not None]
    return result
def requests(i):
    if i==9:
        path=dest(9)/'ten_speaker_probe/language_requests.json'
        if not path.is_file():return []
        panel=json.loads(path.read_text())
        oracle=path.with_name('language_oracle_requests.json')
        if oracle.is_file():panel.extend(json.loads(oracle.read_text()))
        return [(r['condition'],r['meeting_id'],r['utterance_id'],r['profile'],r['history'],r['text']) for r in panel]
    if i==2:
        primary=enroll();path=dest(2)/'external/language_requests.json'
        if not path.exists():return primary
        aux=[(r['condition'],r['meeting_id'],r['utterance_id'],r['profile'],r['history'],r['text']) for r in json.loads(path.read_text())]
        return [r for pair in itertools.zip_longest(primary,paired_order(aux,external=True)) for r in pair if r is not None]
    if i==8:return cross()
    data=json.loads((dest(i)/'language_requests.json').read_text())
    if i==12:
        groups=defaultdict(list)
        for r in data:groups[r['meeting_id'],r['condition']].append(r)
        # Complete short whole streams first using only segment counts, published release and transcript source.
        order=sorted(groups,key=lambda k:('oracle' in k[1],not k[0].startswith('MTG_32'),len(groups[k]),k))
        data=[r for key in order for r in groups[key]]
    return [(r.get('condition','base10'),r['meeting_id'],r['utterance_id'],r['profile'],r['history'],r['text']) for r in data]
def main():
    p=argparse.ArgumentParser();p.add_argument('experiments',type=int,nargs='+');p.add_argument('--model',default='30b');p.add_argument('--url');p.add_argument('--limit',type=int);p.add_argument('--threads',type=int,default=2);p.add_argument('--cache-only',action='store_true');p.add_argument('--keys-file',type=Path);p.add_argument('--request-timeout',type=int,default=360);a=p.parse_args()
    cfg=json.loads((gguf.BASE/'config.json').read_text());system=json.loads((ROOT/'llm-only/configs/model.json').read_text())['system']
    db=sqlite3.connect(run/'checkpoints'/('batch_'+a.model+'.sqlite'),timeout=120);db.execute('pragma journal_mode=WAL')
    db.execute('create table if not exists prompts(hash text primary key,record text)')
    db.execute('create table if not exists jobs(experiment int,condition text,meeting text,utterance text,hash text,primary key(experiment,condition,meeting,utterance))')
    # The prompt identifies a reusable recorded verdict. Keep its original runtime provenance.
    for row in map(json.loads,(gguf.BASE/'results'/a.model/'details.jsonl').read_text().splitlines()):
        rec=dict(prediction=row['predicted_speaker'],status=row['inference_status'],tokens=row['prompt_length'],elapsed=row['inference_time'],source='frozen baseline')
        db.execute('insert or ignore into prompts values(?,?)',(row['prompt_sha256'],json.dumps(rec)))
    db.commit()
    until=datetime.datetime.fromisoformat(os.environ.get("OVERNIGHT_DEADLINE") or json.loads((run/'configs/plan.json').read_text())['deadline']).timestamp()
    panels=[requests(i) for i in a.experiments]
    if a.keys_file:
        if len(panels)!=1:
            raise ValueError('A frozen key file belongs to one experiment')
        keys=[tuple(k) for k in json.loads(a.keys_file.read_text())]
        lookup={r[:3]:r for r in panels[0]}
        assert len(keys)==len(set(keys)) and all(k in lookup for k in keys)
        panels=[[lookup[k] for k in keys]]
    generators=[iter(rows) for rows in panels]
    new_rows=0
    with (nullcontext(a.url) if a.url or a.cache_only else gguf.server(a.model,cfg,a.threads,16384)) as url:
        if not a.cache_only:
            with urllib.request.urlopen(url+'/props',timeout=10) as resp: props=json.load(resp)
            assert cfg['models'][a.model]['filename'] in str(props),props.keys()
        for rr in itertools.zip_longest(*generators):
            for i,r in zip(a.experiments,rr):
                if r is None:continue
                if time.time()>until or (a.limit and new_rows>=a.limit):return
                cond,mid,u,profile,hist,txt=r;prompt=gguf.encode(system,dict(enrollment=profile,previous_utterances=hist,current_utterance=txt));h=gguf.sha(prompt)
                old=db.execute('select hash from jobs where experiment=? and condition=? and meeting=? and utterance=?',(i,cond,mid,u)).fetchone()
                if old:
                    assert old[0]==h
                    continue
                if db.execute('select 1 from prompts where hash=?',(h,)).fetchone() is None:
                    if a.cache_only:continue
                    tok=gguf.post(url,'/tokenize',dict(content=prompt,add_special=False,parse_special=True))['tokens'];start=time.monotonic()
                    if len(tok)+8<=16384:
                        val=gguf.post(url,'/completion',dict(prompt=tok,**cfg['sampling']),timeout=max(1,min(a.request_timeout,until-time.time())));assert not val.get('truncated') and val.get('stop')
                        pred=val['content'].strip(); rec=dict(prediction=pred,status='ok' if pred in profile else 'invalid_output',tokens=len(tok),elapsed=time.monotonic()-start,source='local GGUF',timings=val.get('timings'))
                    else:rec=dict(prediction='',status='context_overflow',tokens=len(tok),elapsed=0,source='local GGUF')
                    db.execute('insert or ignore into prompts values(?,?)',(h,json.dumps(rec)))
                db.execute('insert or ignore into jobs values(?,?,?,?,?)',(i,cond,mid,u,h));db.commit();new_rows+=1
if __name__=='__main__':main()
