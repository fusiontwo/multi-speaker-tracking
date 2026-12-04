"""Replay label-blind targets under paired llama.cpp settings, including the original command."""
import csv, json, sqlite3
from pathlib import Path
import infer

root=infer.ROOT;dst=infer.DEST;config=json.loads((infer.BASE/'config.json').read_text())
old=list(map(json.loads,(infer.BASE/'results/30b/details.jsonl').read_text().splitlines()))
pack={(r['meeting_id'],r['utterance_id']):r for r in json.loads((dst/'blind_requests.json').read_text())}
system=json.loads((dst/'design.json').read_text())['system']
with (root/'manifests/L/evaluation.csv').open() as f:source=list(csv.DictReader(f))
keys=[(r['meeting_id'],r['utterance_id']) for r in source]
assert keys==[(r['meeting_id'],r['utterance_id']) for r in old]
# Seeded one target for each of twelve meetings; independent of predictions and errors.
meetings=sorted({m for m,u in keys},key=lambda m:infer.sha('runtime audit 20261203'+m))[:12]
pick=sorted(min((i for i,(m,u) in enumerate(keys) if m==mid),key=lambda i:infer.sha('runtime key'+str(keys[i]))) for mid in meetings)
design=dict(meetings=meetings,keys=[keys[i] for i in pick],roster_source='frozen registration only',
            predecessor='same immediate previous input in original 902-row order; did not replay full 902-request cache history',
            variants=[('original_8t_1k',8,1024),('two_threads_1k',2,1024),('two_threads_16k',2,16384)])
(dst/'runtime_audit_design.json').write_text(json.dumps(design,indent=2)+'\n')
db=sqlite3.connect(dst/'runtime_audit.sqlite',timeout=30)
db.execute('create table if not exists audit(variant text, mode text, meeting text, id text, result text, primary key(variant,mode,meeting,id))')
for name,threads,ctx in design['variants']:
    modes=['predecessor','uncached']+(['predecessor_probabilities'] if ctx==16384 else [])
    if db.execute('select count(*) from audit where variant=?',(name,)).fetchone()[0]==len(modes)*len(pick):continue
    with infer.server('30b',config,threads,ctx,warmup=False) as url:
        for i in pick:
            mid,u=keys[i]
            for mode in modes:
                if db.execute('select 1 from audit where variant=? and mode=? and meeting=? and id=?',(name,mode,mid,u)).fetchone():continue
                for j in ([i-1,i] if mode!='uncached' and i>0 else [i]):
                    r=pack[keys[j]];prompt,roster=infer.make('base10',r,system,[]);assert infer.sha(prompt)==old[j]['prompt_sha256']
                    ids=infer.post(url,'/tokenize',dict(content=prompt,add_special=False,parse_special=True))['tokens']
                    assert len(ids)==old[j]['prompt_length']
                    opts=config['sampling'].copy()
                    # Force the predecessor to be computed from a clean state. The target can reuse its prefix.
                    opts['cache_prompt']=j==i and mode!='uncached'
                    if mode=='predecessor_probabilities' and j==i:opts.update(n_probs=80,post_sampling_probs=False)
                    result=infer.post(url,'/completion',dict(prompt=ids,**opts))
                    assert not result.get('truncated') and result.get('stop')
                rec=dict(response=result['content'],prediction=result['content'].strip(),prompt_hash=old[i]['prompt_sha256'],
                         token_count=len(ids),generated_token_ids=result.get('tokens'),timings=result.get('timings'),archive_prediction=old[i]['predicted_speaker'])
                if mode=='predecessor_probabilities':rec['native_scores']=infer.token_scores(result,roster)
                db.execute('insert into audit values(?,?,?,?,?)',(name,mode,mid,u,json.dumps(rec)));db.commit()
                print(name,mode,mid,u,flush=True)
p=dst/'runtime_audit_ready.json';tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(dict(records=db.execute('select count(*) from audit').fetchone()[0],targets=len(pick)))+'\n');tmp.replace(p)
