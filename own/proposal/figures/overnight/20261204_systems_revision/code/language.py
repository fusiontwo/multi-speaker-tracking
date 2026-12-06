"""Paired, inference-blind Qwen interventions. One stable target per held-out meeting; prefer S/V disagreement."""
import csv,random,time,socket,subprocess,urllib.request,sqlite3
from shared import *
BASE=ROOT/'llm-only/comparison-30b'
sys.path.insert(0,str(src(3).parents[1]/'src'))
from infer import encode,post
config=readj(BASE/'config.json')
requests=readj(src(3)/'blind_requests.json')
system=readj(src(3)/'design.json')['system']
def index(path,field):
    with path.open() as f:rows=[json.loads(x) for x in f]
    return {(v['meeting_id'],v['utterance_id']):v[field] for v in rows}
voice=index(ROOT/'acoustic-only/results/details.jsonl','cosine_similarity')
space=index(ROOT/'spatial-only/results/details.jsonl','angular_distance')
official=set(readj(src(14)/'endpoint_config.json')['official_eval_meetings'])
def priority(r):
    k=r['meeting_id'],r['utterance_id'];v=voice[k];s=space[k]
    return (max(v,key=v.get)==min(s,key=s.get),rankkey(*k))
panel=[min((r for r in requests if r['meeting_id']==m),key=priority) for m in sorted(official)]
conditions=['enroll','previous1','previous10','full','shuffled10','no_profile','candidates_alone','candidates_text','candidates_confidence','candidates_scores_alone','voice2_text','voice2_scores','voice2_scores_alone','voice2_ids','other_past10']
def make(r,c):
    k=r['meeting_id'],r['utterance_id'];h=r['history'];roster=sorted(r['profile'])
    payload={'enrollment':r['profile'],'current_utterance':r['text']}
    if c=='no_profile':payload={'roster':roster,'current_utterance':r['text']}
    if c in ('previous1','previous10','full','shuffled10','candidates_text','candidates_confidence','voice2_text','voice2_scores'):
        seq=list(h if c=='full' else h[-1:] if c=='previous1' else h[-10:])
        if c=='shuffled10':random.Random(rankkey(*k,c)).shuffle(seq)
        payload['previous_utterances']=seq
    if c=='other_past10':
        # Keep ten turns from this very meeting but replace all ten recent turns.
        # Only eligible when at least ten earlier, non-overlapping turns exist.
        assert len(h)>=20
        payload['previous_utterances']=random.Random(rankkey(*k,c)).sample(h[:-10],10)
    msg=system;allowed=roster
    if c.startswith('candidates'):
        allowed=sorted(r['sv_candidates'])
        if c in ('candidates_alone','candidates_scores_alone'):payload={}
        payload['allowed_candidates']=allowed;msg+=' Choose exactly one allowed candidate.'
    if c.startswith('voice2_'):
        v=voice[k];allowed=sorted(sorted(v,key=lambda s:(-v[s],s))[:2])
        if c in ('voice2_scores_alone','voice2_ids'):payload={}
        payload['allowed_candidates']=allowed;msg+=' Choose exactly one allowed candidate.'
        if c in ('voice2_scores','voice2_scores_alone'):payload['scores']={a:{'voice_cosine_higher_is_better':round(v[a],4)} for a in allowed}
    if c in ('candidates_confidence','candidates_scores_alone'):
        v=voice[k];s=space[k]
        payload['scores']={a:{'voice_cosine_higher_is_better':round(v[a],4),'direction_distance_degrees_lower_is_better':round(s[a],3)} for a in allowed}
    return encode(msg,payload),allowed
def main():
    weights=config['models']['4b-control'];binary=BASE/'.runtime'/('llama-'+config['runtime_release'])/'llama-server'
    global panel,conditions
    is_ami='--ami' in sys.argv
    if is_ami:
        import csv
        with (DATA/'ami_language_annotations.csv').open() as f:
            targets={(r['meeting_id'],r['utterance_id']) for r in csv.DictReader(f) if any(r[n]=='True' for n in ('backchannel','reply_to_annotated_elicit','role_terms'))}
        panel=[r for r in readj(src(8)/'language_requests.json') if (r['meeting_id'],r['utterance_id']) in targets]
        assert len(panel)==len(targets)
        conditions=['previous10','shuffled10','enroll']
    dest=RES/('ami_language' if is_ami else 'language');dest.mkdir(exist_ok=True);writej(dest/'design.json',dict(model=weights,conditions=conditions,seed=SEED,selection='All covered AMI annotation strata, sample membership evaluation only' if is_ami else 'one per official meeting; prioritise observed S/V disagreement, then hash; no target label',keys=[[r['meeting_id'],r['utterance_id']] for r in panel],shuffle='permutation of the same ten prior strings, future excluded'))
    db=sqlite3.connect(dest/'responses.sqlite')
    db.execute('create table if not exists output(meeting text,id text,condition text,input_sha text,raw text,prediction text,valid int,tokens int,seconds real,primary key(meeting,id,condition))')
    def eligible(r,c):return c!='other_past10' or len(r['history'])>=20
    expected=sum(eligible(r,c) for r in panel for c in conditions)
    if db.execute('select count(*) from output').fetchone()[0]==expected:return
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}';log=(HERE/'logs/language-server.log').open('a')
    args=[str(binary),'-m',str(BASE/'checkpoint'/weights['subdir']/weights['filename']),'--host','127.0.0.1','--port',str(port),'-ngl','0','-np','1','-c','16384','-t','3','-tb','3','--threads-http','2','--no-webui','--cache-ram','0','--no-warmup']
    proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            if proc.poll() is not None:raise RuntimeError('local server exited')
            try:
                if json.load(urllib.request.urlopen(url+'/health',timeout=1))['status']=='ok':break
            except OSError:time.sleep(1)
        else:raise TimeoutError('model loading')
        for r in panel:
            for c in conditions:
                if not eligible(r,c):continue
                key=(r['meeting_id'],r['utterance_id'],c);prompt,allowed=make(r,c);h=digest(prompt)
                existing=db.execute('select input_sha from output where meeting=? and id=? and condition=?',key).fetchone()
                if existing:assert existing[0]==h;continue
                ids=post(url,'/tokenize',dict(content=prompt,add_special=False,parse_special=True))['tokens'];start=time.monotonic()
                if len(ids)+8>16384:raw='[context overflow]'
                else:
                    options=dict(config['sampling'],cache_prompt=False)
                    val=post(url,'/completion',dict(prompt=ids,**options),timeout=900)
                    if val.get('truncated'):raise ValueError('unexpected truncation')
                    raw=val['content']
                pred=raw.strip();db.execute('insert into output values(?,?,?,?,?,?,?,?,?)',(*key,h,raw,pred,int(pred in allowed),len(ids),time.monotonic()-start));db.commit()
            print('finished',r['meeting_id'],flush=True)
    finally:
        proc.terminate();proc.wait(timeout=30)
if __name__=='__main__':main()
