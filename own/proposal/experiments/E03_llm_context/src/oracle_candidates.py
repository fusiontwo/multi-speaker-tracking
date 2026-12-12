"""Counterfactual candidate constraint with truth; stored outside every deployable manifest."""
import argparse,importlib.util,sqlite3
from study import *
p=argparse.ArgumentParser();p.add_argument('--infer',action='store_true');arg=p.parse_args()
dst=out(3);pack=json.loads((dst/'blind_requests.json').read_text());design=json.loads((dst/'design.json').read_text())
truth=aligned().set_index(KEY);ranks=read_details('Acoustic')
spec=importlib.util.spec_from_file_location('context_infer',Path(__file__).with_name('infer.py'))
infer=importlib.util.module_from_spec(spec);spec.loader.exec_module(infer)
rows=[];changed=[]
with sqlite3.connect('file:'+str(dst/'30b.sqlite')+'?mode=ro',uri=True) as db:
    observed={(m,u):json.loads(result) for m,u,result in db.execute("select meeting_id,utterance_id,result from records where condition='sv_top2'")}
with sqlite3.connect(dst/'oracle_top2.sqlite') as db:
    db.execute('create table if not exists forced(meeting text,id text,hash text,result text,primary key(meeting,id))')
    for payload in pack:
        m,u=payload['meeting_id'],payload['utterance_id'];t=truth.loc[m,u];cs=payload['sv_candidates']
        included=t.speaker in cs
        q=dict(meeting_id=m,utterance_id=u,split=t.split,truth=t.speaker,real_candidates=' '.join(cs),included=included)
        if (m,u) in observed:
            old=observed[m,u];q['real_prediction']=old['prediction'];q['real_error']=old['prediction']!=t.speaker or old['status']!='ok'
            if included:q.update(oracle_prediction=old['prediction'],oracle_error=q['real_error'],oracle_source='identical cached candidate prompt')
            else:
                scores=ranks.loc[(m,u),'cosine_similarity'];keep=max(cs,key=scores.get)
                forced=dict(payload,sv_candidates=sorted([keep,t.speaker]));prompt,roster=infer.make('sv_top2',forced,design['system'],[])
                fingerprint=infer.sha(prompt)
                hit=db.execute('select hash,result from forced where meeting=? and id=?',(m,u)).fetchone()
                if hit:
                    assert hit[0]==fingerprint
                    response=json.loads(hit[1]);q.update(oracle_prediction=response['prediction'],oracle_error=response['prediction']!=t.speaker,oracle_source='truth-injected actual GGUF call')
                else:changed.append((m,u,prompt,roster,fingerprint))
        rows.append(q)
    if arg.infer and changed:
        cfg=json.loads((infer.BASE/'config.json').read_text())
        with infer.server('30b',cfg,2,16384) as url:
            for m,u,prompt,roster,h in changed:
                ids=infer.post(url,'/tokenize',dict(content=prompt,add_special=False,parse_special=True))['tokens']
                value=infer.post(url,'/completion',dict(prompt=ids,**cfg['sampling']))
                assert not value.get('truncated') and value.get('stop')
                full=value['content'].strip();db.execute('insert into forced values(?,?,?,?)',(m,u,h,json.dumps({'prediction':full,'roster':roster,'tokens':len(ids)})));db.commit()
g=pd.DataFrame(rows);csv(g,dst/'oracle_candidates_scoring_only.csv')
result=[]
for split,t in g.groupby('split'):
    rate,lo,hi=cluster(t,t.included,np.ones(len(t)))
    matched=t.dropna(subset=['oracle_error']) if 'oracle_error' in t else t.iloc[:0]
    result.append(dict(split=split,n=len(t),meetings=t.meeting_id.nunique(),true_in_top2_pct=rate,low=lo,high=hi,identical_or_reinferred_n=len(matched),
                       real_sae=100*matched.real_error.mean() if len(matched) else None,oracle_sae=100*matched.oracle_error.mean() if len(matched) else None))
csv(pd.DataFrame(result),dst/'candidate_coverage.csv')
