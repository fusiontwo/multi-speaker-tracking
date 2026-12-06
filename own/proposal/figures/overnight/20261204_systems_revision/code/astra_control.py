"""Single included-subscription request at a time under the unchanged archived allowance guard."""
from shared import *
import random
from language import requests,voice,space,official,system
sys.path.insert(0,str(ROOT/'llm-only/frontier'))
from run import infer
dst=RES/'astra_controls';dst.mkdir(exist_ok=True)
orig=src(3)/'astra_context';select=src(11)/'selective_astra'
bykey={(q['meeting_id'],q['utterance_id']):q for q in requests}
pool=readj(select/'blind_requests.json');jobs=[]
for mid in sorted(official):
    old=readj(orig/(mid+'_base10.json'));u=old['utterance_id'];r=bykey[mid,u]
    base=dict(enrollment=r['profile'],previous_utterances=r['history'][-10:],current_utterance=r['text'])
    assert digest(json.dumps(base,ensure_ascii=False))==old['content_sha256']
    seq=list(base['previous_utterances']);random.Random(rankkey(mid,u,'shuffled10')).shuffle(seq);base['previous_utterances']=seq
    jobs.append((mid,u,'shuffled10',base,sorted(r['profile']),old['predicted_speaker']))
    eligible=[p for p in pool if p['condition']=='sv_two_full' and p['meeting_id']==mid]
    if eligible:
        p=min(eligible,key=lambda z:rankkey(mid,z['utterance_id']));u=p['utterance_id'];base=json.loads(p['content']);old=readj(select/'responses'/('sv_two_full_'+mid+'_'+u+'.json'));assert digest(p['content'])==old['content_sha256']
        base['candidate_scores']={q:dict(voice_cosine_higher_is_better=round(voice[mid,u][q],4),direction_distance_degrees_lower_is_better=round(space[mid,u][q],3)) for q in p['roster']}
        jobs.append((mid,u,'with_scores',base,p['roster'],old['predicted_speaker']))
writej(dst/'design.json',[dict(meeting_id=m,utterance_id=u,condition=c,content_sha256=digest(json.dumps(b,ensure_ascii=False)),base_answer=y) for m,u,c,b,a,y in jobs])
for m,u,c,b,roster,y in jobs:
    p=dst/(c+'_'+m+'.json');content=json.dumps(b,ensure_ascii=False);sha=digest(content)
    if p.is_file():assert readj(p)['content_sha256']==sha;continue
    try:r=infer((dict(meeting_id=m,utterance_id=u),content,roster,sha),system)
    except RuntimeError as e:
        writej(dst/'interruption.json',dict(condition=c,meeting=m,reason=str(e)));raise
    writej(p,dict(**r,condition=c,paired_original=y));print(m,c,flush=True)
