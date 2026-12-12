"""Generate label-blind prompt variants; current truth is never read."""
from collections import defaultdict,Counter
import csv as csvlib, itertools,re
from study import *
from cohort import partition
dst=out(3)
def rows(path):
    with path.open() as f:return list(csvlib.DictReader(f))
profiles=defaultdict(lambda:defaultdict(list))
for r in rows(ROOT/'manifests/L/enrollment.csv'): profiles[r['meeting_id']][r['speaker']].append(r['text'])
for m in profiles:profiles[m]=dict(sorted(profiles[m].items()))
target=rows(ROOT/'manifests/L/evaluation.csv')
allgt={p.parent.name:p for p in (ROOT/'data').glob('*/*/*/MTG/*/gt_transcription.json')}
histories={m:[(r['end_time'],r['text']) for r in partition(allgt[m])[0]] for m in profiles}
sp=read_details('Spatial');ac=read_details('Acoustic')
sysmsg=json.loads((ROOT/'llm-only/configs/model.json').read_text())['system']
common=set('a an the is was be were it this that if on i you and in or to of me my so yeah like have just'.split())
pack=[]
for r in target:
    m,u=r['meeting_id'],r['utterance_id'];history=[t for end,t in histories[m] if end<=float(r['start_time'])]
    assert history[-10:]==json.loads(r['history'])
    profile=profiles[m];features={}
    for key,texts in profile.items():
        words=re.findall(r"[A-Za-z']+",' '.join(texts).lower());freq=Counter(w for w in words if w not in common)
        features[key]={'examples':texts,'frequent_terms':[w for w,_ in freq.most_common(5)]}
    s=sp.loc[(m,u),'angular_distance'];v=ac.loc[(m,u),'cosine_similarity']
    rank_s=sorted(s,key=s.get);rank_v=sorted(v,key=v.get,reverse=True)
    candidates=sorted(s,key=lambda k:(rank_s.index(k)+rank_v.index(k),rank_v.index(k)))[:2]
    pack.append(dict(meeting_id=m,utterance_id=u,start_time=float(r['start_time']),text=r['text'],profile=profile,topics=features,history=history,sv_candidates=sorted(candidates)))
dump(pack,dst/'blind_requests.json')
dump(dict(system=sysmsg,context=[0,3,10,20,30,'full'],sampling='greedy; published Q4_K_M; no output grammar, invalid responses scored as errors',prompt_conditions=['base','candidate_description','topics','sv_top2','constrained_roster','sequential'],schedule='seeded within-meeting ranks; all meetings enter early; sequential condition chronological; cutoff only if deadline reached',fixed_before_test=True),dst/'design.json')
dump(dict(status='PARTIAL',expected_samples=len(pack),processed_samples=len(pack),failed_samples=0,verification_status='All original 10-utterance histories reproduced without target speaker ID',blocker='',next_action='Run local inference'),dst/'prepare_status.json')
