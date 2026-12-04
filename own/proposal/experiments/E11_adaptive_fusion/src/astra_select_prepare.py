"""Freeze a disagreement-based dispatch policy using model scores, plus a separate retrospective diagnostic."""
import hashlib,json
from scipy.special import softmax
from study import KEY,aligned,csv,dump,keyhash,np,out,pd

dst=out(11)/'selective_astra';dst.mkdir(exist_ok=True)
req={(r['meeting_id'],r['utterance_id']):r for r in json.loads((out(3)/'blind_requests.json').read_text())}
scores=json.loads((out(10)/'candidate_scores.json').read_text())
cfg=json.loads((out(11)/'policy_config.json').read_text());rows=[]
for r in scores:
    m,u=r['meeting_id'],r['utterance_id']
    split='dev' if m in cfg['dev_meetings'] else 'official' if m in cfg['eval_meetings'] else ''
    if not split:continue
    roster=sorted(r['voice_scores'])
    voice=np.array([r['voice_scores'][s] for s in roster]);angle=-np.array([r['spatial_scores'][s] for s in roster])
    sv=(softmax(voice/cfg['voice_temp'])+softmax(angle/cfg['spatial_temp']))/2
    rank=np.argsort(-sv,kind='stable')
    rows.append(dict(meeting_id=m,utterance_id=u,split=split,v=roster[voice.argmax()],s=roster[angle.argmax()],
                     baseline=roster[rank[0]],margin=sv[rank[0]]-sv[rank[1]],top2=json.dumps([roster[j] for j in rank[:2]])))
tab=pd.DataFrame(rows)
tab['disagree']=tab.s.ne(tab.v)
threshold=float(tab.loc[tab.split.eq('dev')&tab.disagree,'margin'].median())
tab['uncertain_disagreement']=tab.disagree&(tab.margin<=threshold)
assert len(tab.query("split=='official'"))==616 and len(tab.query("split=='dev'"))==147
csv(tab,dst/'blind_gate.csv')
jobs=[]
def payload(m,u,candidates,condition):
    r=req[m,u];profile={s:values for s,values in r['profile'].items() if s in candidates}
    assert set(profile)==set(candidates)
    txt=json.dumps(dict(enrollment=profile,previous_utterances=r['history'],current_utterance=r['text']),ensure_ascii=False)
    h=hashlib.sha256(txt.encode()).hexdigest()
    return dict(meeting_id=m,utterance_id=u,condition=condition,hash=h,content=txt,roster=sorted(profile),prior_turns=len(r['history']))
# This prospective gate is defined for every official target without consulting a reference label.
for r in tab[tab.disagree].itertuples():
    jobs.append(payload(r.meeting_id,r.utterance_id,json.loads(r.top2),'sv_two_full'))
policy_order=sorted(jobs,key=lambda q:keyhash('selective dispatch 20261204',q['meeting_id'],q['utterance_id']))
# Only the subsequent diagnostic sample uses scored reference outcomes. Its requests expose the full original roster.
diag=[]
truth=aligned();joint=truth[truth.Spatial_err&truth.Acoustic_err]
for r in joint.itertuples():diag.append(payload(r.meeting_id,r.utterance_id,req[r.meeting_id,r.utterance_id]['profile'],'all_speakers_full'))
assert len(diag)==13
from itertools import zip_longest
jobs=[q for pair in zip_longest(policy_order,sorted(diag,key=lambda q:keyhash('diagnostic 20261204',q['meeting_id'],q['utterance_id']))) for q in pair if q]
dump(jobs,dst/'blind_requests.json')
dump(dict(policy='When archived spatial and acoustic IDs disagree, ask full causal text-only Astra to choose one of two candidates ranked by temperature-calibrated uniform S/V. Otherwise return uniform S/V. For an invalid response keep the existing S/V answer and count invalid separately.',
          secondary=f'On disagreement also require margin <= {threshold} (median among four development disagreements; exploratory, no tuning with official labels)',
          diagnostic='All 13 retrospective S/V double-errors, full original enrollment, complete prior text. Dispatched independently of the policy and never substituted into it.',
          requested=len(jobs),policy_calls=len(policy_order),diagnostic_calls=len(diag),preexisting_response_reuse='only exact same payload, full system message, service model and effort',system=json.loads((out(3)/'design.json').read_text())['system'],
          selection_time='after complete 47x6 context sweep. Full context selected using that exploratory result; 34 cohort targets from that sweep may overlap this policy evaluation. Report the remaining held-out targets separately.',
          credit_policy='same preexisting included-only rate guard before each one-at-a-time request, no purchased credit fallback; at most the enumerated public-data prompts'),dst/'design.json')
