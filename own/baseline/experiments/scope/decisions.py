"""Causal decision policies. Deployable functions do not consume reference outcomes."""
from time import perf_counter
from .common import *
from .policy import features,predict,scores

POLICIES=('unchanged','always','always_channel','always_spatialnet','confidence','physical','llm_guided','full_no_llm','full_no_spatial','verify_only','full')

def verify(e,j,model,mode='as'):
    if not j:return 'KEEP'
    p=predict(model['correct'],features(e,mode,j))
    if p>=model['accept']:return 'ACCEPT'
    if p<=model['reject']:return 'REJECT'
    return 'UNCERTAIN'

def proposal(e,mode,m):
    det,ps=scores(e,mode,m)
    if mode in ('llm','llm_current'):return int(np.argmax(ps))
    if det<m['alarm']:return 0
    k=1+int(np.argmax(ps[1:]))
    return k if ps[k]>=m['accept'] else 0

def decide(e,pol,f):
    m=f['models'];fixed=f['always']
    if pol=='unchanged':return 'raw',None,'KEEP'
    if pol=='always':return 'raw',fixed,'RECHECK'
    if pol.startswith('always_'):return 'raw',pol.removeprefix('always_'),'RECHECK'
    if pol=='confidence':return 'raw',fixed if e['ac'][0]<=f['confidence_cut'] else None,'CONFIDENCE'
    mode={'physical':'as','llm_guided':'llm','full':'as_llm','full_no_llm':'as','full_no_spatial':'ac_llm','verify_only':'as_llm'}[pol]
    model=m[mode];d,ps=scores(e,mode,model)
    j=int(np.argmax(e['llm']['probs'])) if pol in ('llm_guided','full','full_no_spatial','verify_only') else (proposal(e,'as',m['as']) if pol=='full_no_llm' else 1+int(np.argmax(ps[1:])))
    winner=max(model['arms'],key=lambda k:predict(model['arms'][k],features(e,mode)))
    if pol=='llm_guided':return 'raw',winner if j else None,'LLM_PROPOSAL' if j else 'KEEP'
    if pol=='physical':
        return 'raw',winner if d>=model['alarm'] else None,'PHYSICAL_ALARM'
    # The verifier's physical score is independent of the LLM. A physical alarm can also
    # request a check when the language model abstains. ACCEPT never writes new text.
    vm='ac' if pol=='full_no_spatial' else 'as'
    state=verify(e,j,m[vm],vm)
    if state=='ACCEPT' and e['options'][j]['kind']!='SUSPECT_MISSING':return j,None,state
    if state=='ACCEPT' or (state=='KEEP' and d>=model['alarm']):state='UNCERTAIN'
    return 'raw',winner if state=='UNCERTAIN' and pol!='verify_only' else None,state

def run(events,pol,cap,f):
    remaining=cap;rows=[]
    for e in events:
        t=perf_counter()
        ac=pol in ('physical','full','full_no_llm','full_no_spatial','verify_only')
        sp=pol in ('physical','full','full_no_llm','verify_only')
        llm=pol in ('llm_guided','full','full_no_spatial','verify_only')
        # Reserve the dev-measured upper envelope for the next observation.
        reserves=f['feature_reserves']
        groups=(['ac','sp'] if ac else [])+(['llm'] if llm else [])
        budget_need=sum(reserves[g] for g in groups)+(reserves['assembly'] if groups else 0)
        if e['i']==WARM:budget_need+=sum(reserves['warm_'+g] for g in groups if g!='llm')
        available=remaining>=budget_need
        features_s=0.;input_tokens=out_tokens=0
        if available:
            features_s=(e['ac_seconds']+e['warm_ac'] if ac else 0)+(e['sp_seconds']+e['warm_sp'] if sp else 0)
            if llm:
                features_s+=e['llm']['seconds'];input_tokens=e['llm']['tokens'];out_tokens=1
            if groups:features_s+=e['assembly_s']
            obs={k:v for k,v in e.items() if k not in ('costs','truth','arms') and (k!='llm' or llm)}
            code,arm,state=decide(obs,pol,f)
        else:code,arm,state='raw',None,'BUDGET'
        if arm is not None and remaining-features_s>=f['reservations'][arm]:
            code=arm
        recheck=e['costs'][code] if code in ('spatialnet','channel') else 0.
        decision=perf_counter()-t
        extra=features_s+recheck+decision
        remaining-=extra
        rows.append(dict(id=e['id'],code=code,state=state,arm=arm,extra=extra,features=features_s,decision=decision,
                         recheck_seconds=recheck,input_tokens=input_tokens,output_tokens=out_tokens,
                         latency=e['costs']['raw']+extra,base=e['costs']['raw']+e['warm_seconds']))
    return rows
