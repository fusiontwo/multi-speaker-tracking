"""Check all emitted decision records and score paired meeting-level uncertainty."""
from collections import Counter
from pathlib import Path
from .common import *
from .evaluate import matched

def main():
    f=read(ROOT/'frozen_policy.json')
    eout=ROOT/'evaluation'
    ad=read(eout/'A_events.json');bd=read(eout/'B_events.json')
    cr=read(eout/'C_sessions.json');pr=read(eout/'C_events.json')
    budget=f['extra_budgets'][1]
    ids=sorted({r['session'] for r in cr});n=len(ids)
    weights=np.random.default_rng(20261123).multinomial(n,np.ones(n)/n,size=2000)
    def ci(values):
        finite=np.array([v for v in values if v is not None and np.isfinite(v)])
        return dict(lo=float(np.quantile(finite,.025)) if len(finite) else None,hi=float(np.quantile(finite,.975)) if len(finite) else None,replicates=len(finite))
    by={m:[r for r in ad if r['mode']==m] for m in {r['mode'] for r in ad}}
    # Weighted empirical ROC with exact ties and linear randomization at the requested FPR.
    def rates(rows):
        ordered=sorted(rows,key=lambda x:-x['detect']);group=np.array([ids.index(v['session']) for v in ordered])
        positive=np.array([v['truth'] for v in ordered]);val=np.array([v['detect'] for v in ordered])
        end=np.r_[val[:-1]!=val[1:],True];out=[]
        for w in weights:
            tp=(w[group]*positive).cumsum()[end];fp=(w[group]*(~positive)).cumsum()[end]
            out.append(np.interp(.1,np.r_[0,fp/fp[-1]],np.r_[0,tp/tp[-1]]) if tp[-1] and fp[-1] else np.nan)
        return np.array(out)
    rates_={m:rates(rr) for m,rr in by.items()}
    A=read(eout/'A.json');delta={}
    for name,other in [('as_llm','ac'),('as_llm','as'),('llm','llm_current')]:
        v=A[name]['matched_recall'];w=A[other]['matched_recall']
        delta[name+'-'+other]=dict(point=v-w if v is not None and w is not None else None,**ci(rates_[name]-rates_[other]))
    def alarmset(mode):
        return {r['id'] for r in by[mode] if r['alarm'] and r['truth']}
    unique={k:sorted(alarmset(k)-alarmset('as')) for k in ('llm','as_llm')}
    def data(mode,gate,struct=True):
        return [v for v in bd if v['proposer']==mode and v['gate']==gate and ((v['kind']!='SUSPECT_MISSING')==struct)]
    def state(v):return 'ACCEPT'==v['state']
    def mat(vals):
        return {key:sum(x['useful']==t and state(x)==a for x in vals) for key,t,a in [('TP',True,True),('FP',False,True),('FN',True,False),('TN',False,False)]}
    split_matrices={m+'/'+g:{'speaker_edits':mat(data(m,g)), 'missing_flags':mat(data(m,g,False))} for m in ('llm','as') for g in ('ungated','ac','sp','as')}
    m=split_matrices['llm/as']['speaker_edits']
    fared=np.array([sum(v['id'].startswith(s+'/') and not v['useful'] and state(v) for v in data('llm','ac'))-
                    sum(v['id'].startswith(s+'/') and not v['useful'] and state(v) for v in data('llm','as')) for s in ids])
    q2=dict(false_accepts_saved=int(fared.sum()),ci=ci(weights@fared),retention=m['TP']/(m['TP']+m['FN']) if m['TP']+m['FN'] else None)
    def gains(p):
        return np.array([next(y['gain']/100 for y in cr if y['session']==s and y['cap']==budget and y['policy']==p) for s in ids])
    diffs={p:dict(point=float((gains('full')-gains(p)).sum()),**ci(weights@(gains('full')-gains(p)))) for p in ('always','full_no_llm','full_no_spatial','verify_only','unchanged','physical')}
    primary=read(eout/'C.json')[str(budget)]
    eligible=lambda v:v['lo'] is not None and v['lo']>0
    pass1=all(eligible(delta['as_llm-'+p]) and delta['as_llm-'+p]['point']>=.05 for p in ('ac','as'))
    pass2=q2['retention'] is not None and q2['retention']>=.5 and eligible(q2['ci'])
    pass3=eligible(diffs['always']) and primary['full']['gain_s']>0 and not primary['full']['overshoots']
    pass4=all(eligible(diffs[p]) for p in ('full_no_llm','full_no_spatial','verify_only'))
    quantity=Counter();examples={};arc=[]
    for s in read(ROOT/'protocol.json')['roster']:
        sid=s['session'];events=read(ROOT/'events'/f'{sid}.json')
        raw=read(ROOT/'llm'/f'{sid}.json');control=read(ROOT/'llm_current'/f'{sid}.json')
        for e,l,c in zip(events,raw,control,strict=True):
            assert all(t<=e['target']['start']+.000001 for _,_,t in e['contexts'])
            assert all(w['b']<=(e['i']+1)*BLOCK+.000001 for w in e['arms']['raw']['words'])
            assert l['keys']==c['keys'] and len(l['keys'])==len(e['options'])
            if s['split']!='test':continue
            q=read(eout/f'{sid}_outcomes.json')[e['i']-WARM];quantity['broad']+=q['broad_error'];quantity['directly_correctable']+=q['directly_correctable'];quantity['severe']+=q['error_block'];quantity['n']+=1
            j=l['selected'];aa=e['options'][j]
            turn=e['target']
            item=dict(id=e['id'],absolute_audio_start=ORIGIN+turn['start'],absolute_audio_end=ORIGIN+turn['end'],estimated_speaker=turn['speaker'],
                      asr=e['text'],LLM=aa['kind'],to=aa.get('to'),base_miss_s=q['actions']['raw']['miss']/100,base_cf_s=q['actions']['raw']['cf']/100,
                      edit_net_s=q['actions'][str(j)]['gain']/100,channel_gain_s=q['actions']['channel']['gain']/100,spatialnet_gain_s=q['actions']['spatialnet']['gain']/100)
            arc.append(item)
    for label,k in [('largest_channel_gain','channel_gain_s'),('largest_separator_gain','spatialnet_gain_s'),('worst_separator','spatialnet_gain_s'),('worst_LLM_edit','edit_net_s')]:
        case=(min if label.startswith('worst') else max)(arc,key=lambda z:z[k])
        examples[label]={name:value for name,value in case.items() if name!='asr'}
    rr=read(eout/'C_events.json')
    for r in rr:
        if r['policy'] in ('full','full_no_llm','full_no_spatial','verify_only') and r['recheck_seconds']:
            assert r['state']=='UNCERTAIN'
    save(eout/'case_records.json',arc)
    save(eout/'judgment.json',dict(primary_budget=budget,paired_recall_differences=delta,unique_detected=unique,structural_and_missing=split_matrices,
         Q2=q2,paired_net_differences_s=diffs,endpoint_pass=[bool(v) for v in (pass1,pass2,pass3,pass4)],label_counts=dict(quantity),cases=examples,
         overall='GO for independent confirmation' if all((pass1,pass2,pass3,pass4)) else 'NO-GO for a full SCOPE system on this evidence',
         current_tokens=sum(v['tokens'] for s in read(ROOT/'protocol.json')['roster'] if s['split']=='test' for v in read(ROOT/'llm_current'/f"{s['session']}.json"))))
if __name__=='__main__':main()
