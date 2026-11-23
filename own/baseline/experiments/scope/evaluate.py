"""Paired cohort scoring and exact budget-constrained offline upper bound."""
from collections import Counter,defaultdict
from copy import deepcopy
from itertools import groupby
from time import perf_counter
from sklearn.metrics import roc_curve
from .common import *
from .policy import load,scores,MODES,good
from .decisions import POLICIES,proposal,verify,run
from .scoring import choice,prepare,assignment,track,outcome

def confusion(y,h):
    return {k:sum(bool(t)==v and bool(p)==w for t,p in zip(y,h,strict=True))
            for k,v,w in [('TP',1,1),('FP',0,1),('FN',1,0),('TN',0,0)]}
def ratio(a,b):return float(a/b) if b else None

def matched(y,s):
    if len(set(y))<2:return None
    fp,tp,_=roc_curve(y,s,drop_intermediate=False)
    return float(np.interp(.10,fp,tp))

def oracle(events,cap,structural):
    frontier=[(0.,0,[])]
    for e in events:
        tab=e['truth']['actions']
        free=max(range(len(e['options'])),key=lambda j:tab[str(j)]['gain']) if structural else 'raw'
        choices=[(free,0.)]+[(k,e['costs'][k]) for k in ARMS[1:]]
        pool=sorted([(cost+c,gain+tab[str(k)]['gain'],past+[k])
                     for cost,gain,past in frontier for k,c in choices if cost+c<=cap],key=lambda v:(v[0],-v[1]))
        frontier=[]
        for row in pool:
            if not frontier or row[1]>frontier[-1][1]:frontier.append(row)
    return frontier[-1][2]

def oracle_rows(events,cap,structural):
    records=[]
    for e,k in zip(events,oracle(events,cap,structural),strict=True):
        cost=e['costs'][k] if k in ARMS[1:] else 0.
        records.append(dict(id=e['id'],code=k,state='ORACLE',arm=None,extra=cost,features=0.,decision=0.,recheck_seconds=cost,
            latency=e['costs']['raw']+cost,base=e['costs']['raw']+e['warm_seconds'],input_tokens=0,output_tokens=0))
    return records

def prep_policy(e):
    return {k:v for k,v in e.items() if k not in ('truth','arms')}

def matrix_a(rows,f):
    table={};records=[]
    for mode in MODES:
        m=f['models'][mode];y=[];p=[];h=[];nets=[];alerts=Counter();prop=Counter()
        for e in rows:
            pred=prep_policy(e);d,_=scores(pred,mode,m);j=proposal(pred,mode,m);kind=e['options'][j]['kind']
            label=e['truth']['error_block'];g=e['truth']['actions'][str(j)]['gain'];alarm=d>=m['alarm']
            y.append(label);p.append(d);h.append(alarm);nets.append(g)
            if j:prop['good' if good(e,j) else 'false']+=1
            alerts[kind]+=1
            records.append(dict(id=e['id'],session=e['session'],mode=mode,truth=label,detect=d,alarm=bool(alarm),option=j,kind=kind,gain=g/100))
        c=confusion(y,h);table[mode]=dict(**c,recall=ratio(c['TP'],c['TP']+c['FN']),FPR=ratio(c['FP'],c['FP']+c['TN']),
            precision=ratio(c['TP'],c['TP']+c['FP']),matched_recall=matched(y,p),threshold=m['alarm'],actions=dict(alerts),
            correct_proposals=prop['good'],false_proposals=prop['false'],net_s=sum(nets)/100)
    return table,records

def matrix_b(rows,f):
    out={};examples=[]
    for proposal_mode in ('llm','as'):
        for gate in ('ungated','ac','sp','as'):
            counter=Counter();valid=[];accepted=[];net=hits=losses=cf=0
            for e in rows:
                clean=prep_policy(e);j=proposal(clean,proposal_mode,f['models'][proposal_mode])
                if not j:continue
                state='ACCEPT' if gate=='ungated' else verify(clean,j,f['models'][gate],gate)
                t=good(e,j);ok=state=='ACCEPT';counter[state]+=1;valid.append(t);accepted.append(ok)
                k=e['options'][j]['kind'];z=e['truth']['actions'][str(j)]
                raw=e['truth']['actions']['raw']
                if ok and k!='SUSPECT_MISSING':
                    net+=z['gain'];hits+=z['recovered'];losses+=z['damaged'];cf+=raw['cf']-z['cf']
                examples.append(dict(id=e['id'],proposer=proposal_mode,gate=gate,kind=k,state=state,useful=t,
                    edit_net_s=z['gain']/100,damaged_s=z['damaged']/100))
            c=confusion(valid,accepted)
            out[proposal_mode+'/'+gate]=dict(**c,decisions=dict(counter),n=len(valid),gain_s=net/100,recovered_s=hits/100,damage_s=losses/100,cf_reduction_s=cf/100)
    return out,examples

def rollout(session,events,sc,logs,pol,cap,prof,config):
    chosen=[choice(e,x['code'])[0] for e,x in zip(events,logs,strict=True)]
    spans=sum(chosen,[]);keys=sorted({t['speaker'] for t in spans})
    remap=assignment(sc['ref'],track(spans,keys,sc['clock']),keys,sc['names'])
    result=Counter();per=[];hit=np.zeros(len(sc['names']));ref=np.zeros_like(hit)
    times=[];compute=0.;base=0.;work=0.;llm_cost=0.
    for e,x in zip(events,logs,strict=True):
        raw=e['truth']['actions']['raw'];v=e['truth']['actions'][str(x['code'])]
        aligned,_=outcome(sc,e,x['code'],remap)
        hit+=aligned['hits'];ref+=aligned['exposure']
        for k in ('I','D','S','refwords','ref','gain','damaged','recovered'):result[k]+=v[k]
        for k in ('cf','miss','fa','error'):result[k]+=aligned[k]
        result['base_error']+=raw['error'];result['gain_blocks']+=int(v['gain']>10);result['damage_blocks']+=int(v['gain']< -10)
        result['calls']+=int(x['recheck_seconds']>0);result['input_tokens']+=x['input_tokens'];result['output_tokens']+=x['output_tokens']
        times.append(x['latency']);compute+=x['extra'];base+=x['base']
        i=e['i'];work+=prof['py'][str(i)]['raw']
        if i==WARM:work+=sum(prof['py'][str(j)]['raw'] for j in range(WARM))
        if x['features'] and pol in ('physical','full','full_no_llm','full_no_spatial','verify_only'):
            work+=prof['py'][str(i)]['embedding']
            if i==WARM:work+=sum(prof['py'][str(j)]['embedding'] for j in range(WARM))
        if x['features'] and pol in ('physical','full','full_no_llm','verify_only'):
            work+=prof['phase']*(1+WARM if i==WARM else 1)
        if x['recheck_seconds']:
            work+=prof['py'][str(i)][x['code']]
            if x['code']=='spatialnet':work+=prof['net']
        if x['input_tokens']:
            # Decoder linear projections only; actual prompt length, one scored next-token distribution.
            n=x['input_tokens'];d=config['hidden_size'];kv=d*config['num_key_value_heads']//config['num_attention_heads']
            fl=2*(n*config['num_hidden_layers']*(2*d*d+2*d*kv+3*d*config['intermediate_size'])+d*config['vocab_size'])
            llm_cost+=fl
        per.append(x|dict(session=session,policy=pol,budget=cap,reference_s=v['ref']/100,net_s=v['gain']/100,
              recovered_s=v['recovered']/100,damage_s=v['damaged']/100,WER_edits=v['I']+v['D']+v['S']))
    return dict(session=session,policy=pol,cap=cap,**result,compute=compute,base_s=base,estimated_supported_flops=work+llm_cost,
                llm_projection_flops=llm_cost,over_budget=compute>cap+.002,latencies=times,recalls=(hit[ref>0]/ref[ref>0]).tolist()),per

def aggregate(rows):
    tot=lambda key:sum(r.get(key,0) for r in rows)
    latency=[v for r in rows for v in r['latencies']]
    return dict(n_meetings=len(rows),n=len(latency),gain_s=tot('gain')/100,damage_s=tot('damaged')/100,recovered_s=tot('recovered')/100,
        improved_blocks=tot('gain_blocks'),worsened_blocks=tot('damage_blocks'),WER=(tot('I')+tot('D')+tot('S'))/tot('refwords'),
        I=tot('I'),D=tot('D'),S=tot('S'),words=tot('refwords'),DER=tot('error')/tot('ref'),confusion=tot('cf')/tot('ref'),
        speaker_macro_recall=np.mean([v for r in rows for v in r['recalls']]),extra_s=tot('compute'),calls=tot('calls'),
        RTF=(tot('compute')+tot('base_s'))/(len(rows)*COUNT*BLOCK),latency_p50=float(np.median(latency)),latency_p95=float(np.quantile(latency,.95)),
        input_tokens=tot('input_tokens'),output_tokens=tot('output_tokens'),flops_covered=tot('estimated_supported_flops'),
        overshoots=tot('over_budget'))
def main():
    f=read(ROOT/'frozen_policy.json')
    assert sha(ROOT/'endpoints.json')==f['endpoints']
    for name,value in f['code'].items():assert sha(Path(__file__).with_name(name))==value
    rows=load('test',True)
    assert not set(f['dev_ids'])&{e['id'] for e in rows}
    A,ad=matrix_a(rows,f);B,bd=matrix_b(rows,f);C={};cs=[];per=[]
    prof={'phase':read(ROOT/'flops_phase.json')['estimated_block_flops'],'py':read(ROOT/'flops_pyannote.json')['counts'],'net':read(ROOT/'flops_spatialnet.json')['counts']['block']}
    cfg=read(MODEL/'text/config.json');roster={r['session']:r for r in read(ROOT/'protocol.json')['roster']}
    for sid,g in groupby(rows,key=lambda v:v['session']):
        events=list(g);sc=prepare(roster[sid],events)
        for cap in [*f['extra_budgets'],1000000.]:
            for pol in (*POLICIES,'oracle_recheck','oracle_joint'):
                if pol.startswith('oracle'):logs=oracle_rows(events,cap,pol=='oracle_joint')
                else:logs=run([prep_policy(e) for e in events],pol,cap,f)
                su,pr=rollout(sid,events,sc,logs,pol,cap,prof,cfg);cs.append(su);per+=pr
        save(ROOT/'evaluation'/f'{sid}_outcomes.json',[e['truth'] for e in events])
    for c in [*f['extra_budgets'],1000000.]:
        C[str(c)]={p:aggregate([r for r in cs if r['policy']==p and r['cap']==c]) for p in (*POLICIES,'oracle_recheck','oracle_joint')}
    for name,d in [('A',A),('A_events',ad),('B',B),('B_events',bd),('C',C),('C_sessions',cs),('C_events',per)]:
        save(ROOT/'evaluation'/(name+'.json'),d)
    print('evaluated',len(rows),len(cs),'sessions x policies x budgets',flush=True)
if __name__=='__main__':main()
