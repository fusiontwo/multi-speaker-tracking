"""Physical seven-channel waveform factorial. Development-only subset search, causal prefix and aligned PHAT."""
from shared import *
import itertools,time,math,statistics
import numpy as np,pandas as pd
from scipy.fft import rfft
from common.data_adapters.audio_features import notsofar,load,distance,circular,Array
from decimal import Decimal,ROUND_CEILING
from collections import defaultdict
A=notsofar();rate=16000;hop=256;win=512
masks=[m for k in (2,4,6,7) for m in itertools.combinations(range(7),k)]
inds={m:np.flatnonzero(np.isin(A.i,m)&np.isin(A.j,m)) for m in masks}
eng={m:Array(A.xy[list(m)]) for m in masks}
en=pd.read_csv(ROOT/'manifests/S/enrollment.csv');ev=pd.read_csv(ROOT/'manifests/S/evaluation.csv')
labels=pd.read_csv(ROOT/'manifests/evaluation.csv')[KEY+['speaker','split']]
ev=ev.merge(labels,on=KEY,validate='one_to_one')
def paths(r):return [ROOT/'data'/c for c in json.loads(r.channels)]
def frames(x):
    if len(x)<win:x=np.pad(x,((0,win-len(x)),(0,0)))
    ff=rfft(np.lib.stride_tricks.sliding_window_view(x,win,axis=0)[::hop]*A.window,axis=-1)[:,:,A.band]
    cc=ff[:,A.i,:]*ff[:,A.j,:].conj()
    return cc/np.maximum(abs(cc),1e-12)
def perpair(mean):return np.einsum('gpf,pf->pg',A.steer,mean,optimize=False).real
def profiles(meeting,used):
    acc={m:defaultdict(list) for m in used}
    for r in en[en.meeting_id.eq(meeting)].itertuples():
        v=perpair(A.phat(load(paths(r),r.start_time,r.end_time)))
        for m in used:acc[m][r.speaker].append(v[inds[m]].sum(0).argmax())
    return {m:{s:circular(angles) for s,angles in speakers.items()} for m,speakers in acc.items()}
def identify(spectrum,profile):
    doa=spectrum.argmax();a=sorted((distance(float(doa),v),k) for k,v in profile.items())
    return a[0][1],a[1][0]-a[0][0]
def show(m):return ''.join(map(str,m))
def save(df,name):df.to_csv(DATA/(name+'.csv'),index=False)
def run():
    db=[]
    for mid,g in ev[ev.split.eq('dev_set')].groupby('meeting_id'):
        prof=profiles(mid,masks)
        for r in g.itertuples():
            x=load(paths(r),r.start_time,r.end_time);base=perpair(A.phat(x));pr=perpair(A.phat(x[:2000]))
            for m in masks:
                pred,_=identify(base[inds[m]].sum(0),prof[m]);_,margin=identify(pr[inds[m]].sum(0),prof[m])
                db.append(dict(meeting_id=mid,utterance_id=r.utterance_id,k=len(m),mask=show(m),error=pred!=r.speaker,pilot_margin=margin))
    dev=pd.DataFrame(db);save(dev,'channel_dev_exhaustive')
    def pick(k,include=()):
        pool=[m for m in masks if len(m)==k and set(include)<=set(m)]
        rates=dev.groupby('mask').error.mean()
        return min(pool,key=lambda m:(rates[show(m)],-np.linalg.norm(A.xy[list(m)][:,None]-A.xy[list(m)],axis=2).max(),m))
    best={k:pick(k) for k in (2,4,6,7)}
    stages=[(best[k],pick(l,best[k])) for k,l in [(2,4),(2,7),(4,6),(4,7),(6,7)]]
    used=sorted(set(best.values())|{m for pair in stages for m in pair})
    cut={m:float(dev[dev['mask'].eq(show(m))].pilot_margin.quantile(.5)) for m,_ in stages}
    writej(RES/'channel_design.json',dict(fixed={k:show(m) for k,m in best.items()},nested=[list(map(show,s)) for s in stages],thresholds={show(m):t for m,t in cut.items()},threshold_rule='development median 125 ms core direction margin; no eligible switch before requested delay; same decision for each buffer arm',pair_distance_m={show(m):np.linalg.norm(A.xy[list(m)][:,None]-A.xy[list(m)],axis=2).tolist() for m in used}))
    dev_routes='--development-routes' in sys.argv
    stage_cost='--all-stage-cost' in sys.argv
    raw=[];bench=[]
    benchmark_policies={}
    if stage_cost:
        decisions=readj(RES/'development_route.json')
        benchmark_policies={f'{len(m)}to{len(e)}_'+('buffer' if h else 'suffix'):(m,e,.25,h) for m,e in stages for h in (0.,.25)}
        for q,entry in decisions.items():
            stage=next((m,e) for m,e in stages if (len(m),len(e))==(entry['k'],entry['end_k']))
            benchmark_policies[q]=(*stage,entry['delay'],entry['history'])
    split='dev_set' if dev_routes else 'eval_set'
    for mid,g in ev[ev.split.eq(split)].groupby('meeting_id'):
        prof=profiles(mid,used)
        for r in g.itertuples():
            pp=paths(r);x=load(pp,r.start_time,r.end_time);ns=len(x);ff=frames(x);total=len(ff)
            full=perpair(ff.mean(0));prefix=perpair(A.phat(x[:2000]))
            suffixes={}
            base={m:identify(full[inds[m]].sum(0),prof[m])[0] for m in used}
            pilot={m:identify(prefix[inds[m]].sum(0),prof[m])[1] for m in cut}
            def put(**v):raw.append(dict(meeting_id=mid,utterance_id=r.utterance_id,duration=ns/rate,**v))
            for k,m in best.items():
                put(policy='fixed',core=show(m),expanded=show(m),delay=0,history=0,pred=base[m],request=False,sample_visits=k*ns,pair_frames=len(inds[m])*total,buffer_bytes=0,decision_sample_visits=0,captured_samples=k*ns)
            for core,exp in stages:
                extra=np.setdiff1d(inds[exp],inds[core]);pframes=max(1,1+(min(ns,2000)-win)//hop)
                for delay in (.125,.25,.5,1.):
                    trigger=pilot[core]<=cut[core] and ns>=round(delay*rate)
                    for history in (0.,.125,.25,.5,1.):
                        if history>delay:continue
                        start=math.ceil(max(0,delay-history)*rate/hop)
                        # A new channel contributes only complete windows. Full buffering includes the original padded frame.
                        count=max(0,total-start) if trigger and ns-start*hop>=win else 0
                        spec=full[inds[core]].sum(0)
                        if count:
                            if start==0:pred=base[exp]
                            else:
                                suffix=suffixes.get(start)
                                if suffix is None:suffix=perpair(ff[start:].mean(0))
                                suffixes[start]=suffix
                                pred=identify(spec+suffix[extra].sum(0)*(count/total),prof[exp])[0]
                        else:pred=base[core]
                        k=len(core);add=len(exp)-k;read_extra=max(0,ns-start*hop) if count else 0
                        put(policy='dynamic',core=show(core),expanded=show(exp),delay=delay,history=history,pred=pred,request=trigger,
                            sample_visits=k*ns+add*read_extra+k*min(ns,2000),decision_sample_visits=k*min(ns,2000),
                            pair_frames=len(inds[core])*(total+pframes)+len(extra)*count,buffer_bytes=4*add*min(round(history*rate),ns),
                            captured_samples=(len(exp)*ns if history else k*ns+add*max(0,ns-round(delay*rate))*int(trigger)))
            # Actual direct execution, repeated with balanced order. Cap 5 hash-selected windows per meeting.
            if dev_routes or r.utterance_id not in set(sorted(g.utterance_id,key=lambda u:rankkey(mid,u))[:5]):continue
            def direct(policy):
                start=time.process_time_ns();wall=time.perf_counter_ns();gate_cpu=0
                if policy.startswith('fixed'):
                    m=best[int(policy[-1])];wv=load([pp[j] for j in m],r.start_time,r.end_time)
                    pred=identify(eng[m].spectrum(eng[m].phat(wv)),prof[m])[0]
                else:
                    m,exp,delay,history=benchmark_policies[policy] if stage_cost else (*stages[3],.25,.25 if policy=='buffer' else 0.)
                    corepaths=[pp[j] for j in m];a=Decimal(str(r.start_time));z=Decimal(str(r.end_time))
                    a=(a*rate).to_integral_value(rounding=ROUND_CEILING)/rate
                    t=time.process_time_ns();q=load(corepaths,a,min(z,a+Decimal('.125')))
                    _,margin=identify(eng[m].spectrum(eng[m].phat(q)),prof[m]);gate_cpu=(time.process_time_ns()-t)/1e6
                    w=load(corepaths,a,z);core_ph=eng[m].phat(w)
                    pred=identify(eng[m].spectrum(core_ph),prof[m])[0]
                    first=math.ceil((delay-history)*rate/hop)*hop
                    if margin<=cut[m] and ns>=round(delay*rate) and ns-first>=win:
                        xp=[j for j in exp if j not in m]
                        y=load([pp[j] for j in xp],a+Decimal(first)/rate,z)
                        xx=np.empty((len(y),len(exp)),np.float32);xx[:,[exp.index(j) for j in m]]=w[first:];xx[:,[exp.index(j) for j in xp]]=y
                        addph=eng[exp].phat(xx);pairmap=[list(zip(eng[exp].i,eng[exp].j)).index((exp.index(m[i]),exp.index(m[j]))) for i,j in zip(eng[m].i,eng[m].j)]
                        addph*=max(1,1+(len(y)-win)//hop)/total;addph[pairmap]=core_ph
                        pred=identify(eng[exp].spectrum(addph),prof[exp])[0]
                return pred,(time.process_time_ns()-start)/1e6,(time.perf_counter_ns()-wall)/1e6,gate_cpu
            policies=['fixed2','fixed4','fixed6','fixed7','buffer','suffix']
            if stage_cost:policies=['fixed2','fixed4','fixed6','fixed7',*benchmark_policies]
            if not any(row['meeting_id']==mid for row in bench):
                for pol in policies:direct(pol)
            for rep in range(3):
                for pol in sorted(policies,key=lambda p:rankkey(mid,r.utterance_id,rep,p)):
                    pred,c,w,gate=direct(pol)
                    bench.append(dict(meeting_id=mid,utterance_id=r.utterance_id,rep=rep,policy=pol,pred=pred,cpu_ms=c,wall_ms=w,decision_cpu_ms=gate,weight=len(g)/min(5,len(g))))
        print(mid,len(raw),flush=True)
    if dev_routes:
        rows=pd.DataFrame(raw).merge(labels[KEY+['speaker']],on=KEY,validate='many_to_one')
        rows['k']=rows.core.str.len();rows['end_k']=rows.expanded.str.len();rows['error']=rows.pred.ne(rows.speaker)
        summary=rows.groupby(['policy','k','end_k','delay','history'],as_index=False).agg(n=('error','size'),errors=('error','sum'),pair_frames=('pair_frames','sum'),visits=('sample_visits','sum'))
        save(summary,'development_routes')
        choices={}
        for k in (4,6):
            bound=summary.query("policy=='fixed' and k==@k").pair_frames.iloc[0]
            valid=summary[(summary.policy=='dynamic')&(summary.pair_frames<=bound)]
            choices['dev_best_under_fixed'+str(k)]=valid.sort_values(['errors','pair_frames','visits','k']).iloc[0].to_dict()
        writej(RES/'development_route.json',choices)
    elif stage_cost:
        save(pd.DataFrame(bench),'channel_stage_timings')
    else:
        save(pd.DataFrame(raw),'channel_trials');save(pd.DataFrame(bench),'channel_timings')
if __name__=='__main__':run()
