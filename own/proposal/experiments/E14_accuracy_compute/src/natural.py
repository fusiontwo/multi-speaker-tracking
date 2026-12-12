from study import *
from common.data_adapters.audio_features import Array,notsofar,load,circular,distance
import time,resource
dst=out(14);folder=dst/'notsofar_timing';folder.mkdir(exist_ok=True)
d=aligned();v=pd.read_csv(ROOT/'manifests/S/evaluation.csv').set_index(KEY);en=pd.read_csv(ROOT/'manifests/S/enrollment.csv')
mask_dir=out(13)/'notsofar_masks'
masks=pd.concat([pd.read_csv(f) for f in mask_dir.glob('*.csv')]);algs=['distributed','central','random7','random19','random31'];masks=masks[masks.strategy.isin(algs)]
arr=notsofar();engines={}
for text in masks['mask'].unique():
    channel=[int(s) for s in text.split()];engines[text]=(channel,Array(arr.xy[channel]))
for mid,g in d[d.split.isin(['dev_set','eval_set'])].groupby('meeting_id'):
    dest=folder/(mid+'.csv')
    if dest.exists():continue
    rec=[];prof={};enr=en[en.meeting_id==mid]
    maskinfo=masks[masks.meeting_id==mid]
    for mask,(ch,eng) in engines.items():
        if mask not in set(maskinfo['mask']):continue
        angles={}
        for r in enr.itertuples():
            pp=json.loads(r.channels); x=load([ROOT/'data'/pp[i] for i in ch],r.start_time,r.end_time);angles.setdefault(r.speaker,[]).append(eng(x))
        prof[mask]={s:circular(vals) for s,vals in angles.items()}
    for r in g.itertuples():
        paths=[ROOT/'data'/p for p in json.loads(v.loc[(mid,r.utterance_id),'channels'])]
        cases=maskinfo[maskinfo.utterance_id==r.utterance_id]
        for mask,rows in cases.groupby('mask'):
            ch,eng=engines[mask];centers=prof[mask];times=[];io=[];cpu=[]
            for repeat in range(3):
                a=time.perf_counter();cc=time.process_time();x=load([paths[i] for i in ch],r.start_time,r.end_time);b=time.perf_counter()
                doa=eng(x);distances={s:distance(doa,z) for s,z in centers.items()};pred=min(distances,key=distances.get);end=time.perf_counter()
                times.append(end-b);cpu.append(time.process_time()-cc);io.append(b-a)
            ordered=sorted(distances.values());margin=ordered[1]-ordered[0]
            for rr in rows.itertuples():
                rec.append(dict(meeting_id=mid,utterance_id=r.utterance_id,k=rr.k,strategy=rr.strategy,mask=mask,prediction=pred,prior_prediction=rr.prediction,margin=margin,compute_ms=1000*np.median(times),io_ms=1000*np.median(io),cpu_ms=1000*np.median(cpu)))
    csv(pd.DataFrame(rec),dest)
allrows=pd.concat([pd.read_csv(f) for f in folder.glob('*.csv')]);allrows=allrows.merge(d[KEY+['split','speaker','duration']],on=KEY)
# Matmul reduction order may move exactly tied SRP peaks; log both implementations.
dev=allrows[allrows.split=='dev_set'];test=allrows[allrows.split=='eval_set'];methods=[]
def pair(tab):
    t=tab[tab.strategy=='distributed'];a=t[t.k==4].set_index(KEY);b=t[t.k==7].set_index(KEY).reindex(a.index);return a,b
va,vb=pair(dev);ta,tb=pair(test);config={}
for budget in [4,4.5,5,5.5,6,6.5,7]:
    cs=[]
    for th in np.r_[-np.inf,np.quantile(va.margin,np.linspace(0,1,41)),np.inf]:
        go=va.margin<th;mean=4+3*go.mean()
        if mean<=budget:cs.append((np.mean(np.where(go,vb.prediction,va.prediction)==va.speaker),-mean,th))
    th=max(cs)[-1];config[str(budget)]=str(th);t=time.perf_counter();go=ta.margin.to_numpy()<th;comp=(time.perf_counter()-t)*1000/len(ta)
    # Cost of a full second pass is charged, including repeated channel reads, for the buffered endpoint policy.
    h=ta.copy();h['prediction']=np.where(go,tb.prediction,ta.prediction);h['channels']=4+3*go;h['invocations']=1+go.astype(int);h['compute_ms']+=go*tb.compute_ms+comp;h['io_ms']+=go*tb.io_ms;h['cpu_ms']+=go*tb.cpu_ms;h['method']=f'Adaptive {budget:g}';methods.append(h.reset_index())
for (k,s),t in test.groupby(['k','strategy']):
    methods.append(t.assign(channels=k,invocations=1,method=f'{k} {s}'))
z=pd.concat(methods);csv(z,dst/'notsofar_policy_predictions.csv')
summary=[]
for name,g in z.groupby('method'):
    g=g.set_index(KEY);err=g.prediction!=g.speaker;ref=ta.prediction.reindex(g.index)!=g.speaker;g=g.reset_index();err=err.to_numpy();ref=ref.to_numpy()
    rr,lo,hi=cluster(g,err,np.ones(len(g)));delta,dl,dh=cluster(g,ref.astype(int)-err.astype(int),np.ones(len(g)))
    h=g.assign(H=g.prediction,H_ok=True)
    der=100*sum(o.loc[~mapped(o,'H'),'duration'].sum() for _,o in h.groupby('meeting_id'))/h.duration.sum()
    summary.append(dict(policy=name,n=len(g),sae=rr,low=lo,high=hi,der=der,errors=err.sum(),recovered=(ref&~err).sum(),new_errors=(~ref&err).sum(),net_pp=delta,net_low=dl,net_high=dh,channels=g.channels.mean(),invocations=g.invocations.sum(),cpu_ms=g.cpu_ms.mean(),compute_ms=g.compute_ms.mean(),io_ms=g.io_ms.mean(),rtf=(g.io_ms+g.compute_ms).sum()/1000/g.duration.sum()))
tab=pd.DataFrame(summary);tab['pareto_cpu']=[not ((tab.cpu_ms<=r.cpu_ms)&(tab.sae<=r.sae)&((tab.sae<r.sae)|(tab.cpu_ms<r.cpu_ms))).any() for r in tab.itertuples()]
csv(tab,dst/'notsofar_pareto.csv');dump(dict(validation_thresholds=config,warmup='enrollment and repeated reads before evaluation, three repeats, per-window median; offline endpoint policy',baseline_pred_differences=int((allrows.prediction!=allrows.prior_prediction).sum()),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),dst/'notsofar_benchmark.json')
dump(dict(status='PARTIAL',expected_samples=len(ta),processed_samples=len(ta),failed_samples=0,dataset='NOTSOFAR-1 official eval and physical UMA replay',verification_status='Measured per-mask CPU, I/O and wall timings plus held-out signed error recovery; keeping exploratory simulation and physical recordings separate',blocker='',next_action='Cross-check Pareto and language/voice compute accounting'),dst/'natural_status.json')
