"""Benchmark an actual two-stage buffered endpoint policy on held-out UMA replay windows."""
import csv as csvlib,importlib.util,resource,time,itertools,platform
from study import *
spec=importlib.util.spec_from_file_location('uma_capture',next((ROOT/'experiments').glob('E13*/src/capture.py')))
cap=importlib.util.module_from_spec(spec);spec.loader.exec_module(cap)
cfg=json.loads((out(13)/'capture_config.json').read_text());full=cap.SeatSRP(cfg)
base=out(14);windows=pd.read_csv(out(13)/'uma_evaluation_audio.csv')
# A2 is the first complete physical capture after the separate A1 calibration. Repeats are not independent meetings.
episode='A2';capture=cap.Capture(cfg['episodes'][episode])
# Preserve global sensor coordinates when steering subarrays, including displaced center.
def engine(raw):
    e=cap.SeatSRP(dict(cfg,coordinates_m=[cfg['coordinates_m'][i] for i in raw]))
    e.pos=full.pos[raw];e.i,e.j=np.triu_indices(len(raw),1);e.dist=full.dist[:,raw]
    e.phase=np.exp(2j*np.pi*(e.dist[:,e.i]-e.dist[:,e.j])[:,:,None]/343*e.freq[e.band]).astype('complex64')
    return e
masks={};engines={}
for k in [2,4,6,8,12,16]:
    for alg in ['distributed','random7','random19','random31']:
        mask=full.geometric(k,'distributed') if alg=='distributed' else np.random.default_rng(int(alg[6:])).permutation(16)[:k]
        masks[k,alg]=mask;engines[k,alg]=engine(mask)
def classify(x,key):
    m=masks[key];e=engines[key]
    v=e.pair_scores(x[:,m]).mean(1);best=v.argmax();return e.people[best],float(np.sort(v)[-1]-np.sort(v)[-2])
journal=base/'timings';journal.mkdir(exist_ok=True)
warmed=False
for r in windows.itertuples():
    dest=journal/(r.id+'.json')
    if dest.exists():continue
    t=time.perf_counter();x=capture.read(r.start,r.end);io=time.perf_counter()-t
    if not warmed:
        for key in engines:classify(x,key)
        warmed=True
    records=[]
    for key in engines:
        k,alg=key;wall=[];cpu=[]
        for rep in range(3):
            t=time.perf_counter();c=time.process_time();pred,margin=classify(x,key);cpu.append(time.process_time()-c);wall.append(time.perf_counter()-t)
        records.append(dict(k=k,strategy=alg,pred=pred,margin=margin,cpu=np.median(cpu),wall=np.median(wall)))
    t=time.perf_counter();c=time.process_time();early,margin=classify(x[:4000],(4,'distributed'));p_cpu=time.process_time()-c;p_wall=time.perf_counter()-t
    dump(dict(id=r.id,episode=episode,decode_seconds=io,early_prediction=early,early_margin=margin,early_cpu=p_cpu,early_wall=p_wall,frames=len(x),results=records),dest)
records=[json.loads(p.read_text()) for p in sorted(journal.glob('*.json'))]
labels=pd.read_csv(out(13)/'private_source_windows.csv').set_index('id');dev=[r for r in records if labels.loc[r['id'],'phase']=='development'];test=[r for r in records if labels.loc[r['id'],'phase']=='test']
assert dev and test
def fixed(r,k,strategy='distributed'):
    return next(x for x in r['results'] if x['k']==k and x['strategy']==strategy)
def policy(r,threshold):
    fall=r['early_margin']<threshold
    if fall:
        large=fixed(r,16)
        return large['pred'],16,large['cpu']+r['early_cpu'],large['wall']+r['early_wall'],True
    return r['early_prediction'],4,r['early_cpu'],r['early_wall'],False
# Take the most accurate development policy within each observed mean processing-channel budget.
thresholds=np.unique(np.r_[-np.inf,np.quantile([r['early_margin'] for r in dev],np.linspace(0,1,21)),np.inf])
choices={}
for budget in [4,6,8,12,16]:
    candidates=[]
    for theta in thresholds:
        decisions=[policy(r,theta) for r in dev];channels=np.mean([x[1] for x in decisions])
        if channels<=budget:
            correct=sum(x[0]==labels.loc[r['id'],'speaker'] for x,r in zip(decisions,dev))
            candidates.append((correct,-channels,theta))
    choices[budget]=max(candidates)[-1]
rows=[]
for r in test:
    lab=labels.loc[r['id']];ref=fixed(r,4)['pred']!=lab.speaker
    def emit(name,pred,k,cpu,wall,fall):
        # Endpoint latency includes the measured software decision and actual archival decode; nonfallback early decisions can emit at 250 ms.
        rows.append(dict(id=r['id'],speaker=lab.speaker,method=name,duration=r['frames']/16000,channels=k,prediction=pred,error=int(pred!=lab.speaker),baseline_error=int(ref),cpu_seconds=cpu,compute_seconds=wall,archive_decode_seconds=r['decode_seconds'],archive_e2e_seconds=wall+r['decode_seconds'],fallback=fall))
    for z in r['results']:emit(str(z['k'])+' '+z['strategy'],z['pred'],z['k'],z['cpu'],z['wall'],False)
    for b,t in choices.items():emit(f'Adaptive budget {b}',*policy(r,t))
df=pd.DataFrame(rows);csv(df,base/'measurements.csv')
tot=[]
for method,g in df.groupby('method'):
    both=g.error.astype(bool);ref=g.baseline_error.astype(bool)
    # One source meeting. Interval resampling is descriptive, not a population-level meeting CI.
    tot.append(dict(method=method,n=len(g),sae=100*g.error.mean(),errors=g.error.sum(),recovered=(ref&~both).sum(),introduced=(~ref&both).sum(),net=ref.sum()-both.sum(),mean_channels=g.channels.mean(),mean_cpu_ms=1000*g.cpu_seconds.mean(),mean_wall_ms=1000*g.compute_seconds.mean(),p95_wall_ms=1000*g.compute_seconds.quantile(.95),compute_rtf=g.compute_seconds.sum()/g.duration.sum(),archive_rtf=g.archive_e2e_seconds.sum()/g.duration.sum(),mean_archive_decode_ms=1000*g.archive_decode_seconds.mean(),invocations=len(g)+g.fallback.sum(),full_fallbacks=g.fallback.sum()))
tab=pd.DataFrame(tot);tab['pareto']=[not ((tab.mean_cpu_ms<=r.mean_cpu_ms)&(tab.sae<=r.sae)&((tab.sae<r.sae)|(tab.mean_cpu_ms<r.mean_cpu_ms))).any() for r in tab.itertuples()]
csv(tab,base/'pareto.csv')
dump(dict(episode=episode,heldout_source_windows=len(test),development_source_windows=len(dev),seed=SEED,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,device=platform.processor(),gpu_used=False,warmup='one invocation per fixed mask before timing; 3 repeats per query; median wall and CPU; one early decision per query',thresholds={str(b):str(t) for b,t in choices.items()},scope='Archive decoding and pre-recorded 16 channels. Timing excludes model init; fixed mask selection and FFT included. Offline full-window costs measured separately; adaptive sequential cost is sum of measured early and endpoint calls. Requires synchronized multichannel ring buffer for fallback, max 2 s = 2,048,000 bytes float32. No hardware power or USB effects measured.'),base/'benchmark.json')
dump(dict(status='PARTIAL',expected_samples=len(test),processed_samples=len(test),failed_samples=0,dataset='UMA-16 physical replay of ICSI Bmr031',verification_status='Warm repeated CPU measurements on actual raw 16-channel recordings; disjoint calibration/dev/test source windows',blocker='',next_action='Summarize Pareto and measure paired DER/time diagnostics'),base/'main_status.json')
