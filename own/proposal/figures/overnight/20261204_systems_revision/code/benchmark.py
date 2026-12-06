"""Actual endpoint-to-label CPU replay on a stratified probability sample of detected segments."""
from shared import *
import csv,tempfile,time,resource,random,statistics
import numpy as np
from scipy.special import softmax
from common.data_adapters.audio_features import load,notsofar,distance,unit
from speechbrain.inference.speaker import EncoderClassifier
import torch
torch.set_num_threads(1);torch.manual_seed(SEED)
cfg=readj(src(14)/'endpoint_config.json')
centers=readj(ROOT/'acoustic-only/results/enrollment.json');angles=readj(ROOT/'spatial-only/results/enrollment.json')
arr=notsofar()
def timed(mid,rec,seg,method):
    start=time.perf_counter_ns();cpu=time.process_time_ns()
    a,b=seg['a'],seg['b'];paths=rec['channels'];mult=method=='uniform'
    t=time.perf_counter_ns();x=load(paths if mult else paths[:1],a,b);io=time.perf_counter_ns()-t
    def pad(x):return np.pad(x,((0,max(0,1024-len(x))),(0,0)))
    x=pad(x)
    with torch.inference_mode():emb=unit(net.encode_batch(torch.from_numpy(np.ascontiguousarray(x[:,0]))[None,:],normalize=False).flatten().numpy())
    c=np.array([float(emb@vec) for vec in vcs]);pred=int(c.argmax());decision=0
    if method=='gate':
        t=time.perf_counter_ns();ordered=np.sort(c);mult=ordered[-1]-ordered[-2]<cfg['margin_threshold'];decision=time.perf_counter_ns()-t
        if mult:
            t=time.perf_counter_ns();extra=pad(load(paths[1:],a,b));x=np.column_stack([x,extra]);io+=time.perf_counter_ns()-t
    if mult:
        doa=arr(x);s=distance(doa,dirs)
        pred=int((softmax(c/cfg['voice_temp'])+softmax(-s/cfg['spatial_temp'])).argmax())
    return dict(label=labels[pred],called=int(mult),wall_ms=(time.perf_counter_ns()-start)/1e6,cpu_ms=(time.process_time_ns()-cpu)/1e6,io_ms=io/1e6,gate_ms=decision/1e6)
census='--census' in sys.argv
folder=RES/('timing_census' if census else 'timing');folder.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as cache:
    loadtime=time.monotonic();base=ROOT/'acoustic-only/checkpoint'
    net=EncoderClassifier.from_hparams(source=str(base),savedir=cache,overrides={'pretrained_path':str(base)},run_opts={'device':'cpu'});loadtime=time.monotonic()-loadtime
    for rec in readj(src(12)/'recordings.json'):
        mid=rec['meeting_id'];dst=folder/(mid+'.csv')
        if mid not in cfg['official_eval_meetings'] or dst.exists():continue
        scores=readj(src(12)/'diarizen_candidate_scores'/(mid+'.json'))
        labels=sorted(centers[mid]);vcs=[unit(np.array(centers[mid][q]['centroid'],np.float32)) for q in labels];dirs=np.array([angles[mid][q]['representative_deg'] for q in labels])
        groups={False:[],True:[]}
        for i,r in enumerate(scores):
            if not r['cosine']:continue
            v=sorted(r['cosine'].values());groups[v[-1]-v[-2]<cfg['margin_threshold']].append(i)
        rows=[]
        for _ in range(3):timed(mid,rec,scores[next(i for ids in groups.values() for i in ids)],'uniform')
        for gate,ids in groups.items():
            selected=ids if census else sorted(ids,key=lambda i:rankkey(mid,i))[:5]
            for i in selected:
                r=scores[i];c=np.array([r['cosine'][q] for q in labels]);s=np.array([r['angular_distance'][q] for q in labels])
                voice=labels[c.argmax()];mix=labels[(softmax(c/cfg['voice_temp'])+softmax(-s/cfg['spatial_temp'])).argmax()]
                for rep in range(1 if census else 3):
                    for method in sorted(['voice','gate','uniform'], key=lambda p:rankkey(mid,i,rep,p)):
                        obs=timed(mid,rec,r,method);expected=mix if method=='uniform' or method=='gate' and gate else voice
                        rows.append(dict(meeting_id=mid,segment=i,method=method,rep=rep,weight=len(ids)/len(selected),stratum=int(gate),expected=expected,**obs))
        tmp=dst.with_suffix('.partial')
        with tmp.open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        tmp.replace(dst);print(mid,len(rows),flush=True)
writej(folder/'protocol.json',dict(model_load_s=loadtime,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,reps=1 if census else 3,population='all official segments exactly once per policy' if census else 'all valid DiariZen eval segments; up to five per meeting x precomputed gate stratum by hash, inverse-probability weighting',includes='warm filesystem reads, ECAPA, actual conditional SRP, endpoint to identity. Offline host CPU. Detector and enrollment excluded.'))
