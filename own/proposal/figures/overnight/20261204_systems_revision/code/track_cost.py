"""Census of waveform-to-ID processing on the same underlying detected tracks. Offline detector cost excluded."""
from shared import *
import csv,time,tempfile,resource
import numpy as np,torch
from scipy.special import softmax
from speechbrain.inference.speaker import EncoderClassifier
from common.data_adapters.audio_features import unit,load,notsofar,distance
torch.set_num_threads(1);torch.manual_seed(SEED)
cfg=readj(src(14)/'endpoint_config.json');decision=readj(RES/'sparse_track_design.json')['chosen']
vprof=readj(ROOT/'acoustic-only/results/enrollment.json');sprof=readj(ROOT/'spatial-only/results/enrollment.json');array=notsofar()
dst=RES/'track_cost';dst.mkdir(exist_ok=True)
def embed(w,vs):
    if len(w)<1024:w=np.pad(w,(0,1024-len(w)))
    with torch.inference_mode():e=unit(net.encode_batch(torch.from_numpy(np.ascontiguousarray(w))[None,:],normalize=False).flatten().numpy())
    return np.array([float(e@vec) for vec in vs])
with tempfile.TemporaryDirectory() as cache:
    ckpt=ROOT/'acoustic-only/checkpoint';net=EncoderClassifier.from_hparams(source=str(ckpt),savedir=cache,overrides={'pretrained_path':str(ckpt)},run_opts={'device':'cpu'})
    for rec in readj(src(12)/'recordings.json'):
        mid=rec['meeting_id'];out=dst/(mid+'.csv')
        if mid not in cfg['official_eval_meetings'] or out.exists():continue
        roster=sorted(vprof[mid]);vs=[unit(np.asarray(vprof[mid][s]['centroid'],dtype=np.float32)) for s in roster]
        dirs=np.array([sprof[mid][s]['representative_deg'] for s in roster]);spans=readj(src(12)/'diarizen'/(mid+'.json'));native=readj(src(12)/'diarizen_native'/(mid+'.json'))
        tracks=sorted({z['speaker'] for z in native})
        active=[tuple(sorted({z['speaker'] for z in native if z['a']<r['b']-1e-8 and z['b']>r['a']+1e-8})) for r in spans]
        methods=['single_gate','duration','spatial','all_singletons','dev_stopping'];weights={m:{} for m in methods};rows=[]
        def infer(method,i):
            r=spans[i];a,b=r['a'],r['b'];act=active[i];t0=time.perf_counter_ns();c0=time.process_time_ns();voice=space=False
            if method in ('all_singletons','dev_stopping'):
                w=weights[method];threshold=float('inf') if method=='all_singletons' or decision=='always' else float(decision)
                if len(act)==1:
                    votes=w.setdefault(act[0],np.zeros(len(roster)));top=np.sort(votes)[-2:]
                    if top[-1]==0 or top[-1]-top[-2]<threshold:
                        voice=True;c=embed(load(rec['channels'][:1],a,b)[:,0],vs);sc=np.sort(c);votes[np.argmax(c)]+=(b-a)*(sc[-1]-sc[-2])
                pred=[roster[np.argmax(w[j])] if j in w and w[j].max()>0 else 'anonymous_'+j for j in act]
            elif method=='spatial' or method=='duration' and b-a<=cfg['duration_threshold']:
                space=True;wave=load(rec['channels'],a,b);wave=np.pad(wave,((0,max(0,1024-len(wave))),(0,0)))
                pred=[roster[np.argmin(distance(array(wave),dirs))]]
            else:
                voice=True;wav=load(rec['channels'][:1],a,b)[:,0];c=embed(wav,vs);label=np.argmax(c)
                if method=='single_gate' and np.diff(np.sort(c)[-2:])[0]<cfg['margin_threshold']:
                    space=True;y=load(rec['channels'][1:],a,b);wave=np.column_stack([wav,y]);wave=np.pad(wave,((0,max(0,1024-len(wave))),(0,0)))
                    s=distance(array(wave),dirs);label=np.argmax(softmax(c/cfg['voice_temp'])+softmax(-s/cfg['spatial_temp']))
                pred=[roster[label]]
            return dict(cpu_ms=(time.process_time_ns()-c0)/1e6,wall_ms=(time.perf_counter_ns()-t0)/1e6,voice=voice,space=space,prediction=' '.join(pred))
        for i in range(3):infer('single_gate',i%len(spans));infer('spatial',i%len(spans))
        for i in range(len(spans)):
            for m in sorted(methods,key=lambda m:rankkey(mid,i,m)):
                rows.append(dict(meeting_id=mid,segment=i,method=m,**infer(m,i)))
        tmp=out.with_suffix('.partial')
        with tmp.open('w') as f:
            wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
        tmp.replace(out);print(mid,len(rows),flush=True)
writej(dst/'protocol.json',dict(model='ECAPA and SRP, local CPU',reps=1,population=3324,includes='Mixture waveform access, model inference when requested, NumPy gates and anonymous identity accumulation. Input tracks precomputed offline. No setup/enrollment/detector or hardware power.',peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
