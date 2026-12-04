"""Paired S/V interventions; each meeting journal is atomic and resumable."""
import csv,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from common.data_adapters.audio_features import *
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
dest=Path(__file__).resolve().parents[1]/'results'/rid/'interventions';dest.mkdir(exist_ok=True)
def csvrows(path):
    with path.open() as f:return list(csv.DictReader(f))
views=csvrows(ROOT/'manifests/S/evaluation.csv')
refs=csvrows(ROOT/'manifests/S/enrollment.csv')  # Candidate IDs only on registration.
ann={ (r['meeting_id'],r['utterance_id']):r['speaker'] for r in csvrows(ROOT/'manifests/evaluation.csv')}
# Truth is used solely to build different-speaker mixtures. No target label reaches inference.
sp=json.loads((ROOT/'spatial-only/results/enrollment.json').read_text());ac=json.loads((ROOT/'acoustic-only/results/enrollment.json').read_text())
net=Voice();array=notsofar()
def pred(x,profile,centers):
    angle=array(x); vec=net(x[:,0]); ds={s:distance(angle,c) for s,c in profile.items()}; cs={s:float(vec@c) for s,c in centers.items()}
    return dict(Spatial=min(ds,key=ds.get),Acoustic=max(cs,key=cs.get),doa=angle,cosines=cs)
for mid in sorted(sp):
    output=dest/(mid+'.jsonl')
    if output.exists():continue
    candidates={s:unit(np.array(k['centroid'],np.float32)) for s,k in ac[mid].items()}
    centers={s:k['representative_deg'] for s,k in sp[mid].items()}
    refwaves={}
    for r in (r for r in refs if r['meeting_id']==mid):
        paths=[ROOT/'data'/p for p in json.loads(r['channels'])]
        refwaves.setdefault(r['speaker'],[]).append(load(paths,r['start_time'],r['end_time']))
    tmp=output.with_suffix('.partial')
    with tmp.open('w') as f:
        for r in (r for r in views if r['meeting_id']==mid):
            u=r['utterance_id'];paths=[ROOT/'data'/p for p in json.loads(r['channels'])];x=load(paths,r['start_time'],r['end_time'])
            rng=np.random.default_rng(int(hashlib.sha256((mid+u).encode()).hexdigest()[:16],16))
            def emit(kind,level,rep,x):
                started=time.perf_counter();rec=dict(meeting_id=mid,utterance_id=u,kind=kind,level=level,rep=rep)
                try:rec.update(pred(x,centers,candidates));rec['status']='ok'
                except (ValueError,RuntimeError) as e:rec.update(Spatial='',Acoustic='',status='inference_error',error=str(e))
                rec['seconds']=len(x)/16000;rec['elapsed']=time.perf_counter()-started;f.write(json.dumps(rec)+'\n')
            emit('clean',0,0,x)
            if len(x)>=64000:
                for sec in [.25,.5,.75,1,2,4]:
                    size=round(sec*16000)
                    for rep,offset in enumerate(sorted(set([0,(len(x)-size)//2,len(x)-size]))):emit('crop',sec,rep,x[offset:offset+size])
            noise=rng.normal(size=x.shape).astype('float32'); amplitude=np.sqrt(np.mean(x[:,0]**2)/np.mean(noise[:,0]**2))
            for db in [-5,0,5,10,20]:emit('gaussian_snr',db,0,x+noise*amplitude*10**(-db/20))
            others=sorted(set(refwaves)-{ann[(mid,u)]})
            other=rng.choice(others);inter=refwaves[other][rng.integers(len(refwaves[other]))]
            for fraction in [.125,.375,.625,.875]:
                size=max(1,round(len(x)*fraction));offset=(len(x)-size)//2
                y=np.tile(inter,(int(np.ceil(size/len(inter))),1))[:size]
                level=np.sqrt(np.mean(x[offset:offset+size,0]**2)/max(1e-12,np.mean(y[:,0]**2)))
                mixed=x.copy();mixed[offset:offset+size]+=level*y;emit('overlap_fraction',fraction,0,mixed)
    tmp.replace(output);print(mid,'complete',flush=True)
