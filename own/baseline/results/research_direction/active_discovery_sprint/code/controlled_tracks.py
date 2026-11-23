"""Source-known open-set timeline stress test from non-repeated blocks of the existing meeting.

No reference signals, schedule, names or speaker count are passed to the inventory.
The array measurement and background of each real singleton are retained.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import kaldiio
import numpy as np
import pandas as pd
import soundfile as sf
import webrtcvad
from common import BASE, CONFIG, MANIFEST, MODEL, OUT, SCRATCH, cohort, read
from features import BIN, kaldi
from inventory import observations,run
from ownership import outputs
from scoring import score_session
from signals import BAND, FS, scan, stft
import subprocess

# A has introduced itself, B arrives only in overlap, B later speaks alone, both reappear after a quiet interval.
SCHEDULE=[(0,)]*4+[(0,1)]*5+[(1,)]*4+[(0,)]*4+[()]*31+[(1,)]*4+[(0,1)]*4+[(0,)]*4


def controlled_one(row):
    sid=row['session'];rules=read(OUT/'frozen_rules.json')
    ref=np.load(SCRATCH/(sid+'.ref.npz'));cover=ref['coverage']
    clean=(cover.max(1)>=.80)&((cover>.02).sum(1)==1)
    bins={k:list(np.flatnonzero(clean&(cover.argmax(1)==k))) for k in range(cover.shape[1])}
    # Select a source pair from available isolated recordings, irrespective of model output.
    need=[sum(i in a for a in SCHEDULE) for i in [0,1]]
    pairs=[(a,b) for a in bins for b in bins if a!=b and len(bins[a])>=need[0] and len(bins[b])>=need[1]]
    if not pairs:return [],[],dict(session=sid,eligible=False,reason='insufficient distinct singleton blocks')
    rng=np.random.default_rng(CONFIG['seed']+int(sid.split('_')[-1]));pair=pairs[int(rng.integers(len(pairs)))]
    used=[sorted(rng.choice(bins[k],n,replace=False).tolist()) for k,n in zip(pair,need)]
    audio=np.stack([sf.read(row['files'][j],dtype='int16')[0] for j in range(7)],axis=1)
    cuts=[[audio[i*FS:(i+1)*FS].astype('float32') for i in blocks] for blocks in used]
    rms=[np.sqrt(np.mean([np.mean(s[:,0]**2) for s in signals])) for signals in cuts]
    per=[];births=[]
    with TemporaryDirectory(dir=SCRATCH) as folder:
        root=Path(folder);net=root/'model'
        subprocess.run([BIN/'nnet3-copy','--nnet-config='+str(MODEL/'extract.config'),MODEL/'final.raw',net],check=True,stderr=subprocess.DEVNULL)
        mean=kaldiio.load_mat(str(MODEL/'mean.vec'));transform=kaldiio.load_mat(str(MODEL/'transform.mat'))
        for db,condition in itertools.product([-6,0,6],['stable','rotated_return']):
            volume=[1.,rms[0]/max(rms[1],1)*10**(db/20)]
            bound=sum(max(abs(c).max() for c in xs)*g for xs,g in zip(cuts,volume))
            volume=np.array(volume)*min(1.,30000/max(1.,bound))
            dest=root/(str(db)+condition);dest.mkdir()
            v1,v2=webrtcvad.Vad(2),webrtcvad.Vad(2);idx=[0,0]
            logs=[];owner=[];kind=[];cv=[];alt=[];image_frac=[]
            sec_dir=dest/'secondary';sec_dir.mkdir()
            with kaldiio.WriteHelper('ark:'+str(dest/'wave')) as write, kaldiio.WriteHelper('ark:'+str(sec_dir/'wave')) as write_secondary:
                for t,active in enumerate(SCHEDULE):
                    waves=[np.zeros((FS,4),dtype='float32') for _ in [0,1]]
                    for k in active:
                        mic_ids=CONFIG['primary_mics']
                        if condition=='rotated_return' and k==1 and t>=48:
                            mic_ids=[0 if j==0 else 1+(j-1+2)%6 for j in mic_ids]
                        waves[k]=cuts[k][idx[k]][:,mic_ids]*volume[k];idx[k]+=1
                    mix=np.rint(waves[0]+waves[1]).astype('int16');feat,extra=scan(mix,v1,v2)
                    logs.append(feat);cv.append([int(k in active) for k in [0,1]])
                    write(f'p{t:03}',(FS,np.ascontiguousarray(mix[:,0])))
                    alt.append(feat['vad'][0]>=CONFIG['vad_primary'] and feat['vad'][1]>=CONFIG['vad_secondary']
                               and feat['power']>=CONFIG['minimum_mask_energy'])
                    if alt[-1]:write_secondary(f's{t:03}',(FS,extra))
                    if not active:
                        owner.append([-1,-1]);kind.append(['silence']*2);image_frac.append([0.,0.]);continue
                    _,project=outputs(stft(mix),feat['angle'])
                    y=np.stack([np.sum(abs(project(stft(w))[BAND])**2,axis=(0,2)) for w in waves])
                    frac=y/(y.sum(0)+1e-6)
                    owner.append(np.where(frac.max(0)>=.65,frac.argmax(0),-2).tolist())
                    kind.append(['image' if v>=0 else 'ambiguous' for v in owner[-1]])
                    image_frac.append(frac.max(0))
            embedding=kaldi(dest,net)
            if any(alt):embedding.update(kaldi(sec_dir,net))
            x=np.array([[embedding[f'p{i:03}'],embedding.get(f's{i:03}',np.zeros_like(embedding[f'p{i:03}']))] for i in range(len(SCHEDULE))])
            x=(x-mean)@transform.T;x/=np.maximum(np.linalg.norm(x,axis=2,keepdims=True),1e-9)
            feat={k:np.array([l[k] for l in logs]) for k in ['vad','angle','detect','spatial']}
            feat.update(acoustic=x,available=np.array(alt))
            obs=observations(feat,rules['detector'])
            oracle=dict(first=np.array([0.,4.]),initial_overlap=np.array([False,True]),owner=np.array(owner),coverage=np.array(cv),
                        kind=np.array(kind),uem=np.ones(len(owner),bool))
            base=score_session(run(obs,'mono_immediate',rules['thresholds']['mono_immediate']),oracle)
            for name,theta in rules['thresholds'].items():
                log=run(obs,name,theta);result=score_session(log,oracle,base,details=True)
                who=result['first'];B=who.get(1)
                correct_b_return=any((t,1) in result['credited'] for t in range(48,52))
                returns=[e for e in log if e['block'] in range(48,52) and e['branch']==0]
                rel=dict(session=sid,cohort=row['cohort'],policy=name,relative_db=db,condition=condition,
                    b_correct_during_first_overlap=bool(B is not None and B<=9),
                    b_correct_within30=bool(B is not None and B<=34),b_first_delay=None if B is None else B-4,
                    b_present_first_overlap=any(4<=o.block<9 and owner[o.block][o.branch]==1 for o in obs if name!='mono_immediate' or o.branch==0),
                    b_registered_before_return=bool(B is not None and B<=48),
                    b_reused_correct_on_return=any(48<=q['block']<52 and q['action']=='REUSE' and q['correct'] and q['witness']==1 and B is not None and B<=48 for q in result['logs']),
                    b_correct_on_return=correct_b_return,return_has_reuse=any(e['action']=='REUSE' for e in returns),
                    overlap_aux_queries=sum(o.branch==1 and len(SCHEDULE[o.block])==2 for o in obs),
                    overlap_aux_distinct=sum(o.branch==1 and len(SCHEDULE[o.block])==2 and min(owner[o.block])>=0
                                             and owner[o.block][0]!=owner[o.block][1] for o in obs))
                per.append(dict(**rel,**result['metrics']))
                for b,j,k,y,h,t in result['births']:
                    births.append(dict(session=sid,policy=name,relative_db=db,condition=condition,block=b,branch=j,track=k,source=y,status=h,source_fraction=image_frac[b][j]))
    return per,births,dict(session=sid,eligible=True,source_a=pair[0],source_b=pair[1],a_blocks=used[0],b_blocks=used[1])


if __name__=='__main__':
    from common import save
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:res=list(pool.map(controlled_one,cohort(a.split)))
    for i,key in [(0,'controlled_metrics'),(1,'controlled_births')]:
        d=pd.DataFrame([v for r in res for v in r[i]])
        d.to_csv(OUT/(a.split+'_'+key+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    save(OUT/(a.split+'_controlled_scenes.json'),[r[2] for r in res])
