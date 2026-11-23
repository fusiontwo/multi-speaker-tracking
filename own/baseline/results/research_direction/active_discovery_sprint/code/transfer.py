"""Frozen-policy LibriCSS transfer with a redacted input manifest and separate clean-playback scoring.

Physical angle is uncalibrated on these files. Seven microphone indices are consumed in the same
nominal order as the original experiment. The eight clean playback stems are evaluator-only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import kaldiio
import numpy as np
import pandas as pd
import soundfile as sf
import webrtcvad
from common import BASE,CONFIG,HERE,MANIFEST,MODEL,OUT,SCRATCH,digest,read,save
from features import BIN,kaldi
from inventory import observations,run
from reference import activity,normalized
from run_policies import CONTROLS
from scoring import rates,score_session
from signals import FS,scan,stft

ROOT=OUT/'libricss_transfer'
MAP=BASE/'results/manifests/libricss_clean_references.jsonl'
POL=['mono_immediate','immediate','immediate_at_acc','immediate_at_defer','acc_acoustic','acc_spatial','acc_combined','acc_at_defer','defer_combined','defer_acoustic']

def freeze():
    rows=[]
    for r in map(json.loads,MANIFEST.open()):
        if r['dataset']!='libricss':continue
        m=r['recordings'][0];paths=m['audio_paths'];assert len(paths)==1 and m['channels']==7
        rows.append(dict(session=r['session'],split=r['split'],parent=r['leakage_group'],path=paths[0],frames=m['frames'],
                         condition=Path(paths[0]).parents[2].name))
    assert len(rows)==60
    save(ROOT/'audio_only.json',rows)
    save(ROOT/'design.json',dict(audio=digest(ROOT/'audio_only.json'),rules=digest(OUT/'frozen_rules.json'),implementation=digest(Path(__file__)),
             baseline_design=digest(OUT/'design_lock.json'),policies=POL,
             scope='Supplement decided after NOTSOFAR aggregate results. All 60 recordings. No LibriCSS outcomes used in policy, recording selection or thresholds. Local channel-to-azimuth correspondence unverified. Independent physical source-image or sample alignment is unavailable.',
             witness='Paired known playback-stem/beam log envelopes. Max normalized 12-band correlation over predeclared lags -120..120 ms in 40 ms increments, >=.35 and gap >=.08; must also be annotated active >=.20. Stable sole primary as in NOTSOFAR. No fitted per-record shift.'))


def blind_one(row):
    sid=row['session'];rules=read(OUT/'frozen_rules.json')
    pcm,sr=sf.read(row['path'],dtype='int16');assert sr==FS and len(pcm)==row['frames']
    n=len(pcm)//FS
    vv=webrtcvad.Vad(2);vs=webrtcvad.Vad(2);records=[];flags=[]
    with TemporaryDirectory(dir=SCRATCH) as tmp:
        p=Path(tmp);secondary=p/'secondary';secondary.mkdir();net=p/'net'
        subprocess.run([BIN/'nnet3-copy','--nnet-config='+str(MODEL/'extract.config'),MODEL/'final.raw',net],check=True,stderr=subprocess.DEVNULL)
        with kaldiio.WriteHelper('ark:'+str(p/'wave')) as primary, kaldiio.WriteHelper('ark:'+str(secondary/'wave')) as alt:
            for i in range(n):
                block=pcm[i*FS:(i+1)*FS,CONFIG['primary_mics']]
                r,wave=scan(block,vv,vs);records.append(r)
                primary(f'p{i:04}',(FS,np.ascontiguousarray(block[:,0])))
                available=r['vad'][0]>=CONFIG['vad_primary'] and r['vad'][1]>=CONFIG['vad_secondary'] and r['power']>=CONFIG['minimum_mask_energy']
                flags.append(available)
                if available: alt(f's{i:04}',(FS,wave))
        emb=kaldi(p,net)
        if any(flags):emb.update(kaldi(secondary,net))
    oracle_env=np.stack([r['env'] for r in records])
    np.savez_compressed(SCRATCH/('libri_'+sid+'.npz'),env=oracle_env)
    x=np.array([[emb[f'p{i:04}'],emb.get(f's{i:04}',np.zeros_like(emb[f'p{i:04}']))] for i in range(n)])
    x=(x-kaldiio.load_mat(str(MODEL/'mean.vec')))@kaldiio.load_mat(str(MODEL/'transform.mat')).T
    x/=np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
    f={k:np.asarray([r[k] for r in records],dtype='float32') for k in ['vad','spatial','angle','detect']}
    f.update(acoustic=x,available=np.array(flags));obs=observations(f,rules['detector']);dfs=[]
    for name in POL:
        method,key=CONTROLS.get(name,(name,name))
        dfs.append(pd.DataFrame(run(obs,method,rules['thresholds'][key])).assign(policy=name))
    dest=ROOT/'blind'/(sid+'.csv.gz');dest.parent.mkdir(exist_ok=True)
    pd.concat(dfs).to_csv(dest,index=False,compression={'method':'gzip','mtime':0})
    return dict(session=sid,audio=digest(row['path']),blind=digest(dest),envelope=digest(SCRATCH/('libri_'+sid+'.npz')))

def blind(workers):
    r=read(ROOT/'design.json');assert digest(ROOT/'audio_only.json')==r['audio'] and digest(OUT/'frozen_rules.json')==r['rules'] and r['implementation']==digest(Path(__file__))
    with ProcessPoolExecutor(workers) as ex:out=list(ex.map(blind_one,read(ROOT/'audio_only.json')))
    save(ROOT/'blind_receipt.json',out)

def truth(row,mapping,env):
    names=list(dict.fromkeys(u['speaker'] for u in sorted(row['utterances'],key=lambda u:u['start'])))
    g,first,_,over,uem=activity(row,len(env));cv=g.mean(1)
    pcm,sr=sf.read(mapping['audio_path'],dtype='int16');assert sr==FS
    channels=[mapping['speaker_to_stem_channel'][k] for k in names]
    assert len(set(channels))==len(channels)
    # The final second missing in the playback reference remains unresolved if needed.
    n=len(env);stem=np.zeros((n,len(names),12,25),dtype='float32');valid=min(n,len(pcm)//FS)
    for i in range(valid):
        z=stft(pcm[i*FS:(i+1)*FS,channels])[8:104,:,:100]
        stem[i]=np.log1p(np.sqrt((abs(z.transpose(1,0,2))**2).reshape(len(names),12,8,25,4).mean((2,4))))
    vals=[]
    for h in range(-3,4):
        a=normalized(env[...,max(0,h):25+min(0,h)]);s=normalized(stem[...,max(0,-h):25+min(0,-h)])
        vals.append(np.einsum('nbft,nkft->nbk',a,s)/12)
    score=np.max(vals,axis=0);val=np.sort(score,axis=2);top=score.argmax(2);gap=val[:,:,-1]-val[:,:,-2]
    ct=(val[:,:,-1]>=.35)&(gap>=.08);ct[valid:]=False
    y=np.full((n,2),-2);kind=np.full((n,2),'uncertain',dtype='<U10')
    supported=ct&(np.take_along_axis(cv[:,None],top[:,:,None],axis=-1)[:,:,0]>=.2)
    y[supported]=top[supported];kind[supported]='stem'
    solo=(cv.max(1)>=.55)&((cv>.10).sum(1)==1)
    y[solo,0]=cv[solo].argmax(1);kind[solo,0]='solo'
    silent=g.any(2).sum(1)<10;y[silent]=-1;kind[silent]='silence'
    diagnostics=dict(singletons=int(sum(solo)),stem_check_accepted=int(sum(solo&ct[:,0])),
      stem_check_correct=int(sum(solo&ct[:,0]&(top[:,0]==cv.argmax(1)))),stem_samples=len(pcm),
      stem_sha256=digest(mapping['audio_path']),source_channel_mapping_sha256=mapping['mapping_sha256'])
    return dict(owner=y,kind=kind,coverage=cv,first=first,uem=uem,initial_overlap=over),g,diagnostics

RAW={};MAPPING={};SEALED={}
def score_one(row):
    sid=row['session'];path=ROOT/'blind'/(sid+'.csv.gz');env=SCRATCH/('libri_'+sid+'.npz')
    assert digest(path)==SEALED[sid]['blind'] and digest(env)==SEALED[sid]['envelope']
    with np.load(env) as cache:ref,grid,diag=truth(RAW[sid],MAPPING[sid],cache['env'])
    raw=pd.read_csv(path);out=[]
    mono=score_session(raw[raw.policy=='mono_immediate'].to_dict('records'),ref)
    key={k:row[k] for k in ['split','session','parent','condition']}
    for method,d in raw.groupby('policy'):
        s=score_session(d.to_dict('records'),ref,mono)
        out.append(dict(**key,policy=method,**s['metrics']))
    sample=raw[(raw.policy=='immediate')&(raw.branch==1)]
    idx=sample.block.to_numpy(int);truth_overlap=(grid.sum(2)>=2).mean(1)>=.2
    y=ref['owner'][idx];both=(y>=0).all(1)
    return out,dict(**key,**diag,proposals=len(idx),overlap_seconds=int(truth_overlap.sum()),overlap_hits=int(truth_overlap[idx].sum()),
                    both_supported=int(both.sum()),distinct_sources=int((both&(y[:,0]!=y[:,1])).sum()))

def evaluate(workers):
    global RAW,MAPPING,SEALED
    RAW={q['session']:q for q in map(json.loads,MANIFEST.open()) if q['dataset']=='libricss'}
    MAPPING={r['session']:r for r in map(json.loads,MAP.open())}
    SEALED={r['session']:r for r in read(ROOT/'blind_receipt.json')}
    with ProcessPoolExecutor(workers) as ex:res=list(ex.map(score_one,read(ROOT/'audio_only.json')))
    tab=pd.DataFrame([z for out,_ in res for z in out]).fillna(0)
    tab.to_csv(ROOT/'by_meeting.csv',index=False)
    pd.DataFrame([q for _,q in res]).to_csv(ROOT/'source_witness.csv',index=False)
    results=[]
    for (split,p),q in tab.groupby(['split','policy']):
        z=q.sum(numeric_only=True)
        results.append(dict(split=split,policy=p,recordings=len(q),parents=q.parent.nunique(),**rates(z),**z.to_dict()))
    pd.DataFrame(results).to_csv(ROOT/'summary.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','blind','score']);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.stage=='freeze':freeze()
    elif a.stage=='blind':blind(a.workers)
    else:evaluate(a.workers)
