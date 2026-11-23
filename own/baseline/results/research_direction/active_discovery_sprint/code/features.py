"""Audio-only block extraction. Persist compact vectors in scratch and no intermediate waveforms."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import kaldiio
import numpy as np
import soundfile as sf
import webrtcvad
from common import BASE, CONFIG, MODEL, OUT, SCRATCH, cohort, digest, read, save
from signals import FS, GEOM_FILE, scan

BIN=BASE/'.kaldi/bin'
CONF=BASE/'vendor/espnet_libricss/conf/mfcc_hires.conf'
PREV=BASE/'results/research_direction/feature_receipt.json'


def fingerprint():
    return {p.name:digest(p) for p in [MODEL/'final.raw',MODEL/'mean.vec',MODEL/'transform.mat',MODEL/'extract.config',
                                      CONF, GEOM_FILE, Path(__file__).parents[1]/'config.json', Path(__file__),Path(__file__).with_name('signals.py')]}


def kaldi(work,net):
    def rs(f):return 'ark:'+str(work/f)
    cmds=[['compute-mfcc-feats','--config='+str(CONF),rs('wave'),rs('mfcc')],
          ['apply-cmvn-sliding','--norm-vars=false','--center=true','--cmn-window=300',rs('mfcc'),rs('cmn')],
          ['nnet3-xvector-compute','--use-gpu=no','--min-chunk-size=20','--chunk-size=400',str(net),rs('cmn'),rs('emb')]]
    for exe,*args in cmds:
        with (work/'kaldi.log').open('a') as log:
            subprocess.run([BIN/exe,*args],check=True,stdout=log,stderr=log)
    with kaldiio.ReadHelper(rs('emb')) as reader:return dict(reader)


def extract(row,tmp,net,meta,reuse):
    sid=row['session'];target=SCRATCH/(sid+'.npz');receipt=OUT/'feature_receipts'/(sid+'.json')
    if target.exists() and receipt.exists() and read(receipt)['implementation']==meta and read(receipt)['cache_sha256']==digest(target):return
    started=perf_counter()
    hashes=[digest(p) for p in row['files']]
    old=reuse.get(sid);oldfeat=None
    if old and old['inputs']==hashes:
        for loc in [Path('/dev/shm/direction-features'),Path('/dev/shm/ms-direction-replay-cache')]:
            if (loc/(sid+'.npz')).is_file():
                with np.load(loc/(sid+'.npz')) as f: oldfeat=f['xvec']
                break
    pcm=np.stack([sf.read(row['files'][j],dtype='int16')[0] for j in CONFIG['primary_mics']],axis=1)
    n=len(pcm)//FS
    assert len(pcm)==row['frames']
    vv,vs=webrtcvad.Vad(2),webrtcvad.Vad(2)
    columns={};asks=[];has_secondary=[]
    with TemporaryDirectory(dir=tmp) as folder:
        work=Path(folder)
        with kaldiio.WriteHelper('ark:'+str(work/'wave')) as emit:
            for i in range(n):
                block=pcm[i*FS:(i+1)*FS];r,alt=scan(block,vv,vs)
                for key,val in r.items():columns.setdefault(key,[]).append(val)
                # Write primary for every block, even when reusing the stored x-vector: native Kaldi dither order then stays invariant.
                emit(f'p{i:04}',(FS,np.ascontiguousarray(block[:,0])))
                if r['vad'][0]>=CONFIG['vad_primary'] and r['vad'][1]>=CONFIG['vad_secondary'] and r['power']>=CONFIG['minimum_mask_energy']:
                    asks.append((i,alt));has_secondary.append(i)
        embeddings=kaldi(work,net)
        # A separate chronological stream keeps Kaldi's dither state independent of future primary blocks.
        if asks:
            secondary=work/'secondary'
            secondary.mkdir()
            with kaldiio.WriteHelper('ark:'+str(secondary/'wave')) as emit:
                for i,alt in asks:emit(f's{i:04}',(FS,alt))
            embeddings.update(kaldi(secondary,net))
    pri=np.stack([embeddings[f'p{i:04}'] for i in range(n)])
    if oldfeat is not None:
        assert np.array_equal(oldfeat,pri),(sid,float(abs(oldfeat-pri).max()))
    sec=np.zeros_like(pri)
    for i in has_secondary: sec[i]=embeddings[f's{i:04}']
    x=np.stack([pri,sec],axis=1)
    mean=kaldiio.load_mat(str(MODEL/'mean.vec'));transform=kaldiio.load_mat(str(MODEL/'transform.mat'))
    x=(x-mean)@transform.T
    x/=np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
    available=np.zeros(n,bool);available[has_secondary]=True
    arrays={key:np.asarray(val,dtype='float32' if key!='env' else 'float16') for key,val in columns.items()}
    tmpout=target.with_suffix('.part.npz')
    np.savez_compressed(tmpout,acoustic=x.astype('float32'),available=available,**arrays)
    tmpout.replace(target)
    save(receipt,dict(session=sid,implementation=meta,cache_sha256=digest(target),inputs=hashes,blocks=n,
                      secondary_embeddings=len(asks),previous_primary_verified=oldfeat is not None,elapsed=perf_counter()-started))
    print(sid,n,len(asks),round(perf_counter()-started,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test']);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1);p.add_argument('--limit',type=int);a=p.parse_args()
    SCRATCH.mkdir(parents=True,exist_ok=True);(OUT/'feature_receipts').mkdir(parents=True,exist_ok=True)
    assert os.environ.get('OPENBLAS_NUM_THREADS')=='1'
    meta=fingerprint();reuse={r['session']:r for r in read(PREV)['sources']}
    with TemporaryDirectory(dir=SCRATCH) as tmp:
        net=Path(tmp)/'extract.raw'
        subprocess.run([BIN/'nnet3-copy','--nnet-config='+str(MODEL/'extract.config'),MODEL/'final.raw',net],check=True,stderr=subprocess.DEVNULL)
        for row in cohort(a.split)[a.shard::a.shards][:a.limit]:extract(row,tmp,net,meta,reuse)
