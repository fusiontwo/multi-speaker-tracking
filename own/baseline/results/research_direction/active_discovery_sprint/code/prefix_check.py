"""Rerun a cropped real PCM prefix from scratch and compare features and public decisions to the full-file replay."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import soundfile as sf
import subprocess
from common import CONFIG,OUT,SCRATCH,cohort,digest,read,save
from features import BIN,MODEL,extract,fingerprint
from inventory import POLICIES,observations,run

def check():
    from unittest.mock import patch
    rows=[cohort('dev')[0],next(r for r in cohort('test') if r['cohort']=='extension')]
    records=[];rules=read(OUT/'frozen_rules.json')
    for row in rows:
        sid=row['session']
        with np.load(SCRATCH/(sid+'.npz')) as z:full=dict(z)
        indices=np.flatnonzero(full['available'])
        n=min(len(full['vad'])-1,max(30,int(indices[min(5,len(indices)-1)])+1)) if len(indices) else 30
        with TemporaryDirectory(dir=SCRATCH) as temp:
            root=Path(temp);net=root/'net'
            subprocess.run([BIN/'nnet3-copy','--nnet-config='+str(MODEL/'extract.config'),MODEL/'final.raw',net],check=True,stderr=subprocess.DEVNULL)
            paths=[]
            for j,src in enumerate(row['files']):
                x,sr=sf.read(src,frames=n*CONFIG['block_samples'],dtype='int16')
                name=root/(str(j)+'.wav');sf.write(name,x,sr,subtype='PCM_16');paths.append(str(name))
            cut=dict(row,session=sid+'_prefix',files=paths,frames=n*CONFIG['block_samples'])
            with patch('features.SCRATCH',root),patch('features.OUT',root):extract(cut,temp,net,fingerprint(),{})
            with np.load(root/(cut['session']+'.npz')) as z:short=dict(z)
            diff={k:float(np.max(abs(full[k][:n].astype(float)-v.astype(float)))) for k,v in short.items()}
            # Single-thread BLAS may select a different final accumulation kernel for different matrix lengths.
            assert max(diff.values())<1e-5,diff
            a=observations(short,rules['detector']);b=observations(full,rules['detector'])
            for p in POLICIES:
                known=run(a,p,rules['thresholds'][p]);long=[e for e in run(b,p,rules['thresholds'][p]) if e['block']<n]
                assert [(v['action'],v['track'],v['block']) for v in known]==[(v['action'],v['track'],v['block']) for v in long]
            records.append(dict(session=sid,blocks=n,secondary_requested=int(short['available'].sum()),per_feature_max_error=diff,policies=len(POLICIES)))
    save(OUT/'prefix_replay.json',records)

if __name__=='__main__':check()
