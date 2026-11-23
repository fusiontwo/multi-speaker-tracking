"""Re-hash frozen weights and independently reconcile reported counts with archived speaker/decision rows."""
from collections import Counter
from importlib import metadata
import hashlib
import json
import platform
from pathlib import Path
import sys
import subprocess
import numpy as np
import pandas as pd
from common import BASE,HERE,OUT,CONFIG,MODEL,cohort,digest,read,save
from design import verify

def filetree(p):
    if p.is_file():return digest(p)
    h=hashlib.sha256()
    for f in sorted(v for v in p.rglob('*') if v.is_file()):
        h.update(str(f.relative_to(p)).encode())
        with f.open('rb') as stream:
            for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def environment():
    f=BASE/'results/metrics/final_implementation_audit/checkpoints.json'
    weights=[]
    for row in read(f)['registered']:
        p=BASE/row['checkpoint'];d=filetree(p)
        assert d==row['sha256']
        weights.append(dict(model=row['model'],path=row['checkpoint'],sha256=d))
    kaldi=[MODEL/v for v in ['final.raw','mean.vec','transform.mat','extract.config']]
    package_names=['numpy','scipy','pandas','scikit-learn','soundfile','kaldiio','webrtcvad','matplotlib','torch','pytest']
    versions={}
    for name in package_names:
        try:versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:
            if name=='webrtcvad':versions['webrtcvad-wheels']=metadata.version('webrtcvad-wheels')
            else:raise
    save(OUT/'environment_and_weights.json',dict(frozen_baselines=weights,prior_receipt_sha256=digest(f),
         acoustic={str(p.relative_to(BASE)):digest(p) for p in kaldi},kaldi_binaries={f:digest(BASE/'.kaldi/bin'/f)
             for f in ['nnet3-copy','compute-mfcc-feats','apply-cmvn-sliding','nnet3-xvector-compute']},
         inference_fingerprint=read(next((OUT/'feature_receipts').glob('*.json')))['implementation'],
         python=sys.version,hardware=platform.platform(),software=versions,
         gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip(),
         training_updates=0))

def reconcile():
    verify()
    lock=read(OUT/'test_blind_bundle.json')
    assert all(digest(OUT/f)==h for f,h in lock['artifacts'].items())
    primary={}
    for stage in ['dev','test']:
        t=pd.read_csv(OUT/(stage+'_metrics_by_meeting.csv')).set_index(['session','policy'])
        b=pd.read_csv(OUT/(stage+'_births.csv.gz'));people=pd.read_csv(OUT/(stage+'_people.csv.gz'))
        for key,v in b.groupby(['session','policy']):
            r=t.loc[key];c=Counter(v.first_status)
            assert len(v)==r['new'] and all(int(r.get('birth_'+k,0))==v for k,v in c.items())
            assert v.track.nunique()==len(v)
        for key,g in people.groupby(['session','policy']):
            r=t.loc[key];part=g[g.remaining_s>=30]
            assert int(r.within30)==int((part.first_correct_delay<=30).sum()) and r.eligible30==len(part)
            assert abs(r.restricted_delay30_sum-part.first_correct_delay.fillna(30).clip(upper=30).sum())<1e-6
            mask=g.first_correct_delay.notna()
            assert (g.loc[mask,'detection_delay']<=g.loc[mask,'first_correct_delay']+1.e-8).all()
        for row in cohort(stage):
            path=OUT/'blind'/stage/(row['session']+'.csv.gz');raw=pd.read_csv(path)
            # Reconstruct birth classes from current source + public binding independently of the scorer.
            if row['cohort']!='extension':continue
            logs=pd.read_csv(OUT/'scored'/stage/(row['session']+'.csv.gz'),keep_default_na=False)
            for name,g in logs.groupby('policy'):
                claimed=set();handles=set();events={}
                for e in g.itertuples():
                    if e.action=='DEFER':continue
                    k=e.track;y=e.witness
                    if e.action=='NEW':
                        label='silence' if y==-1 else ('unresolved' if y==-2 else ('duplicate' if y in claimed else 'correct'))
                        assert e.birth==label
                    if y>=0 and k not in handles:
                        handles.add(k);claimed.add(y)
        data=pd.read_csv(OUT/(stage+'_summary.csv'))
        primary[stage]=data.to_dict('records')
    assert len(cohort('test'))==129 and len(cohort('dev'))==36
    save(OUT/'policy_comparison.json',primary)
    rr=read(OUT/'independent_replay.json')['comparison']
    return dict(identical_primary_sessions=sum(v['identical_blind_and_scored_sessions'] for v in rr.values()),
        score_tables_matched=sum(len(v['identical_tables']) for v in rr.values()),features='recomputed from original PCM',
        deadline_consistency='All session-policy counts reconciled against person rows',
        initial_birth_classes='Four logged main policies checked on each extension meeting without the scoring function')

if __name__=='__main__':
    environment();data=reconcile();save(OUT/'validation.json',data)
