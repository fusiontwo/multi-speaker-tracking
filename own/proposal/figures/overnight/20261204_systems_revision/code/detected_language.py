"""Rescore completed detector/text streams directly from language journals. Incomplete streams keep their coverage."""
from shared import *
import sqlite3
from common.evaluation.diarization import score
from whisper_like import EnglishTextNormalizer
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
import numpy as np,pandas as pd
def edit(a,b):
    prev=np.arange(len(b)+1)
    for i,x in enumerate(a):
        new=[i+1]
        for j,y in enumerate(b):new.append(min(prev[j+1]+1,new[-1]+1,prev[j]+int(x!=y)))
        prev=new
    return prev[-1]
def cp(ref,hyp):
    a=list(ref.values());b=list(hyp.values());n=max(len(a),len(b));a=a+[[]]*(n-len(a));b=b+[[]]*(n-len(b))
    cost=np.array([[edit(x,y) for y in b] for x in a]);i,j=linear_sum_assignment(cost);return cost[i,j].sum(),sum(map(len,a))
def run():
    q=pd.DataFrame(readj(src(12)/'language_requests.json'));d=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv');meta={r['meeting_id']:r for r in readj(src(12)/'recordings.json')}
    rows=[];cover=[];norm=EnglishTextNormalizer()
    for model,label in [('30b','Qwen'),('4b-control','Qwen4Q')]:
        dbpath=ROOT/'runs'/RID/'checkpoints'/('batch_'+model+'.sqlite')
        wal=Path(str(dbpath)+'-wal')
        if wal.exists() and wal.stat().st_size:raise RuntimeError('Archived SQLite has an uncheckpointed writer')
        with sqlite3.connect('file:'+str(dbpath)+'?mode=ro&immutable=1',uri=True) as db:
            sql='select condition,meeting,utterance,record from jobs join prompts using(hash) where experiment=12'
            rr=[dict(condition=c,meeting_id=m,utterance_id=u,**json.loads(record)) for c,m,u,record in db.execute(sql)]
        p=pd.DataFrame(rr,columns=None if rr else KEY+['condition','prediction','status']);z=q.merge(p[KEY+['condition','prediction','status']],on=KEY+['condition'],how='left',validate='one_to_one')
        archived=pd.read_csv(src(12)/('language_complete_streams'+('' if model=='30b' else '_4b_control')+'.csv'))
        for (mid,c),g in z.groupby(['meeting_id','condition']):
            present=g.status.notna();cover.append(dict(model=label,meeting_id=mid,condition=c,n=len(g),available=present.sum(),complete=present.all()))
            if not present.all():continue
            method,trans=c.split('_',1);g=g.sort_values('utterance_id');a,b=meta[mid]['start'],meta[mid]['end']
            t=d[d.meeting_id.eq(mid)];ref=list(t[['start_time','end_time','speaker_alias']].itertuples(index=False,name=None));alias=dict(zip(t.speaker_id,t.speaker_alias))
            words=defaultdict(list);source=readj(next((ROOT/'data').glob('*/*/*/MTG/'+mid+'/gt_transcription.json')))
            for r in source:
                if r['speaker_id'] in alias:
                    for word,l,h in r.get('word_timing',[]):
                        if a<=(l+h)/2<b:words[alias[r['speaker_id']]].append((l,h,word))
            gold={k:norm(' '.join(w for _,__,w in sorted(ss))).split() for k,ss in words.items()}
            tracks=readj(src(12)/(method+'_predictions')/(mid+'.json'));np.testing.assert_allclose(g[['start_time','end_time']],[[x['a'],x['b']] for x in tracks])
            for mod,ids in [(label,g.prediction.where(g.status=='ok','').fillna('')),*[(x,[r[x] for r in tracks]) for x in ['Spatial','Acoustic']]]:
                result,_=score(ref,[(r.start_time,r.end_time,s) for r,s in zip(g.itertuples(),ids) if s],a,b);htexts=defaultdict(list)
                for r,s in zip(g.itertuples(),ids):
                    if s:htexts[s].append(r.text)
                edits,reference=cp(gold,{k:norm(' '.join(v)).split() for k,v in htexts.items()})
                row=dict(meeting_id=mid,segmentation=method,transcript=trans,model=mod,n=len(g),der=100*result['der_seconds']/result['reference'],cpwer=100*edits/reference,invalid_outputs=(g.status!='ok').sum() if mod==label else 0)
                base=archived.query('meeting_id==@mid and segmentation==@method and transcript==@trans and model==@mod')
                assert len(base)==1
                np.testing.assert_allclose([row['der'],row['cpwer']],base.iloc[0][['der','cpwer']].to_numpy(float),atol=1e-7);rows.append(row)
    pd.DataFrame(rows).to_csv(RES/'detected_language_verified.csv',index=False);pd.DataFrame(cover).to_csv(RES/'detected_language_coverage.csv',index=False)
if __name__=='__main__':run()
