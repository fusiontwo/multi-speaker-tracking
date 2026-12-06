"""Re-infer channel policies on actual detected overlapping speech, human-marked AMI posture and held-out identities."""
from shared import *
from channels import profiles,eng,A,show,load,identify,Array,distance,circular
from policies import make_meetings
from common.evaluation.diarization import score
from study import aligned,read_details
import numpy as np,pandas as pd
from collections import defaultdict
from itertools import combinations
from math import ceil
design=readj(RES/'channel_design.json');best={int(k):tuple(map(int,s)) for k,s in design['fixed'].items()};core=best[4];full=best[7];th=design['thresholds'][show(core)]
def predict(x,engines,prof,core,full,fixed,th):
    def spec(m,w):return engines[m].spectrum(engines[m].phat(w))
    fixed_preds={k:identify(spec(m,x[:,m]),prof[m])[0] for k,m in fixed.items()}
    h=engines[core];f=engines[full];c=x[:,core];ns=len(x);prefix=x[:2000,core]
    _,mar=identify(spec(core,prefix),prof[core]);trigger=mar<=th and ns>=4000
    out={'fixed'+str(k):v for k,v in fixed_preds.items()};out['buffer']=fixed_preds[len(full)] if trigger else fixed_preds[len(core)];out['suffix']=fixed_preds[len(core)]
    first=ceil(4000/256)*256
    if trigger and ns-first>=512:
        p=f.phat(x[first:,full]);p*=max(1,1+(ns-first-512)//256)/max(1,1+(ns-512)//256)
        lookup=list(zip(f.i,f.j));subset=[lookup.index((full.index(core[i]),full.index(core[j]))) for i,j in zip(h.i,h.j)]
        p[subset]=h.phat(c);out['suffix']=identify(f.spectrum(p),prof[full])[0]
    return out,trigger
def real():
    groups=make_meetings()['detected'];recmap={r['meeting_id']:r for r in readj(src(12)/'recordings.json')}
    master=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv');stats=[];obs=[];floors=[]
    for mid in readj(src(14)/'endpoint_config.json')['official_eval_meetings']:
        m=groups[mid];rec=recmap[mid];prof=profiles(mid,list(best.values()))
        seg=readj(src(12)/'diarizen_candidate_scores'/(mid+'.json'));raw=master[master.meeting_id==mid]
        hypotheses=defaultdict(list)
        for j,r in enumerate(seg):
            x=load(rec['channels'],r['a'],r['b']);out,trigger=predict(x,eng,prof,core,full,best,th)
            refs=raw[(raw.start_time<r['b'])&(raw.end_time>r['a'])];bounds=sorted({r['a'],r['b'],*[min(r['b'],max(r['a'],t)) for t in list(refs.start_time)+list(refs.end_time)]})
            spans=defaultdict(lambda:np.zeros(len(m.labels)));joint=defaultdict(lambda:np.zeros((len(m.labels),len(m.labels))));active=defaultdict(float)
            for a,b in zip(bounds,bounds[1:]):
                ids=set(refs.loc[(refs.start_time<b)&(refs.end_time>a),'speaker_alias']);key='overlap' if len(ids)>=2 else 'single' if ids else 'silence'
                active[key]+=b-a
                for s in ids:
                    spans[key][m.labels.index(s)]+=b-a
                    for q in ids:joint[key][m.labels.index(s),m.labels.index(q)]+=b-a
            for p,s in out.items():
                hypotheses[p].append(m.labels.index(s))
                for key in ['single','overlap']:
                    tv=spans[key][m.labels.index(s)];baseline=spans[key][m.labels.index(out['fixed6'])]
                    obs.append(dict(meeting_id=mid,segment=j,policy=p,condition=key,seconds=active[key],wrong_seconds=active[key]-tv,pred=s,called=trigger,recovered=tv-joint[key][m.labels.index(s),m.labels.index(out['fixed6'])],harmed=baseline-joint[key][m.labels.index(s),m.labels.index(out['fixed6'])]))
        for p,q in hypotheses.items():stats.append(dict(meeting_id=mid,policy=p,n=len(q),**m.score(np.array(q))))
        a,b=rec['start'],rec['end']
        ref=[(max(a,r.start_time),min(b,r.end_time),r.speaker_alias) for r in raw.itertuples() if min(b,r.end_time)>max(a,r.start_time)]
        native=[(z['a'],z['b'],z['speaker']) for z in readj(src(12)/'diarizen_native'/(mid+'.json'))]
        native_score,_=score(ref,native,a,b)
        times=np.unique([a,b,*[t for lo,hi,_ in ref for t in (lo,hi)]])
        excess=sum((hi-lo)*max(0,len({s for l,h,s in ref if l<hi and h>lo})-1) for lo,hi in zip(times,times[1:]))
        segment_oracle=m.score(m.credit.argmax(1));assert abs(segment_oracle['conf']-(m.active.sum()-m.credit.max(1).sum()))<1e-6
        floors.append(dict(meeting_id=mid,n=len(seg),den=m.den,overlap_cardinality_miss=excess,detector_uncovered_speech=m.miss-excess,fixed_fa=m.fa,
                           oracle_interval_conf=segment_oracle['conf'],one_label_per_segment_floor=segment_oracle['der'],one_label_at_any_time_floor=m.miss+m.fa,native_der=native_score['der_seconds'],native_miss=native_score['miss']))
    pd.DataFrame(floors).to_csv(DATA/'capacity_floor.csv',index=False)
    pd.DataFrame(obs).to_csv(DATA/'channel_detected_intervals.csv.gz',index=False);pd.DataFrame(stats).to_csv(DATA/'channel_detected_meetings.csv',index=False)
def ami():
    recordings=readj(src(8)/'recordings.json');en=pd.read_csv(src(8)/'enrollment_audio.csv');ev=pd.read_csv(src(8)/'scored_cross.csv');post=pd.read_csv(src(5)/'ami_posture_matched_targets.csv')
    xy=.10*np.column_stack([np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)])
    # Array-relative geometry frozen without AMI labels, symmetric even ring for 2 and 4.
    masks={2:(0,4),4:(0,2,4,6),6:(0,1,2,4,5,6),8:tuple(range(8))};engine={m:Array(xy[list(m)]) for m in masks.values()}
    rows=[]
    for mid,rec in recordings.items():
        if not rec['array']:continue
        profiles_={}
        for m in engine:
            by=defaultdict(list)
            for r in en[en.meeting_id.eq(mid)].itertuples():by[r.speaker].append(engine[m](load([rec['paths'][j] for j in m],r.start_time,r.end_time)))
            profiles_[m]={s:circular(v) for s,v in by.items()}
        for r in ev[ev.meeting_id.eq(mid)].itertuples():
            x=load(rec['paths'],r.start_time,r.end_time);out,tr=predict(x,engine,profiles_,masks[4],masks[8],masks,th)
            assert out['fixed8']==r.Spatial
            rows.append(dict(meeting_id=mid,utterance_id=r.utterance_id,speaker=r.speaker,Acoustic=r.Acoustic,trigger=tr,**out))
    pd.DataFrame(rows).merge(post[KEY+['annotation']],on=KEY,how='left',validate='one_to_one').to_csv(DATA/'ami_channel_transfer.csv',index=False)
def open_roster():
    d=aligned();en=pd.read_csv(ROOT/'manifests/S/enrollment.csv');vs=read_details('Acoustic');ss=read_details('Spatial');rows=[]
    for mid,g in d.groupby('meeting_id'):
        newest=en[en.meeting_id.eq(mid)].groupby('speaker').end_time.max().sort_values().index[-1]
        for r in g.itertuples():
            k=(mid,r.utterance_id);cs=dict(vs.loc[k,'cosine_similarity']);ds=dict(ss.loc[k,'angular_distance']);del cs[newest],ds[newest]
            rows.append(dict(meeting_id=mid,utterance_id=r.utterance_id,split=r.split,held_out=newest,novel=r.speaker==newest,speaker=r.speaker,voice_score=max(cs.values()),spatial_score=-min(ds.values()),voice_guess=max(cs,key=cs.get),spatial_guess=min(ds,key=ds.get)))
    g=pd.DataFrame(rows)
    for mod in ['voice','spatial']:
        t=float(g[(g.split=='dev_set')&~g.novel][mod+'_score'].quantile(.05))
        g[mod+'_threshold']=t;g[mod+'_unknown']=g[mod+'_score']<t
    g.to_csv(DATA/'open_roster.csv',index=False)
if __name__=='__main__':open_roster();ami();real()
