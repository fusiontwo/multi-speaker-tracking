"""Score exact same single-stream segments, including reference overlap, silence and a meeting-level DER oracle."""
from shared import *
import itertools
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from study import aligned,read_details
from common.data_adapters.audio_features import distance
cfg=readj(src(14)/'endpoint_config.json');angles=readj(ROOT/'spatial-only/results/enrollment.json')
master=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv')
class Meeting:
    def __init__(self,mid,roster,frame,credit,active,den,miss,fa,coactive=None):
        self.mid=mid;self.frame=frame;self.labels=roster;self.credit=credit;self.active=active
        self.coactive=coactive if coactive is not None else credit[:,:,None]*np.eye(len(roster))[None,:,:]
        self.den=den;self.miss=miss;self.fa=fa;self.ix=np.arange(len(frame))
    def score(self,labels):
        matrix=np.zeros((len(self.labels),len(self.labels)));np.add.at(matrix,labels,self.credit)
        i,j=linear_sum_assignment(-matrix);conf=self.active.sum()-matrix[i,j].sum()
        return dict(den=self.den,miss=self.miss,fa=self.fa,conf=conf,der=self.miss+self.fa+conf)
    def initialize_oracle(self):
        # Enumerate every possible meeting-wide speaker mapping. Given one mapping,
        # gains for disjoint detected intervals add, so top K positive gains are optimal.
        p=np.array(list(itertools.permutations(range(len(self.labels)))))
        v=self.frame.voice.to_numpy(int);f=self.frame.fusion.to_numpy(int)
        before=self.credit[self.ix[None,:],p[:,v]];gain=self.credit[self.ix[None,:],p[:,f]]-before
        self.oracle_gain=gain
        self.best_prefix=before.sum(1)[:,None]+np.column_stack([np.zeros(len(p)),np.cumsum(np.maximum(0,np.sort(gain,axis=1)[:,::-1]),axis=1)])
    def oracle(self,k):
        g=self.oracle_gain[self.best_prefix[:,k].argmax()];ordered=np.argsort(-g,kind='stable')[:k];use=np.zeros(len(g),bool);use[ordered[g[ordered]>1e-10]]=True
        return use
def features(mid,idx,cos,ang,dur):
    names=sorted(cos);c=np.array([cos[x] for x in names]);a=np.array([ang[x] for x in names]);vi=c.argmax();si=a.argmin()
    order=np.argsort(-c,kind='stable');enroll=[angles[mid][names[i]] for i in order[:2]]
    return dict(meeting_id=mid,segment=idx,duration=dur,voice=int(vi),spatial=int(si),fusion=int((softmax(c/cfg['voice_temp'])+softmax(-a/cfg['spatial_temp'])).argmax()),margin=c[order[0]]-c[order[1]],voice_top=c[vi],enroll_sep=float(distance(enroll[0]['representative_deg'],enroll[1]['representative_deg'])),enroll_consistency=min(e['resultant_length'] for e in enroll),direction_margin=np.diff(np.sort(a)[:2])[0],direction_nearest=a[si])
def make_meetings():
    clean=aligned();ca=read_details('Acoustic');cs=read_details('Spatial');controlled={}
    detected={}
    for mid,g in clean.groupby('meeting_id'):
        names=sorted(angles[mid]);rows=[]
        for r in g.itertuples():
            k=mid,r.utterance_id;rows.append(features(mid,r.utterance_id,ca.loc[k,'cosine_similarity'],cs.loc[k,'angular_distance'],r.duration))
        frame=pd.DataFrame(rows);mat=np.zeros((len(g),len(names)));lens=g.duration.to_numpy();mat[np.arange(len(g)),[names.index(s) for s in g.speaker]]=lens
        controlled[mid]=Meeting(mid,names,frame,mat,lens,lens.sum(),0.,0.)
    for rec in readj(src(12)/'recordings.json'):
        mid=rec['meeting_id'];names=sorted(angles[mid]);a,b=rec['start'],rec['end']
        rows=readj(src(12)/'diarizen_candidate_scores'/(mid+'.json'));assert all(v['cosine'] for v in rows)
        starts=np.array([v['a'] for v in rows]);ends=np.array([v['b'] for v in rows]);assert np.all(ends[:-1]<=starts[1:])
        rr=master[(master.meeting_id==mid)&(master.start_time<b)&(master.end_time>a)&(master.duration>0)]
        intervals=[(max(a,r.start_time),min(b,r.end_time),names.index(r.speaker_alias)) for r in rr.itertuples()]
        times=np.unique([a,b,*starts,*ends,*[t for lo,hi,_ in intervals for t in (lo,hi)]])
        assert times[0]>=a-1e-8 and times[-1]<=b+1e-8
        midp=(times[1:]+times[:-1])/2;spans=np.diff(times);ref=np.zeros((len(midp),len(names)),bool)
        for lo,hi,s in intervals:ref[:,s]|=(midp>=lo)&(midp<hi)
        idx=np.searchsorted(starts,midp,side='right')-1;on=(idx>=0)&(midp<ends[idx]);n=len(rows);credit=np.zeros((n,len(names)));act=np.zeros(n)
        np.add.at(credit,idx[on],(ref*spans[:,None])[on]);np.add.at(act,idx[on],(ref.any(1)*spans)[on])
        coactive=np.zeros((n,len(names),len(names)));np.add.at(coactive,idx[on],(ref[on,:,None]*ref[on,None,:])*spans[on,None,None])
        counts=ref.sum(1);den=counts@spans;miss=np.maximum(counts-on.astype(int),0)@spans;fa=np.maximum(on.astype(int)-counts,0)@spans
        frame=pd.DataFrame([features(mid,i,r['cosine'],r['angular_distance'],r['b']-r['a']) for i,r in enumerate(rows)])
        detected[mid]=Meeting(mid,names,frame,credit,act,den,miss,fa,coactive)
    return {'oracle_bounds':controlled,'detected':detected}
def data_for_fit(group):
    frames=[]
    for m in group.values():
        f=m.frame;v=m.credit[m.ix,f.voice];u=m.credit[m.ix,f.fusion];s=m.credit[m.ix,f.spatial]
        f['voice_bad']=m.active-v;f['space_bad']=m.active-s;f['gain']=u-v;f['active']=m.active;shared=m.coactive[m.ix,f.voice,f.fusion];f['repaired']=u-shared;f['damaged']=v-shared
        frames.append(f)
    return pd.concat(frames,ignore_index=True)
def predictor(f):
    return np.stack([f.margin,f.voice_top,np.log1p(f.duration),f.enroll_sep/180,f.enroll_consistency,f.margin*f.enroll_sep/180],axis=1)
def run():
    models=make_meetings();dev=set(cfg['development_meetings']);test=set(cfg['official_eval_meetings']);assert not dev&test
    rows=[];bucket=[];segments=[];design={};detail=[]
    for protocol,group in models.items():
        frame=data_for_fit(group);tr=frame[~frame.meeting_id.isin(dev|test)];dv=frame[frame.meeting_id.isin(dev)].copy()
        X=predictor(tr);mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1;X=(X-mu)/sd
        X=np.column_stack([np.ones(len(X)),X]);target=tr.gain/np.maximum(tr.duration,.001)
        coeff=np.linalg.solve(X.T@X+np.diag([0]+[10]*(X.shape[1]-1)),X.T@target)
        def pre(f):return np.column_stack([np.ones(len(f)),(predictor(f)-mu)/sd])@coeff
        def svm(t):return dv.gain.where((dv.margin<cfg['margin_threshold'])&(dv.direction_margin>=t),0).sum()
        post=max([0,5,10,20,30,45,60],key=lambda t:(svm(t),-t))
        budgets=[0,.05,.10,.25,.5,.75,1.]
        vcuts={str(q):float(dv.margin.quantile(q)) for q in budgets};vcuts['0']='none';vcuts['1.0']='all'
        pcuts={str(q):float(np.quantile(pre(dv),1-q)) for q in budgets}
        bins=np.unique(np.r_[0,dv.margin.quantile([.1,.25,.5,.75]).to_numpy(),np.inf])
        design[protocol]=dict(voice_cuts=vcuts,cheap_value_cuts=pcuts,post_cut_deg=post,dev_median_observed_angular_margin=float(dv.direction_margin.median()),dev_median_registered_sep=float(dv.enroll_sep.median()),feature_order=['margin','top cosine','log1p(duration)','enrollment top2 separation / 180','minimum enrollment resultant','margin x separation /180'],train_mu=mu.tolist(),train_sd=sd.tolist(),coef=coeff.tolist(),bin_edges=[float(x) if np.isfinite(x) else 'inf' for x in bins])
        for mid in sorted(test):
            m=group[mid];f=m.frame;v=f.voice.to_numpy();s=f.spatial.to_numpy();u=f.fusion.to_numpy();gain=f.gain.to_numpy();m.initialize_oracle()
            framekeys=np.digitize(f.margin,bins[1:-1],right=False)
            peak=f.direction_margin.to_numpy()
            if protocol=='detected':
                sample_ids=range(len(f))
            else:sample_ids=f.segment
            for j,z in enumerate(sample_ids):
                segments.append(dict(protocol=protocol,meeting_id=mid,segment=z,margin=f.margin.iloc[j],bin=int(framekeys[j]),observed_angular_margin=peak[j],registered_separation=f.enroll_sep.iloc[j],active=m.active[j],duration=f.duration.iloc[j],voice_wrong=f.voice_bad.iloc[j],spatial_wrong=f.space_bad.iloc[j],recover=f.repaired.iloc[j],harm=f.damaged.iloc[j],voice=m.labels[v[j]],spatial=m.labels[s[j]],fusion=m.labels[u[j]],post_ok=bool(peak[j]>=post)))
            # For controlled data, weight every utterance equally for the margin table.
            scale=1/f.duration.to_numpy() if protocol=='oracle_bounds' else np.ones(len(f))
            for b in range(len(bins)-1):
                mask=framekeys==b
                def tsum(vec):return (np.asarray(vec)*scale)[mask].sum()
                bucket.append(dict(protocol=protocol,meeting_id=mid,bin=b,lo=bins[b],hi=bins[b+1],n=mask.sum(),active=tsum(m.active),vbad=tsum(f.voice_bad),sbad=tsum(f.space_bad),rec=tsum(f.repaired),harm=tsum(f.damaged),calls=mask.sum(),published_calls=(mask&(f.margin<cfg['margin_threshold'])).sum(),all_calls=len(f)))
            def add(name,q,calls,pred,rep=0):
                shared=m.coactive[m.ix,v,pred];d=m.score(pred)
                rows.append(dict(protocol=protocol,meeting_id=mid,method=name,budget=str(q),rep=rep,n=len(f),calls=int(calls),voice_calls=int(len(f)-calls if name=='duration' else 0 if name=='spatial' else len(f)),recover=(m.credit[m.ix,pred]-shared).sum(),harm=(m.credit[m.ix,v]-shared).sum(),fixed_wrong=(m.active-m.credit[m.ix,pred]).sum(),active=m.active.sum(),**d))
            add('voice','baseline',0,v);add('spatial','baseline',len(v),s);add('uniform','baseline',len(v),u)
            k=f.duration<=cfg['duration_threshold'];add('duration','baseline',k.sum(),np.where(k,s,v))
            rng=np.random.default_rng(int(rankkey(mid)[:8],16));random_orders=np.argsort(rng.uniform(size=(100,len(v))),axis=1)
            for q in budgets+['published']:
                if q=='published':
                    gate=f.margin.to_numpy()<cfg['margin_threshold'];pre_gate=pre(f)>=np.quantile(pre(dv),1-(dv.margin<cfg['margin_threshold']).mean())
                elif q==0 or q==1:gate=pre_gate=np.full(len(f),q==1)
                else:gate=f.margin.to_numpy()<vcuts[str(q)];pre_gate=pre(f)>=pcuts[str(q)]
                k=int(gate.sum());add('uncertainty',q,k,np.where(gate,u,v))
                add('post_veto',q,k,np.where(gate&(peak>=post),u,v))
                add('pre_value_post_veto',q,pre_gate.sum(),np.where(pre_gate&(peak>=post),u,v))
                add('oracle',q,k,np.where(m.oracle(k),u,v))
                for rep,order in enumerate(random_orders):
                    p=v.copy();where=order[:k];p[where]=u[where];add('random',q,k,p,rep)
                if q=='published':
                    pk=int(pre_gate.sum())
                    add('oracle_pre_value',q,pk,np.where(m.oracle(pk),u,v))
                    for rep,order in enumerate(random_orders):
                        chosen=v.copy()
                        chosen[order[:pk]]=u[order[:pk]]
                        add('random_pre_value',q,pk,chosen,rep)
                    for j in range(len(f)):detail.append(dict(protocol=protocol,meeting_id=mid,segment=f.segment.iloc[j],called=bool(gate[j]),post_called=bool(pre_gate[j]),voice=f.voice.iloc[j],spatial=f.spatial.iloc[j],fusion=f.fusion.iloc[j]))
    pd.DataFrame(rows).to_csv(DATA/'policy_meetings.csv.gz',index=False);pd.DataFrame(bucket).to_csv(DATA/'margin_meetings.csv',index=False)
    pd.DataFrame(segments).to_csv(DATA/'segment_values.csv',index=False);pd.DataFrame(detail).to_csv(DATA/'gate_decisions.csv',index=False);writej(RES/'policy_design.json',design)
if __name__=='__main__':run()
