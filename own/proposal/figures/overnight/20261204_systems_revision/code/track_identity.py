"""Keep anonymous native overlap tracks and bind them to registered voices using only observed singleton regions."""
from shared import *
import numpy as np,pandas as pd,time
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from common.evaluation.diarization import score
from statistics_revision import fold
cfg=readj(src(14)/'endpoint_config.json');master=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv')
class Record:
    def __init__(self,r):
        self.m=r['meeting_id'];self.a=r['start'];self.b=r['end'];self.seg=readj(src(12)/'diarizen_candidate_scores'/(self.m+'.json'))
        tracks=readj(src(12)/'diarizen_native'/(self.m+'.json'))
        self.track_ids=sorted({v['speaker'] for v in tracks});self.roster=sorted(self.seg[0]['cosine'])
        self.periods=[];self.v=[];self.margin=[];self.single_gate=[];self.overlap_truth=[]
        ref=master[(master.meeting_id==self.m)&(master.start_time<self.b)&(master.end_time>self.a)]
        self.ref=[(max(self.a,z.start_time),min(self.b,z.end_time),z.speaker_alias) for z in ref.itertuples() if min(self.b,z.end_time)>max(self.a,z.start_time)]
        for z in self.seg:
            active=tuple(self.track_ids.index(s) for s in sorted({v['speaker'] for v in tracks if v['a']<z['b']-1e-8 and v['b']>z['a']+1e-8}));assert active
            self.periods.append(active);cs=np.array([z['cosine'][s] for s in self.roster]);ang=np.array([z['angular_distance'][s] for s in self.roster])
            mg=np.diff(np.sort(cs)[-2:])[0];self.margin.append(mg);self.v.append(cs.argmax())
            self.single_gate.append(self.roster[(softmax(cs/cfg['voice_temp'])+softmax(-ang/cfg['spatial_temp'])).argmax() if mg<cfg['margin_threshold'] else cs.argmax()])
        self.refseconds=score(self.ref,[],self.a,self.b)[0]['reference']
        times=np.unique([self.a,self.b,*[t for l,h,_ in self.ref for t in (l,h)],*[t for z in self.seg for t in (z['a'],z['b'])]])
        self.pieces=[[] for _ in self.seg];self.missed=0.
        for a,b in zip(times,times[1:]):
            ids={s for l,h,s in self.ref if l<b and h>a}
            ix=next((i for i,z in enumerate(self.seg) if z['a']<b and z['b']>a),None)
            if ix is None:self.missed+=(b-a)*len(ids)
            else:self.pieces[ix].append((b-a,ids))
    def votes(self,i,cut,w):
        act=self.periods[i]
        if len(act)==1 and self.margin[i]>=cut:
            z=self.seg[i];w[act[0],self.v[i]]+=(z['b']-z['a'])*self.margin[i]
    def bind(self,w):
        # Exclude rows with no past positive evidence. Future anonymous tracks cannot break a tie.
        known=np.flatnonzero(w.max(axis=1)>0)
        if not len(known):return {}
        a,b=linear_sum_assignment(-w[known]);return {known[i]:self.roster[j] for i,j in zip(a,b) if w[known[i],j]>0}
    def labels(self,mode,cut):
        if mode=='single gate':return [[s] for s in self.single_gate]
        w=np.zeros((len(self.track_ids),len(self.roster)));pred=[]
        if mode=='whole meeting (future)':
            for i in range(len(self.seg)):self.votes(i,cut,w)
        mapping=self.bind(w)
        for i,act in enumerate(self.periods):
            if mode=='first singleton' and len(act)==1 and act[0] not in mapping and self.margin[i]>=cut:
                mapping[act[0]]=self.roster[self.v[i]]
            if mode=='independent vote':
                self.votes(i,cut,w)
                mapping={j:self.roster[np.argmax(v)] for j,v in enumerate(w) if np.max(v)>0}
            if mode=='endpoint':self.votes(i,cut,w);mapping=self.bind(w)
            pred.append([mapping.get(j,'anonymous_'+self.track_ids[j]) for j in act])
            if mode=='previous only':self.votes(i,cut,w);mapping=self.bind(w)
        return pred
    def fixed(self,pred):
        miss=self.missed;fa=conf=unknown=0.
        for spans,output in zip(self.pieces,pred):
            hyp=set(output)
            for dt,refs in spans:
                miss+=dt*max(0,len(refs)-len(hyp));fa+=dt*max(0,len(hyp)-len(refs));conf+=dt*(min(len(refs),len(hyp))-len(refs&hyp));unknown+=dt*sum(v.startswith('anonymous_') for v in hyp)
        return dict(fixed_error=miss+fa+conf,fixed_conf=conf,miss=miss,fa=fa,unknown_seconds=unknown)
def main():
    meta=readj(src(12)/'recordings.json');dev=[Record(r) for r in meta if r['meeting_id'] in cfg['development_meetings']]
    search=[]
    for cut in [0.,.03,.1,.2]:
        val=sum(z.fixed(z.labels('endpoint',cut))['fixed_error'] for z in dev);search.append((val,cut))
    cut=min(search)[1];writej(RES/'track_binding_design.json',dict(cut=cut,dev_thresholds=[dict(threshold=t,fixed_error_seconds=v) for v,t in search],registration='singleton native track votes weighted by ECAPA margin times duration; maximum-weight one-to-one assignment; unmatched track preserves anonymous ID'))
    out=[];raw=[]
    for r in meta:
        if r['meeting_id'] not in cfg['official_eval_meetings']:continue
        z=Record(r)
        for mode in ['single gate','first singleton','independent vote','previous only','endpoint','whole meeting (future)']:
            tm=time.process_time_ns();pred=z.labels(mode,cut);ms=(time.process_time_ns()-tm)/1e6
            tracks=[(s['a'],s['b'],identity) for s,ids in zip(z.seg,pred) for identity in ids]
            scored,_=score(z.ref,tracks,z.a,z.b);f=z.fixed(pred)
            np.testing.assert_allclose([f['miss'],f['fa']],[scored['miss'],scored['false_alarm']],atol=1e-7)
            out.append(dict(mode=mode,meeting_id=z.m,n=len(z.seg),den=z.refseconds,der=scored['der_seconds'],decision_cpu_ms=ms,**f))
            raw.extend(dict(meeting_id=z.m,segment=i,mode=mode,labels=' '.join(ids)) for i,ids in enumerate(pred))
    p=pd.DataFrame(out);p.to_csv(DATA/'track_binding_meetings.csv',index=False);pd.DataFrame(raw).to_csv(DATA/'track_binding_labels.csv.gz',index=False)
    rows=[]
    base=p[p['mode']=='single gate'].set_index('meeting_id')
    for mode,t in p.groupby('mode'):
        b=base.reindex(t.meeting_id);r=dict(mode=mode,meetings=len(t),n=t.n.sum(),decision_ms_per_segment=t.decision_cpu_ms.sum()/t.n.sum())
        for name,v in [('der',t.der),('fixed_error',t.fixed_error),('fixed_conf',t.fixed_conf),('miss',t.miss),('fa',t.fa),('unknown_pct_ref',t.unknown_seconds),('gain_fixed',b.fixed_error.to_numpy()-t.fixed_error),('gain_der',b.der.to_numpy()-t.der)]:
            r[name],r[name+'_lo'],r[name+'_hi']=fold(t,v,t.den)
        rows.append(r)
    pd.DataFrame(rows).to_csv(RES/'track_binding_rates.csv',index=False)
if __name__=='__main__':main()
