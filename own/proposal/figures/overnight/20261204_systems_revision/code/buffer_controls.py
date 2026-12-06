"""Cross pilot request set, core geometry, enrollment fallback and available history on identical registered targets."""
from shared import *
from channels import A,frames,perpair,inds,profiles,identify,paths,show,ev,load
import pandas as pd,numpy as np
from statistics_revision import fold
from math import ceil
old=pd.concat(pd.read_csv(p) for p in sorted((src(14)/'retained_core_traces').glob('*.csv')))
pilot=pd.concat(pd.read_csv(p) for p in sorted((src(14)/'causal_channel_traces').glob('*.csv')))
newdesign=readj(RES/'channel_design.json')
best=tuple(map(int,newdesign['fixed']['4']));full=tuple(range(7))
new=pd.read_csv(DATA/'channel_trials.csv',dtype={'core':str,'expanded':str})
new=new[(new.core==show(best))&(new.expanded=='0123456')&(new.delay==.25)&(new.history==0)].set_index(KEY)
old=old.set_index(KEY);pilot=pilot.set_index(KEY);rows=[]
for mid,g in ev[ev.split=='eval_set'].groupby('meeting_id'):
    masks=pd.read_csv(src(13)/'notsofar_masks'/(mid+'.csv'))
    legacy=tuple(map(int,masks.query("strategy=='distributed' and k==4").iloc[0]['mask'].split()))
    used=list(set([legacy,best,full]));prof=profiles(mid,used)
    for r in g.itertuples():
        k=mid,r.utterance_id;trace=pilot.loc[k];before=old.loc[k]
        x=load(paths(r),r.start_time,r.end_time);ff=frames(x);tot=len(ff);spec=perpair(ff.mean(0))
        first=ceil(round(trace.switch_offset_s*16000)/256);count=max(0,tot-first) if len(x)-first*256>=512 else 0
        for geometry,m in [('legacy-distributed',legacy),('dev-optimized',best)]:
            core=spec[inds[m]].sum(0);baseline=identify(core,prof[m])[0];added=np.setdiff1d(inds[full],inds[m])
            suffix=core+(perpair(ff[first:].mean(0))[added].sum(0)*count/tot if count else 0)
            fullpred=identify(spec.sum(0),prof[full])[0]
            for gate,trig in [('legacy',bool(before.trigger)),('new',bool(new.loc[k].request))]:
                for fallback in ['legacy full-array enrollment','use core enrollment if no new frame']:
                    pred=identify(suffix,prof[full] if count or fallback.startswith('legacy') else prof[m])[0] if trig else baseline
                    buffered=fullpred if trig else baseline
                    if geometry=='legacy-distributed' and gate=='legacy' and fallback.startswith('legacy'):
                        assert buffered==(before.matched_buffer if trig else trace.fixed4)
                        assert pred==(before.retained4 if trig else trace.fixed4)
                    rows.append(dict(meeting_id=mid,utterance_id=r.utterance_id,speaker=r.speaker,geometry=geometry,gate=gate,fallback=fallback,requested=trig,no_extra_frame=not count,suffix=pred,buffered=buffered))
d=pd.DataFrame(rows);d.to_csv(DATA/'crossed_buffer_controls.csv',index=False);rows=[]
for (geom,gate,fb),g in d.groupby(['geometry','gate','fallback']):
    for cond,z in [('all',g),('requested, no new frame',g[g.requested&g.no_extra_frame]),('requested, new frames',g[g.requested&~g.no_extra_frame])]:
        a=z.suffix!=z.speaker;b=z.buffered!=z.speaker;p,l,h=fold(z,a.astype(int)-b.astype(int),1)
        rows.append(dict(geometry=geom,gate=gate,fallback=fb,condition=cond,n=len(z),meetings=z.meeting_id.nunique(),requests=z.requested.sum(),suffix_errors=a.sum(),buffered_errors=b.sum(),recovered=(a&~b).sum(),harmed=(~a&b).sum(),gain=p,low=l,high=h))
pd.DataFrame(rows).to_csv(RES/'crossed_buffer_controls.csv',index=False)
