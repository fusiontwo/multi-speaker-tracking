"""Independent scorer cross-check and production of a one-output oracle on alternative observed boundaries."""
from shared import *
import re,subprocess
import numpy as np,pandas as pd
from collections import defaultdict
from statistics_revision import fold
cfg=readj(src(14)/'endpoint_config.json')
recs={r['meeting_id']:r for r in readj(src(12)/'recordings.json') if r['meeting_id'] in cfg['official_eval_meetings']}
truth=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv')
def clip(mid,spans):
    rec=recs[mid];return [(max(a,rec['start']),min(b,rec['end']),s) for a,b,s in spans if s and min(b,rec['end'])>max(a,rec['start'])]
def rttm(mid,spans):
    groups=defaultdict(list)
    for a,b,s in clip(mid,spans):groups[s].append((a,b))
    out=[]
    for s,sp in groups.items():
        merged=[]
        for a,b in sorted(sp):
            if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
            else:merged.append([a,b])
        out.extend(f'SPEAKER {mid} 1 {a:.7f} {b-a:.7f} <NA> <NA> {s} <NA> <NA>\n' for a,b in merged)
    return ''.join(out)
def run():
    dst=RES/'external_scoring';dst.mkdir(exist_ok=True);raw=pd.read_csv(DATA/'track_binding_labels.csv.gz');out=[]
    stems='den miss fa confusion'.split();terms=['SCORED SPEAKER TIME','MISSED SPEAKER TIME','FALARM SPEAKER TIME','SPEAKER ERROR TIME']
    md=Path.home()/'speech-official-XyMSS1/src/diarizen/dscore/scorelib/md-eval-22.pl'
    tt=pd.read_csv(DATA/'track_binding_meetings.csv')
    oracles=[];hyp=defaultdict(list);refs=[];uem=[]
    for mid,rec in recs.items():
        a,b=rec['start'],rec['end'];roster=sorted(readj(src(12)/'diarizen_candidate_scores'/(mid+'.json'))[0]['cosine'])
        t=truth[truth.meeting_id==mid];ref=clip(mid,zip(t.start_time,t.end_time,t.speaker_alias));refs.append(rttm(mid,ref));uem.append(f'{mid} 1 {a:.7f} {b:.7f}\n')
        atoms=readj(src(12)/'diarizen'/(mid+'.json'))
        for mode,g in raw[raw.meeting_id==mid].groupby('mode'):
            assert len(g)==len(atoms);hyp[mode].append(rttm(mid,[(atoms[r.segment]['a'],atoms[r.segment]['b'],s) for r in g.itertuples() for s in r.labels.split()]))
        for kind in ['diarizen','webrtc','asr','oracle_activity']:
            intervals=readj(src(12)/kind/(mid+'.json'));starts=np.array([v['a'] for v in intervals]);ends=np.array([v['b'] for v in intervals])
            # Some ASR timestamps can touch after clipping. A genuine overlap would invalidate this oracle.
            assert np.all(starts[1:]>=ends[:-1]-1e-7),(mid,kind)
            edges=np.unique([a,b,*np.clip(starts,a,b),*np.clip(ends,a,b),*[q for l,h,_ in ref for q in (l,h)]])
            tm=(edges[:-1]+edges[1:])/2;dt=np.diff(edges);act=np.zeros((len(tm),len(roster)),bool)
            for l,h,s in ref:act[:,roster.index(s)]|=(tm>=l)&(tm<h)
            ix=np.searchsorted(starts,tm,side='right')-1
            on=(ix>=0)&(tm<ends[ix]) if len(ends) else np.zeros(len(tm),bool)
            credit=np.zeros((len(starts),len(roster)));np.add.at(credit,ix[on],(dt[:,None]*act)[on])
            den=dt@act.sum(1);miss=dt@np.maximum(act.sum(1)-on.astype(int),0);fa=dt@np.maximum(on.astype(int)-act.sum(1),0)
            c=dt@(on&act.any(1))-credit.max(axis=1).sum();oracles.append(dict(meeting_id=mid,method=kind,n=len(starts),den=den,miss=miss,fa=fa,conf=c,floor=miss+fa+c))
    (dst/'official.ref.rttm').write_text(''.join(refs));(dst/'official.uem').write_text(''.join(uem))
    for mode,lines in hyp.items():
        name=re.sub(r'[^a-z]+','_',mode);fn=dst/(name+'.rttm');fn.write_text(''.join(lines))
        q=subprocess.run(['perl',str(md),'-c','0','-r',str(dst/'official.ref.rttm'),'-s',str(fn),'-u',str(dst/'official.uem')],capture_output=True,text=True,check=True)
        (dst/(name+'.txt')).write_text(q.stdout+'\n'+q.stderr)
        g=tt[tt['mode']==mode];local=[g.den.sum(),g.miss.sum(),g.fa.sum(),(g.der-g.miss-g.fa).sum()]
        for key,needle,v in zip(stems,terms,local):
            sec=float(re.findall(re.escape(needle)+r'\s*=\s*([\d.]+)',q.stdout)[-1]);out.append(dict(mode=mode,term=key,local=v,nist=sec,difference=v-sec))
    o=pd.DataFrame(out);o.to_csv(RES/'external_der_check.csv',index=False);assert o.difference.abs().max()<.03
    pp=pd.DataFrame(oracles);pp.to_csv(DATA/'capacity_other_detectors.csv',index=False);rows=[]
    for method,g in pp.groupby('method'):
        r=dict(method=method,n=g.n.sum(),meetings=len(g))
        for s in ('floor','miss','fa','conf'):r[s],r[s+'_lo'],r[s+'_hi']=fold(g,g[s],g.den)
        rows.append(r)
    pd.DataFrame(rows).to_csv(RES/'capacity_other_detectors.csv',index=False)
    rows=[]
    for method in ['endpoint','previous only','single gate','first singleton','whole meeting (future)']:
        g=tt[tt['mode']=='independent vote'];base=tt[tt['mode']==method].set_index('meeting_id').reindex(g.meeting_id)
        r=dict(method='independent vote',compared_to=method)
        for term in ['der','fixed_error','miss','fa']:
            r[term],r[term+'_lo'],r[term+'_hi']=fold(g,base[term].to_numpy()-g[term],g.den)
        rows.append(r)
    pd.DataFrame(rows).to_csv(RES/'track_baselines_paired.csv',index=False)
if __name__=='__main__':run()
