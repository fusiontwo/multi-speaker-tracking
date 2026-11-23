"""Development-only fitting and calibration; inference consumes estimate-derived rows."""
import argparse
from time import perf_counter
from sklearn.linear_model import LogisticRegression,Ridge
from .common import *
from .scoring import labels
from .events import build

MODES=('ac','sp','as','llm','llm_current','ac_llm','sp_llm','as_llm')
KINDS=('KEEP','RELABEL','SPLIT','MERGE','SUSPECT_MISSING')

def parts(mode):
    return mode in ('ac','as','ac_llm','as_llm'),mode in ('sp','as','sp_llm','as_llm'),'llm' in mode

def features(e,mode,j=None):
    a,s,l=parts(mode);opts=e['options'];out=[]
    for use,typ in [(a,'ac'),(s,'sp')]:
        if not use:continue
        out.extend(e[typ])
        if j is not None:out.extend(opts[j][typ])
        else:out.extend(np.max([o[typ] for o in opts],axis=0).tolist())
    if l:
        q=e['current' if mode=='llm_current' else 'llm']['probs']
        out.extend([q[0],q[-1],max(q[1:]),sum(-p*np.log(max(1.e-10,p)) for p in q)])
        if j is not None:out.extend([q[j],q[j]-q[0]])
    if j is not None:out.extend(float(opts[j]['kind']==kind) for kind in KINDS[1:])
    return out

def fit(x,y,regress=False):
    x=np.asarray(x);mu=x.mean(0);sd=x.std(0);sd[sd<1.e-6]=1.
    if not regress and len(set(y))<2:
        coef=np.zeros(len(mu));bias=12. if y[0] else -12.
    else:
        model=(Ridge(alpha=30.) if regress else LogisticRegression(C=.1,max_iter=500)).fit((x-mu)/sd,y)
        coef=model.coef_.reshape(-1);bias=float(np.asarray(model.intercept_).reshape(-1)[0])
    return dict(mu=mu.tolist(),sd=sd.tolist(),coef=coef.tolist(),bias=bias,regress=regress)

def predict(m,x):
    z=(np.asarray(x)-m['mu'])/m['sd']@m['coef']+m['bias']
    return float(z if m['regress'] else 1/(1+np.exp(-np.clip(z,-50,50))))

def load(split,truth=False):
    rows=[]
    for s in read(ROOT/'protocol.json')['roster']:
        if s['split']!=split:continue
        sid=s['session'];events=read(ROOT/'events'/f'{sid}.json')
        llm=read(ROOT/'llm'/f'{sid}.json')
        # Measure host-side estimate assembly separately from cached model forwards.
        start=perf_counter();rebuilt=build(s);build_s=(perf_counter()-start)/len(events)
        assert json.loads(json.dumps(rebuilt))==events
        current=read(ROOT/'llm_current'/f'{sid}.json')
        for e,l,cur in zip(events,llm,current,strict=True):
            assert e['id']==l['id'];e.update(llm=l,current=cur,assembly_s=build_s)
        if truth:
            y=labels(s,events)
            for e,v in zip(events,y,strict=True):e['truth']=v
        rows+=events
    return rows

def cap(scores,truth,alpha=.1):
    scores=np.array(scores);truth=np.array(truth,bool);n=(~truth).sum()
    if not n:return 1.000001
    thresholds=[v for v in sorted(set(scores)) if ((scores>=v)&~truth).sum()<=alpha*n]
    return float(min(thresholds)) if thresholds else 1.000001

def scores(e,mode,m):
    if mode in ('llm','llm_current'):
        q=e['current' if mode=='llm_current' else 'llm']['probs']
        return 1-q[0],q
    return predict(m['det'],features(e,mode)),[0.]+[predict(m['correct'],features(e,mode,j)) for j in range(1,len(e['options']))]

def good(e,j):
    if e['options'][j]['kind']=='SUSPECT_MISSING':return e['truth']['miss_block']
    return e['truth']['actions'][str(j)]['gain']>10

def calibrate():
    a=load('fit',True);b=load('cal',True)
    models={}
    for mode in MODES:
        preds=[(e,j) for e in a for j in range(1,len(e['options']))]
        m=dict(det=fit([features(e,mode) for e in a],[e['truth']['error_block'] for e in a]),
               correct=fit([features(e,mode,j) for e,j in preds],[good(e,j) for e,j in preds]))
        ds=[scores(e,mode,m)[0] for e in b];m['alarm']=cap(ds,[e['truth']['error_block'] for e in b])
        # Fit acceptance on per-option proposals, then freeze for all downstream comparisons.
        oscores=[];ys=[]
        for e in b:
            _,v=scores(e,mode,m)
            oscores+=v[1:];ys += [good(e,j) for j in range(1,len(v))]
        m['accept']=cap(oscores,ys,.15)
        m['reject']=float(np.quantile(oscores,.25))
        m['arms']={arm:fit([features(e,mode) for e in a],[e['truth']['actions'][arm]['gain']/100 for e in a],True) for arm in ARMS[1:]}
        models[mode]=m
    fixed=max(ARMS[1:],key=lambda k:sum(e['truth']['actions'][k]['gain'] for e in b))
    # Fixed deterministic reservations derived before test. Work-conserving debits use observed past costs.
    reservations={k:float(1.25*max(e['costs'][k] for e in a+b)+.05) for k in ARMS[1:]}
    opt=dict(models=models,always=fixed,reservations=reservations,dev_ids=[e['id'] for e in a+b],
             extra_budgets=[round(v*max(reservations.values())*10,3) for v in (.25,.5,1.,1.5)],
             confidence_cut=float(np.median([v['ac'][0] for v in b])),
             endpoints=sha(ROOT/'endpoints.json'),code={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('scoring.py'),Path(__file__).with_name('decisions.py'),Path(__file__).with_name('events.py'))})
    opt['feature_reserves']={k:1.25*max(v[var] for v in a+b)+.002 for k,var in
        [('ac','ac_seconds'),('sp','sp_seconds'),('warm_ac','warm_ac'),('warm_sp','warm_sp')]}
    opt['feature_reserves']['llm']=1.25*max(v['llm']['seconds'] for v in a+b)+.002
    # Fixed preparation allowance, independent of benchmark IO frequency.
    opt['feature_reserves']['assembly']=.25
    dest=ROOT/'frozen_policy.json'
    if dest.exists() and read(dest)!=opt:raise ValueError('Frozen policy changed')
    save(dest,opt)
    print('frozen',len(a),len(b),fixed,opt['extra_budgets'],flush=True)
if __name__=='__main__':calibrate()
