"""Paired scene-cluster resampling of predeclared synthetic test weak-activity AP."""
import json
import numpy as np
from models.phase_probe import RAW,gather,features

def ap_by_scene(score,y,counts):
    # Descending ranking, merge ties and handle zero-weight groups from resampling.
    j=np.argsort(-score)
    last=np.r_[score[j][1:]!=score[j][:-1],True]
    truth=y[j].astype(float)
    ap=[]
    for w in counts:
        n=w[j//24]
        num=(n*truth).cumsum()[last]
        den=n.cumsum()[last]
        ap.append((num/den.clip(1)*np.diff(np.r_[0,num])).sum()/num[-1])
    return np.array(ap)

if __name__=='__main__':
    d=gather("test",24,True)
    n=len(d['target'])//24
    rng=np.random.default_rng(812)
    counts=rng.multinomial(n,np.full(n,1/n),size=2000)
    pred={}
    with np.load(RAW/'phase_probe_32_ac.npz') as s:
        for k in ['mean3','emb','az','nemo_h','nemo_p']:
            x=(features(d,k)-s[k+'_mu'])/s[k+'_scale']
            score=x@s[k+'_weights'][:,4]+s[k+'_bias'][4]
            pred[k]=ap_by_scene(score,d['target'][:,4],counts)
    report={}
    for first,second in [('mean3','emb'),('mean3','az'),('nemo_h','nemo_p')]:
        report[first+'-'+second]=np.quantile(pred[first]-pred[second],[.025,.975]).tolist()
    print(report)
    (RAW/'phase_bootstrap.json').write_text(json.dumps(report,indent=2)+'\n')
