"""Single locked test run, no threshold search. Use after freezing all models."""
from pathlib import Path
import json
import hashlib

import numpy as np

from models.phase_probe import RAW, FEATURES, gather, evaluate, score_maps, features, delta

def native(d,step,origin):
    p=d["features"]["az"].reshape(-1,38)
    idx=p.argmax(-1)
    pred=origin+step*idx
    valid=idx<37
    active=d["active"]
    solo=active.sum(-1)==1
    gt=d["angles"][solo][active[solo]]
    error=delta(pred[solo],gt)
    overlap=d["target"][:,3]>0
    weak=d["target"][:,4]>0
    dist=np.where(active,delta(pred[:,None],d["angles"]),np.inf)
    nearest=dist.argmin(-1)
    hit=valid&(dist.min(-1)<=15)
    return dict(n_solo=int(solo.sum()),returned_solo=int(valid[solo].sum()),
                mae_solo_returned=float(error[valid[solo]].mean()),
                acc10_solo=float(((error<=10)&valid[solo]).mean()),
                acc15_solo=float(((error<=15)&valid[solo]).mean()),
                acc15_dominant=float((hit&(nearest!=d["widx"]))[overlap].mean()),
                weak15=float((hit&(nearest==d["widx"]))[weak].mean()),
                f1_15=float(2*hit.sum()/(valid.sum()+active.sum())))

def main():
    stem=RAW/'phase_probe_32_ac'
    meta=json.loads(stem.with_suffix('.json').read_text())
    digest=hashlib.sha256(stem.with_suffix(".npz").read_bytes()).hexdigest()
    selected=meta["best"]
    d=gather("test",24,True)
    results={}
    selected_keys=list(dict.fromkeys([selected,"emb","az","nemo_h","nemo_p"]))
    with np.load(stem.with_suffix(".npz")) as state:
        for k in selected_keys:
            params={f:state[k+"_"+f] for f in ("weights","bias","mu","scale")}
            z=(features(d,k)-params["mu"])/params["scale"]
            logits=z@params["weights"]+params["bias"]
            metrics=evaluate(d,logits)
            metrics.update(score_maps(logits[:,-72:-36],d,threshold=meta['dev'][k]['threshold']))
            results[k]=metrics
    report=dict(sha256=digest,selected=selected,blocks=len(d["target"]),overlap=int(d["target"][:,3].sum()),
                weak=int(d["target"][:,4].sum()),undercount=int(d["target"][:,5].sum()),results=results,
                native_signed=native(d,10,-180),native_colab=native(d,360/37,0))
    dest=RAW/'phase_test.json'
    text=json.dumps(report,indent=2)+'\n'
    if dest.exists():
        assert dest.read_text()==text
    else:
        dest.write_text(text)
    print(text)

if __name__=="__main__":
    main()
