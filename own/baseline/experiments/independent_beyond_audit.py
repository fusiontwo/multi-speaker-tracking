"""Direct float64 equations, first-stop diagnostics and matched-clock ID measurements."""
from itertools import permutations
from pathlib import Path
from experiments.independent_paths import AUDIT
import json
import numpy as np
import soundfile as sf
import torch
from scipy.optimize import linear_sum_assignment
from baselines.beyond_der.data import features, targets
from baselines.beyond_der.losses import components, objective, hungarian_match, first_stop
from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train import select_recording
from evaluation.io import read_jsonl, load_audio, digest

OUT=AUDIT/'beyond.json'
SIM=Path('results/metrics/beyond_der_simulation_audit')

def equations():
    rng=torch.Generator().manual_seed(504)
    l=torch.randn(11,5,generator=rng,dtype=torch.float64,requires_grad=True)
    z=torch.randn(5,generator=rng,dtype=torch.float64,requires_grad=True)
    y=(torch.rand(11,3,generator=rng)>.55).double()
    bce=torch.nn.functional.binary_cross_entropy
    permitted=[4,1,3,0]
    slots=min(permutations(permitted,3),key=lambda p:float(bce(l[:,p].sigmoid(),y).detach()))
    assert list(slots)==hungarian_match(l,y,permitted)
    actual=objective(components(l,z,y,slots,alpha=2),kind='hybrid')
    joint=z[list(slots)].sigmoid().square()*l[:,slots].sigmoid()
    cells=bce(joint,y,reduction='none')
    balanced=((cells*y).sum(0)/y.sum(0)+(cells*(1-y)).sum(0)/(1-y).sum(0)).mean()/2
    unused=sorted(set(range(5))-set(slots))
    expected=bce(l[:,slots].sigmoid(),y)+.1*bce(z.sigmoid(),torch.tensor([1.,1.,1.,0.,0.],dtype=z.dtype))+.5*(balanced-.1*torch.log1p(-z[unused].sigmoid()).mean())
    da=torch.autograd.grad(actual,(l,z)); db=torch.autograd.grad(expected,(l,z))
    diffs=[float((a-b).abs().max()) for a,b in zip(da,db)]
    assert max(diffs)<1e-12 and abs((actual-expected).item())<1e-12
    return dict(assignment=slots,hybrid_abs_error=abs((actual-expected).item()),gradient_max_abs=diffs,
                first_stop_at_tie=first_stop(torch.tensor([3.,0.,7.])),all_above=first_stop(torch.ones(9)))

def mapping(ref,pred):
    i,j=linear_sum_assignment(-(ref.astype('int64').T@pred))
    return list(zip(i.tolist(),j.tolist()))

def errors(ref,pred,matches):
    r=ref.sum(1);p=pred.sum(1)
    same=sum(np.count_nonzero(ref[:,i]&pred[:,j]) for i,j in matches)
    return dict(ref=int(r.sum()),miss=int(np.maximum(r-p,0).sum()),fa=int(np.maximum(p-r,0).sum()),confusion=int(np.minimum(r,p).sum()-same))

@torch.inference_mode()
def infer(model,x,activity=.5):
    o=model(x[None],generator=torch.Generator().manual_seed(20261123))
    z=o['existence_logits'][0]
    probs=z.sigmoid().tolist()
    count=next((i for i,v in enumerate(probs) if v<=.5),len(probs))
    assert first_stop(z)==count
    return count,probs,(o['activity_logits'][0,:,:count].sigmoid()>activity).numpy()

def main():
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    names=['baseline','hybrid_alpha2','eda_baseline']
    paths={s:Path('checkpoints/beyond_der_local_'+s+'/averaged.pt') for s in names}
    models={s:load_checkpoint(p,'cpu')[0].eval() for s,p in paths.items()}
    summary=dict(equations=equations(),weights={s:digest(p) for s,p in paths.items()},synthetic=[],real=[],session_slots=[])
    for d in read_jsonl(SIM/'scenes.jsonl'):
        folder=SIM/d['scene'];wav=folder/(d['scene']+'.wav')
        assert digest(wav)==d['wav_sha256']
        audio,sr=sf.read(wav,dtype='float32',always_2d=True)
        x=features(audio,sr); turns=[dict(start=t['render_start']/sr,end=t['render_end']/sr,speaker=t['speaker']) for t in read_jsonl(folder/'source_segments.jsonl')]
        ref=targets(turns,len(x))[0].numpy().astype(bool)
        for name,model in models.items():
            count,prob,pred=infer(model,x)
            summary['synthetic'].append(dict(scene=d['scene'],K=ref.shape[1],name=name,first_stop=count,prob=prob,
                 frames=len(x),errors=errors(ref,pred,mapping(ref,pred))))
    sessions=sorted((s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']=='test'),key=lambda s:s['session'])
    profile=Path('results/metrics/baseline_qualification/beyond_der/dev_threshold.json')
    threshold=json.loads(profile.read_text())['threshold']
    summary.update(real_activity_threshold=threshold, dev_profile=digest(profile), synthetic_activity_threshold=.5)
    for s in sessions[::11]:
        rec=select_recording(s); audio,sr=load_audio(rec)
        x=features(audio,sr); y=targets(s['utterances'],len(x))[0].numpy().astype(bool)
        # Match only scored UEM frames. Preserve the full waveform context during inference.
        centres=(np.arange(len(x))+.5)*.01
        mask=np.zeros(len(x),bool)
        for lo,hi in s['uem']: mask|=(centres>=lo)&(centres<hi)
        count,prob,full=infer(models['baseline'],x,threshold)
        summary['session_slots'].append(dict(session=s['session'],count=count,existence=prob,reference_count=int(y[mask].any(0).sum())))
        global_match=mapping(y[mask],full[mask])
        for a in range(0,len(x)-1499,1500):
            sl=slice(a,a+1500); valid=mask[sl]
            if not valid.any():continue
            local_k,short_probs,short=infer(models['baseline'],x[sl],threshold)
            r=y[sl][valid];f=full[sl][valid];p=short[valid]
            summary['real'].append(dict(session=s['session'],first_frame=a,gt_k=int(r.any(0).sum()),full_count=count,short_count=local_k,short_existence=short_probs,
                full_global=errors(r,f,global_match),full_local_oracle=errors(r,f,mapping(r,f)),short_local_oracle=errors(r,p,mapping(r,p))))
        print('meeting',s['session'],flush=True)
    OUT.write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
