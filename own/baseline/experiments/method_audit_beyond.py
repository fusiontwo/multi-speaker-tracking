"""Full-size EEND memorization diagnostic on three native simulated waveforms."""
from itertools import permutations
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from baselines.beyond_der.data import features,targets
from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.losses import components, first_stop,hungarian_match,objective
from evaluation.io import digest,read_jsonl
from experiments.qualify_beyond_activity import components as errors
from scripts.serial_experiments import save

OUT=Path('results/metrics/method_reliability/beyond')
SRC=Path('results/metrics/beyond_der_simulation_audit')
W={n:Path('checkpoints/beyond_der_local_'+p+'/averaged.pt') for n,p in [('ta','hybrid_alpha2'),('eda','eda_baseline')]}

def prepare(front):
    batches=[];info=[]
    for k in [1,2,4]:
        sid=f'k{k}_r000000';folder=SRC/sid;wav=folder/(sid+'.wav')
        scene=next(r for r in read_jsonl(SRC/'scenes.jsonl') if r['scene']==sid)
        assert digest(wav)==scene['wav_sha256'] and digest(folder/'source_segments.jsonl')==scene['source_segments_sha256']
        turns=[dict(speaker=r['speaker'],start=r['render_start']/16000,end=r['render_end']/16000) for r in read_jsonl(folder/'source_segments.jsonl')]
        whole,ids=targets(turns,scene['samples']//160)
        length=3200
        options=[]
        for a in range(0,len(whole)-length,100):
            crop=whole[a:a+length]
            balance=min(crop.sum(0).min().item(),(1-crop).sum(0).min().item())
            options.append((balance,-a))
        _,neg=max(options);start=-neg
        x,sr=sf.read(wav,start=start*160,frames=length*160,dtype='float32',always_2d=True)
        feat=features(x,sr,front);y,spk=targets(turns,len(feat),start/100)
        assert len(spk)==k and len(feat)==length and (y.sum(0)>0).all() and ((1-y).sum(0)>0).all()
        # Time-cell centres on the original sample clock, excluding any float-boundary ambiguity.
        t=start*160+np.arange(length)*160+80;direct=np.zeros((length,k),bool)
        for r in read_jsonl(folder/'source_segments.jsonl'):direct[:,spk.index(r['speaker'])]|=(t>=r['render_start'])&(t<r['render_end'])
        np.testing.assert_array_equal(y.numpy(),direct)
        batches.append((feat.cuda(),y.cuda()))
        info.append(dict(scene=sid,start_sample=start*160,samples=len(x),speakers=spk,frames=len(feat),
            on_frames=y.sum(0).int().tolist(),overlap_frames=int((y.sum(1)>1).sum()),wave=digest(wav),reference=scene['source_segments_sha256']))
    return batches,info

def evaluate(model,data,name):
    model.eval();rows=[]
    with torch.inference_mode():
        for i,(feat,y) in enumerate(data):
            o=model(feat[None],generator=torch.Generator().manual_seed(700+i));l=o['activity_logits'][0];z=o['existence_logits'][0];k=y.shape[1]
            count=first_stop(z);hyp=l[:,:count]>0
            e=errors(hyp.cpu().numpy(),y.bool().cpu().numpy());oracle=errors((l[:,:k]>0).cpu().numpy(),y.bool().cpu().numpy())
            slots=hungarian_match(l,y,list(range(k)))
            loss=F.binary_cross_entropy_with_logits(l[:,slots],y).item()
            brute=min(F.binary_cross_entropy_with_logits(l[:,p],y).item() for p in permutations(range(k)))
            assert abs(loss-brute)<2e-6
            parts=components(l,z,y,slots,alpha=2 if name=='ta' else 1,reduction='speaker' if name=='ta' else 'duration')
            rows.append(dict(count=count,reference=k,DER=float(e[:3].sum()/e[3]),MI=float(e[0]/e[3]),FA=float(e[1]/e[3]),CF=float(e[2]/e[3]),
                oracle_count_DER=float(oracle[:3].sum()/oracle[3]),existence=z.sigmoid().tolist(),assignment=slots,
                activity_BCE=loss,PIT_exhaustive_BCE=brute,loss=float(objective(parts,'hybrid' if name=='ta' else 'baseline'))))
    return rows

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    _,front,_=load_checkpoint(W['ta'],'cpu');data,inputs=prepare(front)
    plan=dict(code=digest(__file__),inputs=inputs,weights={k:digest(v) for k,v in W.items()},max_steps=360,eval_every=20,lr=.0002,seed=20261123,
        selection='32 s at one-second grid maximizing minimum active/inactive frame count across present identities. Same three seen clips throughout; no released test audio or label used to train. Early stop after two checks with exact counts and <=5% global DER on every clip. Fixed 0.5 thresholds. Diagnostic parameters confined to memory.')
    pp=OUT/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=plan:raise ValueError('Changed diagnostic registration')
    save(pp,plan)
    for name in W:
        torch.manual_seed(plan['seed']);model,_,_=load_checkpoint(W[name],'cuda')
        opt=torch.optim.Adam(model.parameters(),lr=plan['lr']);gen=torch.Generator().manual_seed(plan['seed'])
        history=[];passed=0;start=time.perf_counter()
        for step in range(plan['max_steps']+1):
            if step%20==0:
                checks=evaluate(model,data,name);history.append(dict(step=step,clips=checks))
                passed=passed+1 if all(r['count']==r['reference'] and r['DER']<=.05 for r in checks) else 0
                print(name,step,[(r['count'],round(r['DER'],3)) for r in checks],flush=True)
                save(OUT/(name+'_curve.json'),history)
                if passed==2 or step==plan['max_steps']:break
            model.train();opt.zero_grad(set_to_none=True)
            for feat,y in data:
                out=model(feat[None],generator=gen);l=out['activity_logits'][0];z=out['existence_logits'][0]
                slots=hungarian_match(l,y,list(range(y.shape[1])))
                terms=components(l,z,y,slots,alpha=2 if name=='ta' else 1,reduction='speaker' if name=='ta' else 'duration')
                (objective(terms,'hybrid' if name=='ta' else 'baseline')/len(data)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
        save(OUT/(name+'.json'),dict(passed=passed==2,elapsed_s=time.perf_counter()-start,final_step=step,initial=history[0]['clips'],final=checks,protocol=digest(pp),
            scope='Same-clip supervised capacity check; no diagnostic training parameters enter the main system or independent performance figures.'))
if __name__=='__main__':main()
