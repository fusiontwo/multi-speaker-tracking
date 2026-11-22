"""Trace the historical decoupled TA result to raw posteriors, activity and identity on a fixed clock."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from baselines.beyond_der.data import features,targets
from baselines.beyond_der.losses import components as gated,first_stop
from baselines.beyond_der.run import load_checkpoint
from evaluation.io import digest,read_jsonl
from experiments.four_beyond_validation import OUT,OLD,MANIFEST,locata,score,aggregate
from scripts.serial_experiments import save

WEIGHT=Path('checkpoints/beyond_der_local_baseline/averaged.pt')
def main():
    torch.set_num_threads(2);torch.manual_seed(2026);torch.backends.mha.set_fastpath_enabled(False)
    model,front,_=load_checkpoint(WEIGHT,'cpu')
    manifest=read_jsonl(MANIFEST)
    d={}
    for ds in ['notsofar','mcorec']:
        for split in ['train','dev','test']:
            sessions=[s for s in manifest if s['dataset']==ds and s['split']==split]
            d[ds+'_'+split]=dict(Counter(len({u['speaker'] for u in s['utterances']}) for s in sessions))
    historical=[];new=[]
    selected=json.loads((OLD/'dev_threshold.json').read_text())['threshold']
    output=OUT/'decoupled';output.mkdir(exist_ok=True)
    old_proto=json.loads((OLD/'protocol.json').read_text())
    assert digest(WEIGHT)==old_proto['weights'] and selected==.25
    ids=set(old_proto['test'])
    for s in manifest:
        if s['dataset']!='notsofar' or s['session'] not in ids:continue
        with np.load(OLD/'test'/s['session']/'posterior.npz') as z:
            assert str(z['protocol'])==digest(OLD/'protocol.json')
            row,_=score(z['probs'],int(z['count']),float(z['length']),s['utterances'],s['uem'],selected)
        historical.append(dict(session=s['session'],**row))
    folders=json.loads((OUT/'protocol.json').read_text())['independent_locata']
    for path in map(Path,folders):
        wave,turns,uem=locata(path);x=features(wave,16000,front)
        with torch.inference_mode():out=model(x[None])
        prob=out['activity_logits'][0].sigmoid().numpy();count=first_stop(out['existence_logits'][0])
        row,pred=score(prob,count,len(wave)/16000,turns,uem,selected)
        new.append(dict(recording=str(path),**row));save(output/('_'.join(path.parts[-3:-1])+'.json'),dict(segments=pred,count=count))
    summary=aggregate(historical)
    previous=json.loads((OLD/'summary.json').read_text())['results']['dev_selected']['DER']
    if abs(previous-summary['DER'])>1e-10:raise ValueError('Historical score failed interval-level reproduction')
    hist={}
    for name in ['baseline','hybrid_alpha2']:
        r=read_jsonl('results/metrics/beyond_der_local/'+name+'/notsofar/predictions.jsonl')
        hist[name]=dict(Counter(x['estimated_count'] for x in r))
    stress=[]
    for v in [20.,100.,120.,1000.]:
        l=torch.full((2,1),v,requires_grad=True);z=torch.full((1,),v,requires_grad=True)
        val=gated(l,z,torch.tensor([[0.],[1.]]),[0],alpha=2)['matched'];val.backward()
        stress.append(dict(logit=v,matched_loss=val.item(),silent_gradient=l.grad[0].item(),existence_gradient=z.grad.item()))
    save(output/'sessions.json',dict(historical=historical,independent=new))
    save(output/'summary.json',dict(decoupled_historical=summary,decoupled_independent=aggregate(new),old_absolute_der_difference=abs(previous-summary['DER']),
        dev_fixed_activity=selected,test_count_histograms=hist,annotation_count_histograms=d,
        checkpoint=digest(WEIGHT),score_inputs=digest(OLD/'protocol.json'),loss_source=digest('baselines/beyond_der/losses.py'),stress=stress))
if __name__=='__main__':main()
