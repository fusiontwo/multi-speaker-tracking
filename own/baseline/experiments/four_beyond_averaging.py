"""Diagnose checkpoint averaging and population BN on training recordings only."""
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
import torch
from baselines.beyond_der.data import features,load_example
from baselines.beyond_der.losses import first_stop
from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train import select_recording
from baselines.beyond_der.train_cached import atomic_save
from evaluation.io import read_jsonl,digest,load_audio
from evaluation.intervals import by_speaker
from experiments.four_beyond_validation import OUT,WEIGHTS,MANIFEST,GRID,components,occupancy,fixed,score,aggregate,locata
from scripts.serial_experiments import save

DEST=OUT/'averaging'
class LayerReached(Exception):
    pass

@torch.inference_mode()
def population_bn(model,train_features):
    evidence=[]
    for name,bn in model.named_modules():
        if not isinstance(bn,torch.nn.BatchNorm1d):continue
        moments=torch.zeros(2,bn.num_features,dtype=torch.float64);n=0
        def collect(module,args):
            nonlocal n
            x=args[0].double()
            moments[0].add_(x.sum((0,2)));moments[1].add_(x.square().sum((0,2)))
            n+=x.shape[0]*x.shape[2]
            raise LayerReached
        handle=bn.register_forward_pre_hook(collect)
        try:
            for feat in train_features:
                try:model(feat[None])
                except LayerReached:continue
                raise ValueError('Normalizer not executed')
        finally:handle.remove()
        mean=moments[0]/n;var=(moments[1]-n*mean.square())/(n-1)
        if not (var>0).all():raise ValueError('Population variance')
        evidence.append(dict(layer=name,frames=n,mean_rms_change=float((bn.running_mean-mean).square().mean().sqrt()),
            variance_rms_change=float((bn.running_var-var).square().mean().sqrt())))
        bn.running_mean.copy_(mean);bn.running_var.copy_(var)
        print('calibrated',name,flush=True)
    assert len(evidence)==8
    return evidence

def main():
    DEST.mkdir(exist_ok=True);torch.set_num_threads(2);torch.manual_seed(2026);torch.backends.mha.set_fastpath_enabled(False)
    roster=read_jsonl(MANIFEST);sessions=[r for r in roster if r['dataset'] in ('notsofar','mcorec') and r['split']=='train']
    dev=sorted([r for r in roster if r['dataset']=='notsofar' and r['split']=='dev'],key=lambda s:s['session'])
    test=sorted([r for r in roster if r['dataset']=='notsofar' and r['split']=='test'],key=lambda s:s['session'])
    model,front,ck=load_checkpoint(WEIGHTS,'cpu')
    assert set(ck['training_provenance']['train_groups'])=={r['leakage_group'] for r in sessions} and len(sessions)==128
    best=Path(min(json.loads((WEIGHTS.parent/'validation_index.json').read_text()),key=lambda r:(r['der'],r['path']))['path'])
    fixed(DEST/'protocol.json',dict(model=digest(WEIGHTS),best_single=digest(best),training=sorted(r['leakage_group'] for r in sessions),
        dev=[s['session'] for s in dev],test=[s['session'] for s in test],code=digest(__file__),
        scope='Only the averaged hybrid alpha2. Each BN input population recomputed sequentially on all frames of original 128 training meetings, dropout off. No parameter update. Native average and Dev-best single shown as controls.',
        decision='Only if calibrated top-10 improves over native top-10 at their respective minimum pooled 36-meeting Dev DER on the fixed grid, deploy that candidate at its frozen threshold. Single checkpoint never used to choose a new test variant. Previously accessed evaluation domains are labeled exploratory.'))
    candidate=DEST/'population_bn.pt'
    if not candidate.exists():
        start=time.perf_counter()
        xs=[load_example(s,select_recording(s),front)[0] for s in sessions]
        evidence=population_bn(model,xs);del xs
        new=model.state_dict()
        changed=[k for k,v in new.items() if not torch.equal(v,ck['state_dict'][k])]
        assert len(changed)==16 and all(k.endswith(('.running_mean','.running_var')) for k in changed)
        ck['state_dict']=new;ck['population_bn_audit']=dict(protocol=digest(DEST/'protocol.json'),source=digest(WEIGHTS))
        atomic_save(ck,candidate)
        save(DEST/'moments.json',dict(layers=evidence,changed_buffers=changed,trainable_parameters_changed=0,seconds=time.perf_counter()-start))
    panels=[]
    for s in dev:
        wave,sr=load_audio(select_recording(s));f=features(wave,sr,front)
        t=(np.arange(len(f))+.5)*.01;valid=occupancy(t,s['uem'])
        ref=np.stack([occupancy(t,v) for v in by_speaker(s['utterances'],s['uem']).values()],axis=1)[valid]
        panels.append((f,valid,ref))
    controls={}
    for name,path in [('native_average',WEIGHTS),('best_single',best),('population_bn',candidate)]:
        model,_,_=load_checkpoint(path,'cpu');matrix=np.zeros((len(GRID),4));counts=[]
        for f,valid,ref in panels:
            with torch.inference_mode():out=model(f[None])
            prob=out['activity_logits'][0].sigmoid().numpy();count=first_stop(out['existence_logits'][0]);counts.append(count)
            for j,q in enumerate(GRID):matrix[j]+=components((prob[:,:count]>q)[valid],ref)
        rates=matrix[:,:3].sum(1)/matrix[:,3]
        i=min(range(len(GRID)),key=lambda k:(rates[k],abs(GRID[k]-.5)))
        controls[name]=dict(threshold=GRID[i],der=float(rates[i]),native_threshold_der=float(rates[GRID.index(.5)]),rates=list(rates),
            count_histogram=dict(Counter(map(str,counts))),weights=digest(path))
    old=json.loads((OUT/'dev.json').read_text())
    np.testing.assert_allclose(controls['native_average']['rates'],old['pooled_frame_der'],atol=1e-10)
    wins=controls['population_bn']['der']<controls['native_average']['der']
    fixed(DEST/'dev.json',dict(controls=controls,selected_population_bn=bool(wins)))
    if not wins:return
    q=controls['population_bn']['threshold'];summary={}
    for group,items in [('historical_notsofar',test),('previously_evaluated_locata',json.loads((OUT/'protocol.json').read_text())['independent_locata'])]:
        rows=[]
        for item in items:
            if group=='historical_notsofar':
                s=item;sid=s['session'];x,sr=load_audio(select_recording(s));turns=s['utterances'];uem=s['uem']
            else:
                p=Path(item);sid='_'.join(p.parts[-3:-1]);x,turns,uem=locata(p);sr=16000
            f=features(x,sr,front)
            with torch.inference_mode():out=model(f[None])
            c=first_stop(out['existence_logits'][0]);pred=out['activity_logits'][0].sigmoid().numpy()
            row,segments=score(pred,c,len(x)/sr,turns,uem,q)
            rows.append(row);folder=DEST/group;folder.mkdir(exist_ok=True)
            save(folder/(sid+'.json'),dict(segments=segments,count=c,score=row))
        summary[group]=aggregate(rows);save(DEST/'followup.json',summary)
if __name__=='__main__':main()
