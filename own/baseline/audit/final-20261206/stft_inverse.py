"""Intervene separately on the inverse transform's input and output in one nine-microphone scene."""
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import inspect
import numpy as np
import torch
import time

def run(b,peaks,here):
    dest=here/'stft-inverse.json'
    if dest.exists():return
    start=time.monotonic()
    subset='9ch_unmatch'
    n=b.score.MICS[subset]
    cfg=b.score.TREE/f'experiments/spatex_variable_budget{n}/config.json'
    args=b.read(cfg)['test_data']
    model=b.load_model(str(cfg),str(b.score.TREE/'checkpoints/spatex_variable.pt'),'cuda').eval()
    ds=b.SavedTSETestset(str(b.score.get_subset_path(subset)),max_n_mics=n,**{k:args[k] for k in ('alpha','d_model','azim_type')})
    scenes=[ds[i] for i in range(8)]
    ref={}
    rows={}
    loaded=time.monotonic()-start
    eval_time=0
    inf_time=0
    for name,overrides in [('single',()),('same_analysis',('analysis',)),('same_inverse_input',('analysis','spectrum')),('same_inverse_output',('analysis','inverse')),('same_inverse_and_std',('analysis','inverse','std'))]:
        start=time.monotonic()
        single=name=='single'
        mix,truth,en,cue,mask,xyz,_=b.unpack_batch(b.array_agnostic_collate_fn(scenes[:1] if single else scenes),'cuda')
        row={}
        def match(label,value,amount):
            view=value[:amount]
            if single:ref[label]=view.detach().clone()
            row[label+'_max_abs_before_override']=float((view-ref[label]).abs().max())
            if label in overrides:
                value=value.clone()
                value[:amount]=ref[label]
            return value
        native_stft=torch.stft
        native_istft=torch.istft
        native_std=model._masked_std
        def stft(*a,**kw):return match('analysis',native_stft(*a,**kw),n)
        def istft(spectrum,*a,**kw):
            return match('inverse',native_istft(match('spectrum',spectrum,n),*a,**kw),n)
        def std(*a,**kw):return match('std',native_std(*a,**kw),1)
        with torch.inference_mode(),ExitStack() as hooks:
            hooks.enter_context(patch.object(torch,'stft',stft))
            hooks.enter_context(patch.object(torch,'istft',istft))
            hooks.enter_context(patch.object(model,'_masked_std',std))
            wave=model(mix,None,en,cue,mic_mask=mask,mic_xyz=xyz)[0].cpu()
        inf_time+=time.monotonic()-start
        tick=time.monotonic()
        if single:ref['wave']=wave;target=peaks(truth[0].cpu().numpy())['lag']
        lags=peaks(wave.numpy())['lag']
        rows[name]=dict(row,wave_max_abs=float((wave-ref['wave']).abs().max()),ditd_us=125*float(np.mean(np.abs(np.asarray(lags)-target))),lag=lags)
        eval_time+=time.monotonic()-tick
    old=b.read(here/'stft-downstream.json')['results']
    assert rows['same_analysis']['ditd_us']==old['same_stft']['ditd_us']
    b.write_json(dest,dict(results=rows,module_source=inspect.getfile(type(model)),global_gain=type(model.global_gain_head).__name__,
                refinement=type(model.output_refinement_head).__name__,initialization_seconds=loaded,inference_and_capture_seconds=inf_time,
                evaluation_seconds=eval_time,scene=ds.indices[0],batch=ds.indices[:8]))
