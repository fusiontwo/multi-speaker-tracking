"""Localize the batch dependence in the changed nine-microphone scene at fixed STFT."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import hashlib
import time
import numpy as np
import torch

def leaves(x,prefix=''):
    if torch.is_tensor(x):
        yield prefix,x
    elif isinstance(x,(list,tuple,dict)):
        for key,value in (x.items() if isinstance(x,dict) else enumerate(x)):
            yield from leaves(value,prefix+'/'+str(key))

def run_downstream(b,peaks,here):
    path=here/'stft-downstream.json'
    if path.is_file():return
    init=time.monotonic()
    subset='9ch_unmatch'
    n=b.score.MICS[subset]
    cfg=b.score.TREE/f'experiments/spatex_variable_budget{n}/config.json'
    args=b.read(cfg)['test_data']
    model=b.load_model(str(cfg),str(b.score.TREE/'checkpoints/spatex_variable.pt'),'cuda').eval()
    ds=b.SavedTSETestset(str(b.score.get_subset_path(subset)),max_n_mics=n,**{k:args[k] for k in ('alpha','d_model','azim_type')})
    items=[ds[i] for i in range(8)]
    branches={'encoder','spatial_feature_branch','geom_embedding','encoder_geometry_film','encoder_tac','spk_encoder','activity_head','decoder','output_refinement_head','global_gain_head'}
    modules={k:v for k,v in model.named_modules() if k in branches or
             (k.split('.')[0] in ('geom_embedding','encoder_tac','spk_encoder','activity_head') and 1<=k.count('.')<=2) or
             (k.split('.')[0] in ('mix_blocks','block_geometry_films','block_tacs') and k.count('.')==1)}
    reference={}; comparisons=[];stft=[];waves={};duration={};captures={}
    loaded=time.monotonic()-init
    def forward(name,batch8,record=False,save_name=None,inject_name=None):
        tick=time.monotonic()
        batch=b.array_agnostic_collate_fn(items if batch8 else items[:1])
        mix,gt,en,cue,mask,xyz,_=b.unpack_batch(batch,'cuda')
        native=torch.stft
        first=True
        def same_stft(*args,**kw):
            nonlocal first
            z=native(*args,**kw)
            if first:
                if stft:z[:n]=stft[0].to(z.device)
                else:stft.append(z[:n].detach().cpu().clone())
                first=False
            return z
        seen={}
        def align(tensor,shape):
            if list(tensor.shape)==shape:return tensor
            axes=[i for i,(left,right) in enumerate(zip(tensor.shape,shape)) if left!=right]
            if tensor.ndim!=len(shape) or len(axes)!=1:return None
            axis=axes[0]
            if tensor.shape[axis]!=8*shape[axis]:return None
            return tensor.narrow(axis,0,shape[axis])
        def signature(tensor):
            arr=tensor.detach().contiguous().cpu().numpy()
            data=arr.reshape(-1)
            return hashlib.sha256(memoryview(data).cast('B')).hexdigest(),data[::max(1,(len(data)+511)//512)].copy()
        def hook(key):
            def observed(module,ins,out):
                call=seen.get(key,0);seen[key]=call+1
                label=f'{key}#{call}'
                if save_name==label and torch.is_tensor(out):captures[label]=out.detach().cpu().clone()
                if inject_name==label:
                    saved=captures[label];target=align(out,list(saved.shape))
                    assert target is not None
                    target.copy_(saved.to(device=out.device))
                if not record:return
                stats={}
                for role,value in [('input',ins),('output',out)]:
                    for item,leaf in leaves(value):
                        feature=(label,role,item)
                        if not batch8:
                            token,sampled=signature(leaf)
                            reference[feature]=(list(leaf.shape),token,sampled)
                        else:
                            shape,token,sampled=reference[feature]
                            view=align(leaf,shape)
                            if view is None:stats[role+item]=dict(mapped=False);continue
                            test,selected=signature(view)
                            diff=np.abs(selected.astype(np.float64)-sampled.astype(np.float64))
                            stats[role+item]=dict(mapped=True,identical=test==token,sampled_max_abs=float(diff.max()) if diff.size else 0.)
                if batch8:comparisons.append(dict(call=label,module=type(module).__name__,stats=stats,single_tensor=torch.is_tensor(out)))
            return observed
        with torch.inference_mode(),ExitStack() as hooks:
            hooks.enter_context(patch.object(torch,'stft',same_stft))
            for key,m in modules.items():
                if record or key in ((save_name or '').split('#')[0],(inject_name or '').split('#')[0]):
                    hooks.enter_context(m.register_forward_hook(hook(key)))
            wave=model(mix,None,en,cue,mic_mask=mask,mic_xyz=xyz)[0].detach().cpu()
        duration[name]=time.monotonic()-tick
        waves[name]=wave
        return gt[0].cpu()
    gt=forward('single',False,record=True,save_name='decoder#0')
    forward('same_stft',True,record=True)
    direct=[]
    for row in comparisons:
        inp=[v for k,v in row['stats'].items() if k.startswith('input')]
        out=[v for k,v in row['stats'].items() if k.startswith('output')]
        if inp and all(v.get('identical') is True for v in inp) and any(v.get('identical') is False for v in out):direct.append(row)
    if direct and direct[0]['single_tensor']:
        name=direct[0]['call']
        if name not in captures:forward('capture_first',False,save_name=name)
        forward('same_first_operation',True,inject_name=name)
    forward('same_decoder',True,inject_name='decoder#0')
    tick=time.monotonic()
    target=peaks(gt.numpy())['lag']
    results={}
    for k,w in waves.items():
        if k=='capture_first':continue
        lags=peaks(w.numpy())['lag']
        results[k]=dict(wave_max_abs=float((w-waves['single']).abs().max()),
                        lag=lags,ditd_us=125*float(np.mean(np.abs(np.asarray(lags)-target))))
    original=b.read(here/'stft/9ch_unmatch-0.json')
    assert results['single']['ditd_us']==original['single']['ditd_us']
    assert results['same_stft']['ditd_us']==original['batch_using_b1']['ditd_us']
    b.write_json(path,dict(scene=ds.indices[0],group=ds.indices[:8],module_comparisons=comparisons,
           identical_input_different_output=[x['call'] for x in direct],results=results,initialization_seconds=loaded,
           inference_and_capture_seconds=sum(duration.values()),passes_seconds=duration,evaluation_seconds=time.monotonic()-tick))
