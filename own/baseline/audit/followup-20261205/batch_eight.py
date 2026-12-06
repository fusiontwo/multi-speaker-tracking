"""Run only the outstanding native batch-eight FP32 arm, retaining the original batch axis."""
import json
import os
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
var=here.parent/'completion-20261203/variable'
sys.path.insert(0,str(var))
from gpu_factorial import FOLDER,TARGETS,score,set_tf32,signed_lags,write_json,read
import numpy as np
import torch
sys.path.insert(0,str(score.TREE))
from pact.inference import load_model
from src.training.dataset import SavedTSETestset,array_agnostic_collate_fn,unpack_batch,model_auxiliary_kwargs
from src.training.network_TACDeFTAN2 import _spatial_metric_values,itd_gccphat
from src.helpers.utils import compute_itd_gccphat

def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.75)
    set_tf32(torch)
    folder=here/'fp32-b8'
    folder.mkdir(exist_ok=True)
    version=dict(torch=str(torch.__version__),device=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                 allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),fraction=.75,tf32=False,autocast=False)
    panel=(0,488)
    networks={}
    def acquire(subset):
        if subset not in networks:
            n=score.MICS[subset]
            config=score.TREE/'experiments'/f'spatex_variable_budget{n}'/'config.json'
            a=read(config)['test_data']
            ds=SavedTSETestset(str(score.get_subset_path(subset)),max_n_mics=n,**{k:a[k] for k in ('alpha','d_model','azim_type')})
            cp=score.TREE/'checkpoints/spatex_variable.pt'
            model=load_model(str(config),str(cp),'cpu')
            networks[subset]=(model,ds)
        return networks[subset]
    def batch(subset,start):
        dest=folder/f'{subset}-{start}.json'
        if dest.exists():return read(dest)
        model,ds=acquire(subset)
        model.cuda()
        ids=ds.indices[start:start+8]
        samples=[ds[i] for i in range(start,start+len(ids))]
        host=array_agnostic_collate_fn(samples)
        mix,gt,en,cue,mask,xyz,meta=unpack_batch(host,'cuda')
        location=['input']
        handles=[]
        def enter(name):
            def remember(module,args):location[0]=name
            return remember
        for name,module in model.named_modules():
            if name:handles.append(module.register_forward_pre_hook(enter(name)))
        try:
            with torch.inference_mode(),torch.autocast('cuda',enabled=False):
                padded,rest=model.pad_signal(mix*mask[:,:,None])
                norm=model._masked_std(padded,mask)
                padding_same=[];mask_same=[];normalization=[]
                for i,sample in enumerate(samples):
                    one=array_agnostic_collate_fn([sample])
                    x,_,_,_,m,_,_=unpack_batch(one,'cuda')
                    y,s=model.pad_signal(x*m[:,:,None])
                    padding_same.append(s==rest and torch.equal(y[0],padded[i]))
                    mask_same.append(torch.equal(m[0],mask[i]))
                    normalization.append(float((model._masked_std(y,m)[0]-norm[i]).abs().max()))
                meta_row=dict(runtime=version,subset=subset,ids=ids,pad_samples=rest,padding_equal=padding_same,
                              mask_equal=mask_same,normalization_difference=normalization)
                del padded,norm,x,y
                if start in panel:
                    # Replay just the singleton front end for the first member.
                    # Observe the corresponding slice of the actual batch-eight call.
                    one=array_agnostic_collate_fn([samples[0]])
                    x,_,_,_,m,_,_=unpack_batch(one,'cuda')
                    x,_=model.pad_signal(x*m[:,:,None])
                    x=x/model._masked_std(x,m)
                    spec=torch.stft(x.reshape(-1,x.shape[-1]),n_fft=model.win,hop_length=model.hop,
                                    window=torch.hann_window(model.win).type(x.type()),return_complex=False)
                    encoder_in=spec.permute(0,3,2,1).contiguous()
                    single_input=encoder_in.cpu()
                    single_output=model.encoder(encoder_in).cpu()
                    del spec,x,encoder_in
                    front={'scene':ids[0]}
                    def compare(name,ref,actual):
                        first=actual[:len(ref)].detach().cpu()
                        front[name]=dict(equal=torch.equal(first,ref),max_abs=float((first-ref).abs().max()))
                    handles.append(model.encoder.register_forward_pre_hook(
                        lambda module,args:compare('stft',single_input,args[0])))
                    handles.append(model.encoder.register_forward_hook(
                        lambda module,args,value:compare('encoder',single_output,value)))
                    meta_row['front_end_fp32_b1_vs_b8']=front
                    torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    output,loss=model(mix,gt,en,cue,mic_mask=mask,mic_xyz=xyz,**model_auxiliary_kwargs(host,'cuda'))
                except torch.cuda.OutOfMemoryError as e:
                    result={**meta_row,'status':'capacity','last_module_entered':location[0],'error':str(e),
                            'peak_allocated':torch.cuda.max_memory_allocated()}
                else:
                    assert torch.isfinite(output).all() and torch.isfinite(loss)
                    values=_spatial_metric_values(itd_gccphat,output.float(),gt.float(),mask,score.FS)
                    pairs=np.triu_indices(score.MICS[subset],1)
                    rows={}
                    for i,uid in enumerate(ids):
                        assert str(meta[i]['sample_id']).zfill(6)==uid
                        wave=output[i].cpu().numpy()
                        prediction=signed_lags(score.pair_lags(wave,pairs,compute_itd_gccphat,torch))
                        truth=signed_lags(score.pair_lags(gt[i].cpu().numpy(),pairs,compute_itd_gccphat,torch))
                        independent=125*float(np.abs(np.array(prediction)-truth).mean())
                        assert abs(independent-values[i])<1e-4
                        old=read(FOLDER/'full'/subset/'fp32-b1'/(uid+'.json'))['rows'][uid]
                        rows[uid]=dict(official=float(values[i]),independent=independent,
                            same_lags=prediction==old['lag'],same_waveform=score.digest(wave.tobytes())==old['gpu_wave'])
                    result={**meta_row,'status':'measured','rows':rows}
        finally:
            for h in handles:h.remove()
            model.cpu()
            torch.cuda.empty_cache()
        write_json(dest,result)
        return result
    results=[batch(subset,i) for subset in TARGETS for i in panel]
    complete=all(d['status']=='measured' for d in results)
    if complete:
        results=[batch(subset,i) for subset in TARGETS for i in range(0,500,8)]
        complete=all(d['status']=='measured' for d in results)
    rows=[row for d in results for row in d.get('rows',{}).values()]
    write_json(here/'batch-eight-result.json',dict(complete=complete,scenes=len(rows),runtime=version,
        ditd=float(np.mean([r['official'] for r in rows])) if complete and len(rows)==1000 else None,
        attempts=[{k:d[k] for k in ('subset','ids','status','last_module_entered','peak_allocated','error') if k in d} for d in results if d['status']!='measured'],
        strict_change=False))

if __name__=='__main__':run()
