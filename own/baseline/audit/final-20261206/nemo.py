"""Stream original-duration frontend subbatches into a retained first native update."""
import json
import os
from pathlib import Path
import sys
import time

entry=time.time()
HERE=Path(__file__).resolve().parent
src=HERE.parent/'completion-20261203/nemotron'
sys.path.insert(0,str(src))
import first_chunk as trace
from nemo.collections.asr.models import SortformerEncLabelModel
from nemo.collections.asr.parts.utils.transcribe_utils import read_and_maybe_sort_manifest
import soundfile as sf
import torch

side=sys.argv[1]
folder=HERE/'nemo'/side
linear=os.environ.get('NEMO_LINEAR_CONTROL')
intervention=os.environ.get('NEMO_CHUNK_INTERVENTION')
dispatch_check=os.environ.get('NEMO_DISPATCH_CHECK')
trace_step=int(os.environ.get('NEMO_TRACE_STREAM_UPDATE','1'))
if trace_step not in (1,2) or (trace_step!=1 and not dispatch_check):
    raise ValueError('The second-step replay requires the paired precision control')
cache_prefix=os.environ.get('NEMO_CACHE_PREFIX')=='1'
stable_head=os.environ.get('NEMO_CACHE_CONV')=='1'
projection=os.environ.get('NEMO_SECOND_LINEAR')
if cache_prefix and (not dispatch_check or projection or trace_step!=1):
    raise ValueError('The cache control requires the paired precision frontend')
if projection and (projection not in ('first','all') or trace_step!=2 or not dispatch_check):
    raise ValueError('Second-update projection requires the paired precision replay')
if dispatch_check:
    assert not linear and not intervention and not os.environ.get('NEMO_NUMERIC_TARGET')
    folder=HERE.parent/'resolution-20261207'/('nemo-stream' if trace_step==1 else 'nemo-second')/side
    if projection:folder=folder.parent/('double-'+projection)/side
    if cache_prefix:folder=HERE.parent/'resolution-20261207'/('nemo-conv-cache' if stable_head else 'nemo-linear-cache')/side
elif linear:
    folder=HERE/'nemo/linear'/side
    os.environ['NEMO_NUMERIC_TARGET']=(folder/'target.json').read_text()
elif intervention:
    assert side=='A' and not os.environ.get('NEMO_NUMERIC_TARGET')
    folder=HERE/'nemo/intervention'/intervention
elif os.environ.get('NEMO_NUMERIC_TARGET'):folder=folder/'numeric'
folder.mkdir(exist_ok=True,parents=True)
os.chdir(folder)
rows=read_and_maybe_sort_manifest(str(trace.study.original(side)/'audio.jsonl'),try_sort=True)

@torch.no_grad()
def first(self):
    frontend_start=time.time()
    lengths=[round(16000*r['duration']) for r in rows]
    assert self.streaming_mode and not self.training and self.max_batch_dur==3000
    assert max(lengths)*len(rows)/16000 > self.max_batch_dur
    sm=self.sortformer_modules
    updates=sm.fifo_len//sm.chunk_len+4 if cache_prefix else trace_step
    frames=(sm.chunk_len*updates+sm.chunk_right_context)*sm.subsampling_factor
    start=0
    prefixes=[]
    sizes=[]
    partitions=[]
    while start<len(rows):
        end=start+1
        maximum=lengths[start]
        while end<len(rows) and (end-start+1)*max(maximum,lengths[end])/16000<=self.max_batch_dur:
            maximum=max(maximum,lengths[end])
            end+=1
        wave=torch.zeros((end-start,maximum),device=self.device,dtype=torch.float32)
        for i in range(start,end):
            with sf.SoundFile(rows[i]['audio_filepath']) as f:
                assert f.samplerate==16000 and f.channels==1
                f.seek(round(rows[i]['offset']*16000))
                pos=0
                for x in f.blocks(blocksize=262144,frames=lengths[i],dtype='float32'):
                    wave[i-start,pos:pos+len(x)].copy_(torch.from_numpy(x))
                    pos+=len(x)
                assert pos==lengths[i]
        lens=torch.tensor(lengths[start:end],device=self.device)
        feat,flen=self.preprocessor(input_signal=wave,length=lens)
        assert flen.min()>frames
        prefixes.append(feat[:,:,:frames].to(self.dtype).contiguous())
        sizes.append(flen)
        partitions.append([start,end,maximum])
        del wave,feat
        start=end
    trace.study.dump(folder/'frontend.json',dict(partitions=partitions,frame_count=frames,begin=frontend_start,end=time.time(),
        feature=trace.leaves(torch.cat(prefixes),torch),lengths=torch.cat(sizes).tolist()))
    start=time.time()
    try:
        self.forward_streaming(torch.cat(prefixes),torch.cat(sizes))
    finally:
        trace.study.dump(folder/'timing.json',dict(init=frontend_start-entry,frontend=start-frontend_start,forward_and_trace=time.time()-start))

SortformerEncLabelModel.test_batch=first
if intervention or (linear and side=='A'):
    sys.path.insert(0,str(HERE))
    from nemo_gelu_patch import install,finish
    table,edits=install(SortformerEncLabelModel,trace,HERE,folder,intervention or 'first')
if linear:
    build=SortformerEncLabelModel.restore_from
    def record_parameters(*args,**kwargs):
        model=build(*args,**kwargs)
        layer=model.get_submodule('encoder.layers.0.ffn.net.3')
        trace.study.dump(folder/'weights.json',dict(weight=trace.leaves(layer.weight,torch),bias=trace.leaves(layer.bias,torch)))
        return model
    SortformerEncLabelModel.restore_from=staticmethod(record_parameters)
if dispatch_check:
    if dispatch_check!='fp64-gelu-fp32-reduction':
        raise ValueError('Unknown dispatch control')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    native_restore=SortformerEncLabelModel.restore_from
    def consistent_restore(*args,**kwargs):
        model=native_restore(*args,**kwargs)
        def gelu(x):
            # Common mathematical definition, evaluated on the actual activation.
            z=x.double()
            return (.5*z*torch.erfc(-z/(2.**.5))).to(x.dtype)
        for mod in model.modules():
            if isinstance(mod,torch.nn.GELU):
                assert mod.approximate=='none'
                mod.forward=gelu
        if cache_prefix:
            sys.path.insert(0,str(HERE.parent/"resolution-20261207"))
            from nemo_cache_precision import install as watch_cache
            watch_cache(model,side,folder,trace.leaves,trace.study.dump,stable_head)
            return model
        update=model.forward_streaming_step
        second=False
        if projection:
            import torch.nn.functional as functional
            observed=json.loads((folder.parents[1]/side/'trace.json').read_bytes())['calls'][14]
            selected=observed['name']
            def stable(module,name):
                native=module.forward
                def apply(x):
                    if not second:
                        return native(x)
                    dtype=torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else x.dtype
                    with torch.autocast('cuda',enabled=False):
                        cast=lambda v:v.to(dtype).double() if v is not None else None
                        y=functional.linear(cast(x),cast(module.weight),cast(module.bias)).to(dtype)
                    if name==selected:
                        original=native(x)
                        if projection=='first':
                            assert trace.leaves(x,torch)==observed['inputs'][0][0]
                            assert trace.leaves(original,torch)==observed['output']
                        trace.study.dump(folder/'projection.json',dict(name=name,input=trace.leaves(x,torch),
                            original=trace.leaves(original,torch),result=trace.leaves(y,torch),
                            weight=trace.leaves(module.weight,torch),bias=trace.leaves(module.bias,torch),
                            rounded_different=int(torch.count_nonzero(original!=y)),
                            max_abs=float((original.float()-y.float()).abs().max())))
                    return y
                return apply
            for name,module in model.named_modules():
                if isinstance(module,torch.nn.Linear) and (projection=='all' or name==selected):
                    module.forward=stable(module,name)
        def capture(**inputs):
            nonlocal second
            second=inputs['total_preds'].shape[1]==24
            result=update(**inputs)
            import numpy as np
            np.save(folder/'posterior.npy',result[1].detach().float().cpu().numpy(),allow_pickle=False)
            return result
        model.forward_streaming_step=capture
        return model
    SortformerEncLabelModel.restore_from=staticmethod(consistent_restore)
if cache_prefix:
    import runpy
    argv=trace.study.load(trace.study.original(side)/"command.json")
    sys.argv=[argv[1]]+[("out_preds_tensors=null" if a.startswith("out_preds_tensors=") else
                        "out_rttm_dir="+str(folder/"rttm") if a.startswith("out_rttm_dir=") else a) for a in argv[2:]]
    runpy.run_path(sys.argv[0],run_name="__main__")
    raise RuntimeError("Native streaming ended before the first cache transfer")
trace.worker(side,step_number=trace_step)
if intervention:finish(trace,HERE,folder,intervention,table,edits)
