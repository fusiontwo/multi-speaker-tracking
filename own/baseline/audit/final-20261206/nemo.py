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
if dispatch_check:
    assert not linear and not intervention and not os.environ.get('NEMO_NUMERIC_TARGET')
    folder=HERE.parent/'resolution-20261207'/('nemo-stream' if trace_step==1 else 'nemo-second')/side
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
    frames=(sm.chunk_len*trace_step+sm.chunk_right_context)*sm.subsampling_factor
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
        update=model.forward_streaming_step
        def capture(**inputs):
            result=update(**inputs)
            import numpy as np
            np.save(folder/'posterior.npy',result[1].detach().float().cpu().numpy(),allow_pickle=False)
            return result
        model.forward_streaming_step=capture
        return model
    SortformerEncLabelModel.restore_from=staticmethod(consistent_restore)
trace.worker(side,step_number=trace_step)
if intervention:finish(trace,HERE,folder,intervention,table,edits)
