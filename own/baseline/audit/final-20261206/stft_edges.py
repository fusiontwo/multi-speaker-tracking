"""Check the two self-conjugate bins of each predicted one-sided real-input spectrum."""
from unittest.mock import patch
import time
import numpy as np
import torch

def project(spectrum,edges):
    z=spectrum.clone()
    for edge in edges:z.imag[:,edge,:]=0
    return z

def run(b,peaks,here):
    dest=here/'stft-edges.json'
    if dest.exists():return
    rows={}
    init=infer=evaluate=0.
    for subset,idx in [('9ch_unmatch',0),('10ch_unmatch',1)]:
        tick=time.monotonic()
        n=b.score.MICS[subset]
        cfg=b.score.TREE/f'experiments/spatex_variable_budget{n}/config.json'
        args=b.read(cfg)['test_data']
        model=b.load_model(str(cfg),str(b.score.TREE/'checkpoints/spatex_variable.pt'),'cuda').eval()
        ds=b.SavedTSETestset(str(b.score.get_subset_path(subset)),max_n_mics=n,**{k:args[k] for k in ('alpha','d_model','azim_type')})
        items=[ds[i] for i in range(8)]
        single=b.unpack_batch(b.array_agnostic_collate_fn(items[idx:idx+1]),'cuda')
        group=b.unpack_batch(b.array_agnostic_collate_fn(items),'cuda')
        truth=peaks(single[1][0].cpu().numpy())['lag']
        init+=time.monotonic()-tick
        tick=time.monotonic()
        original=torch.istft
        cache={}
        def forward(batch,i,edges):
            mix,gt,en,cue,mask,xyz,_=batch
            def call(z,*args,**kw):
                if len(mix)==1 and 'z' not in cache:
                    cache.update(z=z.detach().clone(),kwargs=kw)
                return original(project(z,edges) if edges else z,*args,**kw)
            with torch.inference_mode(),patch.object(torch,'istft',call):
                return model(mix,None,en,cue,mic_mask=mask,mic_xyz=xyz)[i].cpu()
        before=forward(single,0,())
        b1=forward(single,0,(0,-1))
        b8=forward(group,idx,(0,-1))
        infer+=time.monotonic()-tick
        tick=time.monotonic()
        def score(wave):
            return 125*float(np.mean(np.abs(np.asarray(peaks(wave.numpy())['lag'])-truth)))
        z=cache['z']
        win=cache['kwargs']['n_fft']
        assert win%2==0 and z.shape[1]==win//2+1
        cpu=np.fft.irfft(z.cpu().numpy().astype('complex128').transpose(0,2,1),n=win,axis=-1)
        result={}
        for name,edges in [('native',()),('dc',(0,)),('nyquist',(-1,)),('both',(0,-1))]:
            one=project(z,edges)
            eight=torch.empty_strided((8*len(z),*z.shape[1:]),z.stride(),dtype=z.dtype,device=z.device)
            eight.zero_();eight[:len(z)]=one
            y1=torch.fft.irfft(one.transpose(1,2),n=win)
            y8=torch.fft.irfft(eight.transpose(1,2),n=win)[:len(z)]
            diff=(y8-y1).abs()
            result[name]=dict(max_frame_diff=float(diff.max()),changed=int((diff!=0).sum()),
                b1_vs_double_max=float(np.abs(y1.cpu().numpy()-cpu).max()),b8_vs_double_max=float(np.abs(y8.cpu().numpy()-cpu).max()),
                native_istft_b1_b8_max=float((original(one,**cache['kwargs'])-original(eight,**cache['kwargs'])[:len(z)]).abs().max()))
        rows[subset]=dict(scene=ds.indices[idx],index=idx,dc_imag_max=float(z.imag[:,0].abs().max()),nyquist_imag_max=float(z.imag[:,-1].abs().max()),
            fft=result,original_single_ditd=score(before),projected_single_ditd=score(b1),projected_batch_ditd=score(b8),
            projected_pipeline_wave_difference=float((b8-b1).abs().max()))
        evaluate+=time.monotonic()-tick
        del model
        torch.cuda.empty_cache()
    b.write_json(dest,dict(scenes=rows,initialization_seconds=init,inference_seconds=infer,
                           numerical_comparison_and_peak_seconds=evaluate,diagnostic_only=True))
