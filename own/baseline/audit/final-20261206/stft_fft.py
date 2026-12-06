"""Isolate the inverse FFT and overlap-add at fixed complex bins, window, stride and scene."""
from unittest.mock import patch
import time
import numpy as np
import torch

def run(b,peaks,here):
    dest=here/'stft-fft.json'
    if dest.is_file():return
    init=time.monotonic()
    subset='9ch_unmatch'
    n=b.score.MICS[subset]
    cfg=b.score.TREE/f'experiments/spatex_variable_budget{n}/config.json'
    args=b.read(cfg)['test_data']
    model=b.load_model(str(cfg),str(b.score.TREE/'checkpoints/spatex_variable.pt'),'cuda').eval()
    ds=b.SavedTSETestset(str(b.score.get_subset_path(subset)),max_n_mics=n,**{k:args[k] for k in ('alpha','d_model','azim_type')})
    item=ds[0]
    mix,truth,en,cue,mask,xyz,_=b.unpack_batch(b.array_agnostic_collate_fn([item]),'cuda')
    init_seconds=time.monotonic()-init
    start=time.monotonic()
    cache={}
    istft=torch.istft
    def capture(z,*a,**kw):
        cache['z']=z
        cache['kw']=kw
        return istft(z,*a,**kw)
    native_std=model._masked_std
    def std(*a,**kw):
        out=native_std(*a,**kw)
        cache['std']=out
        return out
    with torch.inference_mode(),patch.object(torch,'istft',capture),patch.object(model,'_masked_std',std):
        single=model(mix,None,en,cue,mic_mask=mask,mic_xyz=xyz)[0]
    assert model.global_gain_head is None and model.output_refinement_head is None
    z,kw=cache['z'],cache['kw']
    channels,freq,frames=z.shape
    win,hop=kw['n_fft'],kw['hop_length']
    window=kw['window']
    _,rest=model.pad_signal(mix)
    assert n==channels and kw['return_complex'] is False
    length=win+hop*(frames-1)
    def values(layout):
        # Same frequency bins; reconstruct the public iSTFT using PyTorch's
        # component operations and compare it against the actual native call.
        freq_major=layout.transpose(1,2)
        frame=torch.fft.irfft(freq_major,n=win,dim=-1,norm='backward')
        def overlap(x):return torch.ops.aten.unfold_backward.default(x,[len(x),length],1,win,hop)
        signal=overlap(frame*window)
        envelope=overlap(window.square().expand(1,frames,win))
        manual=(signal[:,win//2:-(win//2)]/envelope[:,win//2:-(win//2)])[:channels]
        native=istft(layout,**kw)[:channels]
        return frame[:channels],signal[:channels],manual,native
    reference=values(z)
    truth_lag=peaks(truth[0].cpu().numpy())['lag']
    rows={}
    def diff(v,w):return float((v-w).abs().max())
    for kind in ('single_original','single_contiguous','repeat_batch_native_stride','zeros_after_target_native_stride','repeat_batch_contiguous'):
        if kind.startswith('single'):layout=z if kind=='single_original' else z.contiguous()
        else:
            layout=torch.empty_strided((channels*8,freq,frames),z.stride(),dtype=z.dtype,device=z.device)
            layout.copy_(z.repeat((8,1,1)))
            if kind.startswith('zeros'):layout[channels:]=0
            if kind.endswith('contiguous'):layout=layout.contiguous()
        frame,sig,manual,native=values(layout)
        wave=native[:,hop:-(rest+hop)]*cache['std'].reshape(1,1)
        assert wave.shape==single.shape
        lag=peaks(wave.cpu().numpy())['lag']
        rows[kind]=dict(strides=list(layout.stride()),shape=list(layout.shape),same_bins=torch.equal(layout[:channels],z),
            irfft_frame_diff=diff(frame,reference[0]),overlap_signal_diff=diff(sig,reference[1]),manual_istft_diff=diff(manual,reference[2]),
            manual_vs_native=diff(manual,native),native_istft_diff=diff(native,reference[3]),wave_diff=diff(wave,single),
            ditd_us=125*float(np.mean(np.abs(np.asarray(lag)-truth_lag))))
    b.write_json(dest,dict(scene=ds.indices[0],results=rows,win=win,hop=hop,frames=frames,
                 initialization_seconds=init_seconds,inference_and_capture_seconds=time.monotonic()-start,evaluation_seconds=0.,
                 timing_note='inverse FFT, native iSTFT and peak scoring measured together'))
