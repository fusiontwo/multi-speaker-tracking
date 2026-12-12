"""Swap just the normalized analysis STFT of one member of the original batch."""
from pathlib import Path
import queue  # Bind the standard library before adding archived experiment paths.
import sys
from unittest.mock import patch
import time

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'followup-20261205'))
import batch_eight as b
from stages import peaks
import numpy as np
import torch

def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.75)
    b.set_tf32(torch)
    out=here/'stft'
    out.mkdir(exist_ok=True)
    for subset in b.TARGETS:
        init=time.monotonic()
        n=b.score.MICS[subset]
        cfg=b.score.TREE/f'experiments/spatex_variable_budget{n}/config.json'
        args=b.read(cfg)['test_data']
        model=b.load_model(str(cfg),str(b.score.TREE/'checkpoints/spatex_variable.pt'),'cuda').eval()
        ds=b.SavedTSETestset(str(b.score.get_subset_path(subset)),max_n_mics=n,**{k:args[k] for k in ('alpha','d_model','azim_type')})
        # Preserve the actual group and the member index, including the case where the peak was stable.
        inputs=[ds[i] for i in range(8)]
        loaded=time.monotonic()-init
        for i in ([0] if n==9 else [0,1]):
            dest=out/f'{subset}-{i}.json'
            if dest.exists():continue
            def forward(batch8, replacement=None):
                batch=b.array_agnostic_collate_fn(inputs if batch8 else inputs[i:i+1])
                mix,gt,en,cue,mask,xyz,_=b.unpack_batch(batch,'cuda')
                j=i if batch8 else 0
                span=slice(j*n,(j+1)*n)
                snapshots={}
                native=torch.stft
                def analysis(*a,**kw):
                    z=native(*a,**kw)
                    if 'stft' in snapshots:return z
                    if replacement is not None:z[span]=replacement.to(z.device)
                    snapshots['stft']=z[span].detach().cpu()
                    return z
                def encoder(layer,args,output):
                    snapshots['encoder']=output[span].detach().cpu()
                tick=time.monotonic()
                with torch.inference_mode(),patch.object(torch,'stft',analysis),model.encoder.register_forward_hook(encoder):
                    wave=model(mix,None,en,cue,mic_mask=mask,mic_xyz=xyz)[j].cpu()
                snapshots.update(wave=wave,truth=gt[j].cpu(),seconds=time.monotonic()-tick)
                return snapshots
            one=forward(False)
            eight=forward(True)
            one8=forward(False,eight['stft'])
            eight1=forward(True,one['stft'])
            def compare(a,c):
                return {k:float((a[k]-c[k]).abs().max()) for k in ('stft','encoder','wave')}
            evaluation_start=time.monotonic()
            target=peaks(one['truth'].numpy())['lag']
            def outcome(r):
                g=peaks(r['wave'].numpy())
                return dict(peak=g,ditd_us=125*float(np.mean(np.abs(np.asarray(g['lag'])-target))),seconds=r['seconds'])
            result=dict(initialization_seconds=loaded if i==0 else 0,scene=ds.indices[i],group=ds.indices[:8],target_lags=target,
                native=compare(one,eight),common_b1_stft=compare(one,eight1),common_b8_stft=compare(eight,one8),
                single=outcome(one),batch=outcome(eight),single_using_b8=outcome(one8),batch_using_b1=outcome(eight1))
            result['evaluation_seconds']=time.monotonic()-evaluation_start
            b.write_json(dest,result)
        del model
        torch.cuda.empty_cache()
if __name__=='__main__':
    if len(list((here/'stft').glob('*.json')))<3:run()
    if not (here/'stft-downstream.json').exists():
        sys.path.insert(0,str(here))
        from stft_downstream import run_downstream
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.75)
        b.set_tf32(torch)
        run_downstream(b,peaks,here)

    if not (here/'stft-inverse.json').exists():
        sys.path.insert(0,str(here))
        from stft_inverse import run as inverse
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.75)
        b.set_tf32(torch)
        inverse(b,peaks,here)

    if not (here/'stft-fft.json').exists():
        sys.path.insert(0,str(here))
        from stft_fft import run as isolated_fft
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.75)
        b.set_tf32(torch)
        isolated_fft(b,peaks,here)

    if not (here/'stft-edges.json').exists():
        sys.path.insert(0,str(here))
        from stft_edges import run as edge_comparison
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.75)
        b.set_tf32(torch)
        edge_comparison(b,peaks,here)
