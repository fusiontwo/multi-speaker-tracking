"""Release the frozen audio tower's CUDA storage before language-model backward."""
from pathlib import Path
import json
import os
import sys

import torch

here=Path(__file__).resolve().parent
source=here.parent/'completion-20261203/gemma'
sys.path.insert(0,str(source))
import counterfactual_train as trainer

original_load=trainer.G.load_backbone

def load_backbone(*args,host_comparison_dir=None,**kwargs):
    model,*frontend=original_load(*args,**kwargs)
    tower=model.model.audio_tower
    native=tower.forward
    device=next(tower.parameters()).device
    assert device.type=='cuda'
    receipt=here/'gemma-audio-staging.json'
    tested=receipt.exists()
    def staged(*audio,**options):
        nonlocal tested
        assert not tower.training and not any(p.requires_grad for p in tower.parameters())
        assert not any(t.requires_grad for t in (*audio,*options.values()) if isinstance(t,torch.Tensor))
        if not tested:
            # First actual input only. Compare the release encoder on CUDA before
            # and after a lossless CPU round trip, including its padding mask.
            cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state(device)
            with torch.no_grad():reference=native(*audio,**options)
            tower.to('cpu')
            torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(gpu_rng,device)
        tower.to(device)
        try:
            with torch.no_grad():result=native(*audio,**options)
            if not tested:
                assert len(reference)==len(result)==2
                assert all(a.dtype==b.dtype and a.device==b.device and torch.equal(a,b) for a,b in zip(reference,result))
                data=dict(storage_bytes=sum(t.numel()*t.element_size() for t in (*tower.parameters(),*tower.buffers())),
                          equal_output_and_mask=True,shapes=[list(t.shape) for t in result],
                          dtypes=[str(t.dtype) for t in result],allocator=os.environ['PYTORCH_CUDA_ALLOC_CONF'],
                          start_update=json.loads((trainer.data.OUT/'training-cuda/progress.json').read_bytes())['completed'])
                trainer.data.seal(receipt,data)
                tested=True
            return result
        finally:
            tower.to('cpu')
    tower.forward=staged
    if host_comparison_dir is not None:
        from gemma_audio_host import install
        install(tower,native,staged,device,host_comparison_dir,trainer.actual.REV)
    return model,*frontend

if __name__=='__main__':
    trainer.G.load_backbone=load_backbone
    trainer.run('cuda')
